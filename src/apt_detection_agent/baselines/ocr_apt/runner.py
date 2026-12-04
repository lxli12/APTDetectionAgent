"""装配已冻结 OCR-APT detector 与作者报告流程，支持原生推理或完整评分复用。"""

from collections import defaultdict
import json

from apt_detection_agent.baselines.ocr_apt.data import Evidence
from apt_detection_agent.baselines.ocr_apt.workflow import OCRInvestigator
from apt_detection_agent.detectors.artifacts import iter_visible_rows, load_deployment
from apt_detection_agent.detectors.inference import score_is_anomalous
from apt_detection_agent.detectors.service import load_backends
from apt_detection_agent.utils.configuration import MethodPaths, experiment_root
from apt_detection_agent.utils.storage import file_hash, atomic_json


def configure(args, options):
    """启动时固定评分来源和检索方式，不让无消费者的选项静默生效。"""
    if args.cti is not None or args.cti_archive is not None:
        raise ValueError("OCR-APT does not use external CTI; omit CTI options")
    args.detector_source = args.detector_source or options["detector"]["source"]
    options["detector"]["source"] = args.detector_source
    if args.detector_source == "cached" and args.detector_gpu is not None:
        raise ValueError("cached OCR scores do not require --detector-gpu")
    if args.detector_source == "native" and args.detector_gpu is None:
        raise ValueError("native OCR inference requires --detector-gpu")
    if args.retrieval is not None:
        options["retrieval"]["mode"] = args.retrieval


def resources(args):
    """记录实际消费的冻结部署或已有评分入口，不读取检测测试指标或标签。"""
    source = MethodPaths(experiment_root(args.datasets_name, args.prepare_path), "ocr_apt")
    entry = source.predictions / "scores.json" if args.detector_source == "cached" else source.artifacts / "deployment.json"
    return {"detector_input": str(entry), "detector_input_hash": file_hash(entry)}


def create(args, options, paths, device, adapter, policy, builder, callbacks):
    """复用原有 detector 加载器，不重训或复制 detector 模型。"""
    return OCRPipeline(args, options, paths, adapter, policy, builder, callbacks)


class OCRPipeline:
    """保留每窗异常子图，在离线组中等全测试段发布后再调用 LLM。"""

    def __init__(self, args, options, paths, adapter, policy, builder, callbacks):
        """只装载一次评分索引或常驻原生后端。"""
        self.evidence = Evidence(paths.runtime / "evidence.sqlite")
        self.workflow = OCRInvestigator(policy, builder, self.evidence, options, callbacks)
        self.protocol, self.groups, self.backend = args.protocol, [], None
        source = MethodPaths(experiment_root(args.datasets_name, args.prepare_path), "ocr_apt")
        self.shards = defaultdict(list)
        self.artifact = None
        if args.detector_source == "cached":
            self.artifact = json.loads((source.predictions / "scores.json").read_text())
            timings = json.loads((source.results / "windows.json").read_text())
            if not timings or timings[-1]["window_end_ns"] != adapter.date_intervals[-1][1]:
                raise ValueError("OCR cache must cover the complete test replay; run eval_det_base.sh first")
            for shard in self.artifact["shards"]:
                self.shards[shard["min_available_ns"]].append(shard)
        else:
            artifact, _ = load_deployment(source.artifacts / "deployment.json")
            self.backend = load_backends({"ocr_apt": artifact["runtime_backend"]}, adapter, gpu=args.detector_gpu)["ocr_apt"]
        self.paths = paths

    def publish(self, edges, nodes, window, new_nodes):
        """读取一次本窗评分并保存原始证据，后续补查不再扫描评分目录。"""
        self.evidence.publish(edges, new_nodes)
        if self.backend is not None:
            result = self.backend.advance_window(window["window_start"], window["window_end"], edges)
            rows = result.rows
            telemetry = result.metrics
        else:
            rows = list(iter_visible_rows({**self.artifact, "shards": self.shards[window["window_end"]]}, window["window_end"]))
            telemetry = {"profile": "warm_cached", "scope": "existing frozen OCR score replay"}
        selected = [{key: row[key] for key in ("node_uuids", "edge_ids", "score", "available_ns") if key in row}
                    for row in rows if score_is_anomalous(row, None)]
        self.groups = self.groups + selected if self.protocol == "offline" else selected
        atomic_detector = {"window": window, "selected_subgraphs": selected, "telemetry": telemetry}
        atomic_json(self.paths.predictions / "detector" / f"{window['window_end']}.json", atomic_detector)

    def investigate(self, window, previous):
        """执行作者报告流程，只把明确恶意判断转换为最终预测。"""
        return self.workflow.investigate(self.groups, previous)

    def close(self):
        """关闭本方法的常驻 detector 和已发布证据索引。"""
        if self.backend is not None:
            self.backend.close()
        self.evidence.close()
