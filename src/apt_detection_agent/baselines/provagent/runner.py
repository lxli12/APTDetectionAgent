"""装配论文重实现的 EPD、正常行为参照和四角色调查，复用统一运行环境。"""

import json
import sqlite3

import numpy as np
import torch
from gensim.models import Word2Vec

from apt_detection_agent.baselines.evidence import Evidence
from apt_detection_agent.baselines.provagent.features import encode
from apt_detection_agent.baselines.provagent.model import Encoder, nearest, to_device, train
from apt_detection_agent.baselines.provagent.workflow import Investigation
from apt_detection_agent.utils.configuration import MethodPaths, experiment_root
from apt_detection_agent.utils.storage import file_hash, atomic_json

DAY_NS = 86_400_000_000_000


def configure(args, options):
    """排除不属于该方法的 CTI 和 OCR 检索选项。"""
    if args.cti is not None or args.cti_archive is not None or args.retrieval is not None or args.detector_source is not None or args.detector_gpu is not None:
        raise ValueError("ProvAgent uses its frozen EPD and benign reference, not CTI/OCR detector options")


def resources(args):
    """冻结实际模型、词向量、正常参照和校准资源入口。"""
    source = MethodPaths(experiment_root(args.datasets_name, args.prepare_path), "provagent")
    return {"weights": str(source.model_weights), "weights_hash": file_hash(source.model_weights),
            "calibration": str(source.calibration), "reference": str(source.model_state / "reference.npy"),
            "word2vec": str(source.artifacts / "features/word2vec.model")}


def create(args, options, paths, device, adapter, policy, builder, callbacks):
    """加载一次冻结 EPD；运行中不更新身份原型或正常参照。"""
    return Pipeline(args, options, paths, device, policy, builder, callbacks)


class Pipeline:
    """连接 EPD 几何偏离检测与论文的多角色调查。"""

    def __init__(self, args, options, paths, device, policy, builder, callbacks):
        """装载训练期资源，正常样本上下文只来自保存的 train 图。"""
        source = MethodPaths(experiment_root(args.datasets_name, args.prepare_path), "provagent")
        checkpoint = torch.load(source.model_weights, map_location="cpu", weights_only=True)
        self.text = Word2Vec.load(str(source.artifacts / "features/word2vec.model"))
        self.relations, self.labels = checkpoint["relations"], checkpoint["labels"]
        model_options = checkpoint["options"]["model"]
        self.network = Encoder(self.text.vector_size + len(self.relations) + 3, model_options["hidden_dim"], model_options["layers"]).to(device)
        self.network.load_state_dict(checkpoint["state_dict"])
        self.network.eval()
        self.prototypes = checkpoint["prototypes"].to(device)
        self.radii = checkpoint["radii"].to(device)
        self.positions = {label: index for index, label in enumerate(self.labels)}
        self.references = torch.from_numpy(np.load(source.model_state / "reference.npy"))
        self.prototype_array = self.prototypes.cpu().numpy()
        self.radius_array = self.radii.cpu().numpy()
        self.records = json.loads((source.model_state / "reference.json").read_text())
        self.reference_positions = {}
        for index, record in enumerate(self.records):
            self.reference_positions.setdefault(record["identity"], []).append(index)
        self.normal = sqlite3.connect(f"file:{checkpoint['training_graph']}?mode=ro", uri=True)
        self.evidence = Evidence(paths.runtime / "evidence.sqlite")
        self.values, self.identities, self.alerts = {}, {}, []
        self.frames, self.scope, self.paths = {}, (None, None), paths
        self.options, self.device, self.protocol = options, device, args.protocol
        self.workflow = Investigation(policy, builder, self, self, options["investigation"], callbacks)

    def publish(self, edges, nodes, window, new_nodes):
        """只编码当前发布图，保留跨窗最近行为嵌入用于定向补查。"""
        self.evidence.publish(edges, new_nodes)
        if not edges:
            if self.protocol == "streaming":
                self.alerts = []
            return
        graph = encode(edges, nodes, self.text, self.relations)
        with torch.no_grad():
            embeddings = self.network(to_device(graph, self.device))
            _, closest = nearest(embeddings, self.prototypes, self.options["inference"])
            nearest_ids = closest.cpu().tolist()
            arrays = embeddings.cpu().numpy()
        self.values.update(zip(graph["uuids"], arrays))
        self.identities.update(zip(graph["uuids"], graph["identities"]))
        positions = np.asarray([self.positions.get(label, -1) for label in graph["identities"]])
        distances = np.linalg.norm(arrays - self.prototype_array[np.maximum(positions, 0)], axis=1)
        selected = (positions < 0) | (np.asarray(nearest_ids) != positions) | (distances > self.radius_array[np.maximum(positions, 0)])
        alerts = [{"uuid": graph["uuids"][index], "identity": graph["identities"][index],
                   "nearest_identity": self.labels[nearest_ids[index]], "distance": float(distances[index]) if positions[index] >= 0 else None,
                   "radius": float(self.radius_array[positions[index]]) if positions[index] >= 0 else None}
                  for index in np.flatnonzero(selected)]
        self.alerts = self.alerts + alerts if self.protocol == "offline" else alerts
        if self.protocol == "offline":
            frame = self.frames.setdefault(window["window_start"] // DAY_NS, {"alerts": [], "values": {}, "identities": {}})
            frame["alerts"].extend(alerts)
            frame["values"].update(zip(graph["uuids"], arrays))
            frame["identities"].update(zip(graph["uuids"], graph["identities"]))
        atomic_json(self.paths.predictions / "detector" / f"{window['window_end']}.json", {"window": window, "anomalies": alerts})

    def investigate(self, window, previous):
        """线索为空时保持已有结论，否则执行完整假设验证流程。"""
        if self.protocol == "streaming":
            return self.workflow.investigate(self.alerts, previous) if self.alerts else previous
        reports, alerts = [], []
        for day, frame in sorted(self.frames.items()):
            self.scope = (day * DAY_NS, (day + 1) * DAY_NS)
            self.values, self.identities = frame["values"], frame["identities"]
            if frame["alerts"]:
                report = self.workflow.investigate(frame["alerts"], {"report": "", "alerts": []}, daily=True)
                reports.append(report["report"])
                alerts.extend({**row, "alert_id": f"day-{day}:{row['alert_id']}"} for row in report["alerts"])
        self.scope = (None, None)
        return {"report": "\n\n".join(reports), "alerts": alerts}

    def context_uuid(self, uuid):
        """流式只读已发布范围，原生日级离线调查额外限定当日；只保留最近若干条事件。"""
        return self.evidence.context_uuid(uuid, *self.scope, limit=self.options["investigation"]["clue_event_limit"])

    def peer_context(self, uuid, clue):
        """同时获取最近正常行为实例与同身份正常同伴，数量取自冻结的调查配置。"""
        options = self.options["investigation"]
        value = torch.from_numpy(self.values[uuid])[None]
        with torch.no_grad():
            _, index = nearest(value, self.references, self.options["inference"])
        candidates = [
            *index[: options["nearest_count"]].tolist(),
            *self.reference_positions.get(self.identities[uuid], [])[: options["peer_count"]],
        ]
        result = []
        for position in dict.fromkeys(candidates):
            record = self.records[position]
            rows = self.normal.execute("""SELECT e.id,e.src,e.dst,e.ns,e.relation,s.attrs,d.attrs FROM edges e
                JOIN nodes s ON s.uuid=e.src JOIN nodes d ON d.uuid=e.dst
                WHERE e.window_id=? AND (e.src=? OR e.dst=?) ORDER BY e.ns,e.source_order LIMIT ?""",
                (record["window_id"], record["uuid"], record["uuid"], options["reference_event_limit"]))
            result.append({"identity": record["identity"], "uuid": record["uuid"],
                           "events": [{"edge_id": edge, "src_uuid": src, "dst_uuid": dst, "event_ns": ns, "relation": relation,
                                       "source_attributes": json.loads(source), "dest_attributes": json.loads(target)}
                                      for edge, src, dst, ns, relation, source, target in rows]})
        return result

    def close(self):
        """关闭正常参照和已发布证据库。"""
        self.normal.close()
        self.evidence.close()
