"""装配 ProvSeek 的冻结 AE、情报权限和作者调查流程。"""

from importlib import import_module
from apt_detection_agent.baselines.provseek.data import CTIRetriever, EvidenceStore, import_cti
from apt_detection_agent.baselines.provseek.model import load_ae, train_ae
from apt_detection_agent.utils.configuration import MethodPaths, experiment_root
from apt_detection_agent.utils.storage import file_hash


def configure(args, options):
    """启动时解析 CTI 权限，禁用组不打开情报输入。"""
    mode = args.cti or options["cti"]["mode"]
    if mode not in {"allowed", "disabled"} or (mode == "allowed") != (args.cti_archive is not None):
        raise ValueError("allowed CTI requires --cti-archive; disabled CTI must omit it")
    options["cti"]["mode"] = mode
    if args.detector_source is not None or args.detector_gpu is not None or args.retrieval is not None:
        raise ValueError("detector-source/gpu and retrieval options belong to OCR-APT")


def resources(args):
    """冻结真正消费的训练权重和校准资源引用。"""
    paths = MethodPaths(experiment_root(args.datasets_name, args.prepare_path), "provseek")
    values = {"weights": str(paths.model_weights), "weights_hash": file_hash(paths.model_weights),
              "calibration": str(paths.calibration), "calibration_hash": file_hash(paths.calibration)}
    if args.cti_archive is not None:
        values["cti_archive"] = str(args.cti_archive)
        values["cti_archive_hash"] = file_hash(args.cti_archive)
    return values


def train(args, options, source, paths, device):
    """从已有正常共享图训练并校准 AE。"""
    train_ae(source.artifacts / "graphs/graph.sqlite", paths, args.datasets_name, options["ae"], device)


def create(args, options, paths, device, adapter, policy, builder, callbacks):
    """仅为选中的方法导入作者框架，其他 baseline 不需要 smolagents。"""
    return ProvSeekPipeline(args, options, paths, device, policy, builder, callbacks)


class ProvSeekPipeline:
    """连接已发布证据与作者调查角色，外层仅负责数据窗口。"""

    def __init__(self, args, options, paths, device, policy, builder, callbacks):
        """复用冻结 AE；allowed 才导入指定的作者情报向量。"""
        ProvSeek = import_module("apt_detection_agent.baselines.provseek.workflow").ProvSeek
        learned = MethodPaths(experiment_root(args.datasets_name, args.prepare_path), "provseek")
        model, checkpoint, threshold = load_ae(learned, device)
        retriever = None
        if options["cti"]["mode"] == "allowed":
            directory = paths.artifacts / "cti"
            import_cti(args.cti_archive, directory)
            retriever = CTIRetriever(directory, options["cti"])
        self.evidence = EvidenceStore(paths.runtime / "evidence.sqlite", model, checkpoint, threshold, device, options["investigation"])
        self.workflow = ProvSeek(policy, builder, self.evidence, retriever, options["investigation"], callbacks["model"], callbacks["tool"], callbacks["step"])

    def publish(self, edges, nodes, window, new_nodes):
        """只发布外层已经释放的事件，保留窗口内冻结特征。"""
        self.evidence.publish(edges, nodes)

    def investigate(self, window, previous):
        """交给作者流程执行当前可见范围的调查。"""
        return self.workflow.investigate(window, previous)

    def close(self):
        """释放本方法持有的查询资源。"""
        self.evidence.close()
