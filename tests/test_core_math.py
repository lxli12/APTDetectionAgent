# 回归测试：核心神经模型的 CPU 数值、梯度与原生图边界。
"""Real CPU neural forward/backward checks; no model weights or database required."""

import importlib.util
import unittest


# 验证真实 CPU 神经计算、来源连接与原生图边界。
@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("torch_geometric"),
    "Torch and PyG required",
)
class BundledCoreMath(unittest.TestCase):
    def test_feature_preparation_calls_graph_construction(self):
        """真实入口必须先调用图构建模块，再执行特征阶段。"""
        from contextlib import ExitStack
        from unittest.mock import Mock, patch
        from detectors.training import DetectorTrainer

        trainer = object.__new__(DetectorTrainer)
        trainer.cfg = {"database": {}}
        trainer.template_id = "velox_edge_semantic"
        trainer.source_identity = {}
        calls = Mock()
        targets = [
            ("preprocessing.graphs.main", "construction"),
            ("preprocessing.features.transform_graphs", "transform"),
            ("preprocessing.features.fit_features", "fit"),
            ("preprocessing.features.infer_features", "infer"),
            ("preprocessing.features.batch_graphs", "batch"),
            ("preprocessing.features.get_preprocessed_graphs", "load"),
        ]
        with ExitStack() as stack:
            for target, name in targets:
                calls.attach_mock(stack.enter_context(patch(target)), name)
            trainer.build_features()
        self.assertEqual([c[0] for c in calls.mock_calls], [x[1] for x in targets])
        for call in calls.mock_calls:
            self.assertEqual(call.args, (trainer.cfg,))

    # 验证来源解析器构造失败时关闭连接。
    def test_lineage_constructor_closes_connection_on_failure(self):
        import tempfile
        from unittest.mock import Mock, patch
        from config import build_config
        from detectors.training import SourceLineageResolver

        with tempfile.TemporaryDirectory() as directory:
            cfg = build_config("velox", "CADETS_E3", directory, {}, use_cpu=True)
            for failure in ("query", "ambiguous", None):
                with self.subTest(failure=failure):
                    cursor, connection = Mock(), Mock()
                    cursor.fetchall.return_value = []
                    if failure == "query":
                        cursor.execute.side_effect = RuntimeError("query interrupted")
                    elif failure == "ambiguous":
                        cursor.fetchall.return_value = [("a", 1), ("b", 1)]
                    with patch(
                        "preprocessing.datasets.init_database_connection",
                        return_value=(cursor, connection),
                    ):
                        if failure:
                            with self.assertRaises(
                                RuntimeError if failure == "query" else ValueError
                            ):
                                SourceLineageResolver(cfg)
                            connection.close.assert_called_once_with()
                        else:
                            resolver = SourceLineageResolver(cfg)
                            connection.close.assert_not_called()
                            resolver.close()
                            connection.close.assert_called_once_with()

    # 验证图读取在成功和失败路径都关闭连接。
    def test_graph_read_connections_close_on_success_and_failure(self):
        import tempfile
        from unittest.mock import Mock, patch
        from config import build_config
        import preprocessing.graphs as graphs

        with tempfile.TemporaryDirectory() as directory:
            cfg = build_config("velox", "CADETS_E3", directory, {}, use_cpu=True)
            for fail in (False, True):
                for name in ("compute_indexid2msg", "gen_edge_fused_tw"):
                    with self.subTest(fail=fail, name=name):
                        cursor, connection = Mock(), Mock()
                        cursor.fetchall.return_value = []
                        if fail:
                            cursor.execute.side_effect = RuntimeError(
                                "query interrupted"
                            )
                        with patch.object(
                            graphs,
                            "init_database_connection",
                            return_value=(cursor, connection),
                        ):
                            args = (
                                (cfg,) if name == "compute_indexid2msg" else ({}, cfg)
                            )
                            if fail:
                                with self.assertRaisesRegex(
                                    RuntimeError, "query interrupted"
                                ):
                                    getattr(graphs, name)(*args)
                            else:
                                getattr(graphs, name)(*args)
                        connection.close.assert_called_once_with()

    # 验证非有限评分不能发布为就绪产物。
    def test_nonfinite_scores_never_become_ready_artifacts(self):
        import tempfile
        import torch
        from torch_geometric.data import Data
        from detectors.training import DetectorTrainer as BaseDetectorAdapter

        # 提供输出非有限分数的模拟模型。
        class NonfiniteModel:
            # 提供模拟模型的评估模式接口。
            def eval(self):
                return self

            # 提供模拟模型的状态重置接口。
            def reset_state(self):
                return None

            # 返回含非有限数值的评分结果。
            def __call__(self, graph, **kwargs):
                return {"loss": torch.tensor([float("nan")])}

        with tempfile.TemporaryDirectory() as directory:
            adapter = BaseDetectorAdapter(
                "velox_edge_semantic", "CADETS_E3", directory, {}, use_cpu=True
            )
            adapter.model = NonfiniteModel()
            adapter.data = ([], [[Data()]], [[Data()]], 1)
            with self.assertRaisesRegex(FloatingPointError, "not finite"):
                adapter.calibrate()

    # 验证VELOX 与 ORTHRUS 的损失、梯度和评分正确。
    def test_velox_and_orthrus_objective_gradient_and_scores(self):
        import tempfile
        import torch
        from torch_geometric.data import Data
        from config import build_config
        from detectors.models import build_model, VeloxModel, ORTHRUSModel

        with tempfile.TemporaryDirectory() as work:
            for profile in ["velox", "orthrus_non_snooped"]:
                with self.subTest(profile=profile):
                    cfg = build_config(profile, "CADETS_E3", work, {}, use_cpu=True)
                    torch.manual_seed(13)
                    E, N, D, R = 6, 4, 131, cfg.dataset.num_edge_types
                    x = torch.randn(N, D)
                    edges = torch.tensor([[0, 1, 2, 3, 0, 2], [1, 2, 3, 0, 2, 1]])
                    types = torch.eye(R)[torch.arange(E) % R]
                    batch = Data(
                        x=x,
                        x_src=x[edges[0]],
                        x_dst=x[edges[1]],
                        edge_index=edges,
                        original_edge_index=edges,
                        t=torch.arange(E),
                        msg=torch.randn(E, 2 * D + R),
                        edge_feats=types,
                        edge_type=types,
                        node_type_src=torch.eye(3)[torch.arange(E) % 3],
                        node_type_dst=torch.eye(3)[torch.arange(E) % 3],
                        y=torch.zeros(E, dtype=torch.long),
                    )
                    batch.n_id_tgn = torch.arange(N)
                    batch.edge_index_tgn = edges
                    batch.x_tgn = x
                    batch.x_from_tgn = x
                    batch.x_to_tgn = x
                    batch.edge_type_tgn = types
                    batch.node_type_tgn = torch.eye(3)[torch.arange(N) % 3]
                    batch.reindexed_edge_index_tgn = edges
                    batch.reindexed_original_n_id_tgn = torch.arange(N)
                    model = build_model(batch, torch.device("cpu"), cfg, N)
                    self.assertIsInstance(
                        model, VeloxModel if profile == "velox" else ORTHRUSModel
                    )
                    loss = model(batch)["loss"]
                    loss.backward()
                    self.assertTrue(torch.isfinite(loss).all())
                    self.assertTrue(
                        any(
                            p.grad is not None and p.grad.abs().sum() > 0
                            for p in model.parameters()
                        )
                    )
                    model.eval()
                    scores = model(batch, inference=True)["loss"]
                    self.assertEqual(tuple(scores.shape), (E,))
                    self.assertTrue(torch.isfinite(scores).all())

    # 验证原生流式图边界与独立离线构建一致。
    def test_native_graph_boundaries_match_independent_offline_builder(self):
        import tempfile
        from copy import deepcopy
        from pathlib import Path
        from unittest.mock import Mock, patch
        import torch
        from env.schemas import Edge
        from preprocessing.datasets import date_bounds
        from config import build_config
        import preprocessing.graphs as official
        from detectors.service import NativeGraphBuffer

        day = "2018-04-06"
        lo, hi = date_bounds(day)
        W = 900_000_000_000
        cases = [[899, 901], [1] * 1024, list(range(1, 1025)), list(range(1, 2049))]
        for times in cases:
            with (
                self.subTest(count=len(times), last=times[-1]),
                tempfile.TemporaryDirectory() as directory,
            ):
                cfg = build_config("velox", "CADETS_E3", directory, {}, use_cpu=True)
                cfg.dataset.train_dates = []
                cfg.dataset.val_dates = []
                cfg.dataset.test_dates = [day]
                edges = [
                    Edge(
                        edge_id=f"edge:{i:08}:{i:020}",
                        src_uuid="node:a",
                        dst_uuid="node:b",
                        relation="EVENT_WRITE",
                        event_ns=lo + t * 10**9,
                        source_row_key=str(i),
                    )
                    for i, t in enumerate(times)
                ]
                events = [
                    ("a", "0", e.relation, "b", "1", f"{i:08}", e.event_ns, i)
                    for i, e in enumerate(edges)
                ]
                cursor, connection = Mock(), Mock()
                cursor.fetchall.return_value = events
                with patch.object(
                    official,
                    "init_database_connection",
                    return_value=(cursor, connection),
                ):
                    official.gen_edge_fused_tw(
                        {"0": ("file", "file a"), "1": ("file", "file b")}, cfg
                    )
                graphs = [
                    torch.load(path, weights_only=False)
                    for path in sorted(
                        Path(cfg.construction._graphs_dir).glob("graph_*/*")
                    )
                ]
                buffer = NativeGraphBuffer(cfg.construction, [day])
                actual = []
                for start in range(lo, hi, W):
                    selected = [e for e in edges if start <= e.event_ns < start + W]
                    for retained, raw in buffer.advance(start, start + W, selected):
                        actual.append(
                            (
                                start + W,
                                [e.edge_id for e in retained],
                                sorted(e.edge_id for e in raw),
                            )
                        )
                    # Persist while a graph is incomplete, then resume the exact state.
                    if start == lo + W:
                        resumed = NativeGraphBuffer(cfg.construction, [day])
                        resumed.__dict__.update(deepcopy(buffer.__dict__))
                        buffer = resumed
                expected = [
                    (
                        g.graph["native"]["available_ns"],
                        [e["edge_id"] for e in g.graph["native"]["retained_edges"]],
                        g.graph["native"]["required_edge_ids"],
                    )
                    for g in graphs
                ]
                self.assertEqual(actual, expected)
                self.assertEqual(buffer.status()["pending_events"], 0)
                if len(times) in (2, 1024) and times[-1] < 900:
                    self.assertEqual(actual[-1][0], hi)

    # 验证真实原生模型的冷推理、缓存与恢复结果一致。
    def test_real_native_cold_warm_models_and_resume(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import Mock, patch
        import torch
        from gensim.models import Word2Vec
        from storage import atomic_json, file_hash
        from env.schemas import Edge
        from preprocessing.datasets import date_bounds
        from config import build_config
        import preprocessing.graphs as official
        import preprocessing.features as features
        from detectors.models import build_model, VeloxModel, ORTHRUSModel
        from preprocessing.datasets import get_rel2id, get_node_map
        from preprocessing.features import gen_relation_onehot
        from preprocessing.graphs import (
            load_data_list,
            custom_temporal_data_loader,
            collate_temporal_data,
            run_intra_graph_batching,
            run_reindexing_preprocessing,
            GraphReindexer,
        )
        from detectors.service import FrozenCoreBackend
        from detectors.service import measure_window
        from detectors.training import (
            DetectorTrainer as BaseDetectorAdapter,
            SourceLineageResolver,
        )
        from evaluation.detection_metrics import rows_equivalent

        day = "2018-04-06"
        lo, hi = date_bounds(day)
        W = 900_000_000_000
        for template, profile in [
            ("velox_edge_semantic", "velox"),
            ("orthrus_ano_temporal_node", "orthrus_non_snooped"),
        ]:
            with (
                self.subTest(template=template),
                tempfile.TemporaryDirectory() as directory,
            ):
                work = Path(directory)
                cfg = build_config(profile, "CADETS_E3", directory, {}, use_cpu=True)
                (
                    cfg.dataset.train_dates,
                    cfg.dataset.val_dates,
                    cfg.dataset.test_dates,
                ) = ([], [], [day])
                cfg.training.node_hid_dim = 128
                times = list(range(1, 1025)) + [1500, 1501]
                edges = [
                    Edge(
                        edge_id=f"edge:{i:08}:{i:020}",
                        src_uuid=f"node:{i%3}",
                        dst_uuid=f"node:{(i+1)%3}",
                        relation="EVENT_WRITE" if i % 2 else "EVENT_READ",
                        event_ns=lo + t * 10**9,
                        source_row_key=str(i),
                    )
                    for i, t in enumerate(times)
                ]
                events = [
                    (
                        e.src_uuid[5:],
                        e.src_uuid[5:],
                        e.relation,
                        e.dst_uuid[5:],
                        e.dst_uuid[5:],
                        f"{i:08}",
                        e.event_ns,
                        i,
                    )
                    for i, e in enumerate(edges)
                ]
                cursor, connection = Mock(), Mock()
                cursor.fetchall.return_value = events
                with patch.object(
                    official,
                    "init_database_connection",
                    return_value=(cursor, connection),
                ):
                    official.gen_edge_fused_tw(
                        {str(i): ("file", f"file path{i}") for i in range(3)}, cfg
                    )
                Word2Vec(
                    sentences=[["file", "path0", "path1", "path2"]],
                    vector_size=128,
                    min_count=1,
                    workers=1,
                    seed=12,
                ).save(str(work / "word2vec"))
                atomic_json(
                    work / "configuration",
                    {k: v for k, v in cfg.items() if k != "database"},
                )
                atomic_json(
                    work / "calibration",
                    {
                        "split": "validation",
                        "sorted_benign_scores": [0.0, 1.0, 2.0, 10.0],
                    },
                )
                torch.save({}, work / "weights")
                torch.save([], work / "normal_history")
                descriptor = {
                    "template_id": template,
                    "max_nodes": 3,
                    "device": "cpu",
                    **{
                        name: {"path": str(work / name), "hash": file_hash(work / name)}
                        for name in [
                            "configuration",
                            "calibration",
                            "weights",
                            "word2vec",
                            "normal_history",
                        ]
                    },
                }

                # 为原生推理测试返回固定节点与输入事件关联。
                def resolver(uuid, boundary):
                    i = int(uuid[5:])
                    return i, "file", {"type": "file", "path": f"path{i}"}

                backend = FrozenCoreBackend(descriptor, resolver)
                embeddings = {
                    str(i): backend._embedding("file", resolver(f"node:{i}", hi)[2])
                    for i in range(3)
                }
                paths = sorted(Path(cfg.construction._graphs_dir).glob("graph_*/*"))
                features.feat_inference(
                    embeddings,
                    gen_relation_onehot(get_rel2id(cfg)),
                    gen_relation_onehot(get_node_map()),
                    [str(p) for p in paths],
                    str(work / "embeds/test"),
                    cfg,
                )
                raw = load_data_list(str(work / "embeds"), "test", cfg)
                normal = raw[0][:1].clone()
                normal.t = normal.t - 2 * W
                history = [normal] if "tgn" in cfg.training.encoder.used_methods else []
                # Production freezes normal history through PyG TemporalDataLoader.
                frozen_history = [
                    b for g in history for b in custom_temporal_data_loader(g, 1024)
                ]
                torch.save(frozen_history, work / "normal_history")
                descriptor["normal_history"]["hash"] = file_hash(
                    work / "normal_history"
                )
                full = collate_temporal_data(history + raw)
                reindexer = GraphReindexer(
                    device="cpu",
                    num_nodes=3,
                    fix_buggy_graph_reindexer=cfg.batching.fix_buggy_graph_reindexer,
                )
                # Independent official feature batching includes the frozen normal prefix.
                data = run_intra_graph_batching(
                    [[history], [], [raw]], full, "cpu", 3, cfg, reindexer
                )
                data = run_reindexing_preprocessing(data, reindexer, "cpu", cfg)
                torch.manual_seed(12)
                model = build_model(data[2][0][0], "cpu", cfg, 3)
                torch.save(model.state_dict(), work / "weights")
                descriptor["weights"]["hash"] = file_hash(work / "weights")
                offline = BaseDetectorAdapter.__new__(BaseDetectorAdapter)
                offline.cfg, offline.model, offline.data = cfg, model, (*data, 3)
                offline.calibration = {
                    "sorted_benign_scores": [0.0, 1.0, 2.0, 10.0],
                    "threshold": 10.0,
                }
                offline.template_id, offline.partition, offline.seed = (
                    template,
                    "CADETS_E3",
                    12,
                )
                offline.work, offline.source_identity = work, {}
                torch.save(model.state_dict(), work / "final_detector.pt")
                cursor.fetchall.side_effect = [
                    [(str(i), str(i)) for i in range(3)],
                    [],
                    [],
                ]
                with patch(
                    "preprocessing.datasets.init_database_connection",
                    return_value=(cursor, connection),
                ):
                    lineage = SourceLineageResolver(cfg)
                    expected = offline.score_stream(lineage)["rows"]
                    lineage.close()
                backend = FrozenCoreBackend(descriptor, resolver)
                actual = []
                for start in range(lo, hi, W):
                    inputs = [e for e in edges if start <= e.event_ns < start + W]
                    rows, _ = measure_window(
                        backend, template, start, start + W, inputs
                    )
                    actual.extend(rows)
                    if start == lo + W:
                        state = backend.snapshot()
                        backend = FrozenCoreBackend(descriptor, resolver)
                        backend.restore(state)
                self.assertTrue(
                    rows_equivalent(actual, expected, 1e-7, 1e-6), (actual, expected)
                )
                self.assertEqual(backend.processing_status()["pending_events"], 0)


# 直接运行本文件时启动命令行入口。
if __name__ == "__main__":
    unittest.main()
