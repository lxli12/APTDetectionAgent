"""真实小模型与事件窗口的接线回归；不需要数据库或服务器实验。"""

import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from detectors.service import FrozenReconstructionBackend, load_backends, measure_window
from env.schemas import Edge, Node
from preprocessing.features import nodlink_label
from storage import atomic_json, file_hash
from tests.audit.test_feature_views import tiny_view


class WindowBoundaryTests(unittest.TestCase):
    def test_complete_intervals_empty_windows_and_future_rejection(self):
        backend = FrozenReconstructionBackend.__new__(FrozenReconstructionBackend)
        backend.interval, backend.end = 10, None
        backend.graph_buffer = None
        edges = [Edge.model_validate(e) for e in tiny_view()["edges"]]
        self.assertEqual(
            [b[:2] for b in backend.native_batches(0, 20, edges)], [(10, 20)]
        )
        self.assertEqual(list(backend.native_batches(20, 30, [])), [])
        self.assertEqual(backend.end, 30)
        with self.assertRaises(ValueError):
            list(backend.native_batches(20, 30, []))
        with self.assertRaises(ValueError):
            list(backend.native_batches(30, 40, edges))

    def test_remote_field_selection_has_no_ipv6_rewriting(self):
        for address in ["0", "::1", "::ffff:192.0.2.1", "2001:db8::1"]:
            n = Node(
                node_uuid="node:n",
                node_type="netflow",
                attributes={
                    "src_addr": "not-used",
                    "dst_addr": address,
                    "dst_port": "443",
                },
            )
            self.assertEqual(nodlink_label(n), address + " 443")


HAS_MODELS = all(
    importlib.util.find_spec(m) for m in ["torch", "torch_geometric", "gensim", "nltk"]
)


@unittest.skipUnless(HAS_MODELS, "optional model dependencies unavailable")
class RealModelStreamTests(unittest.TestCase):
    def setUp(self):
        import torch
        from gensim.models import FastText
        from detectors.models import NODLINKModel

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        text = self.root / "text"
        text.mkdir()
        ft = FastText(
            sentences=[["program", "data", "peer"]] * 3,
            vector_size=256,
            min_count=1,
            workers=1,
            epochs=1,
            seed=12,
        )
        ft.save(str(text / "fasttext.pkl"))
        atomic_json(text / "text.json", {"fit_split": "train"})
        torch.manual_seed(12)
        self.model = NODLINKModel(device="cpu")
        torch.save({"state_dict": self.model.state_dict()}, self.root / "weights.pt")
        atomic_json(
            self.root / "calibration.json",
            {"threshold": 1.0, "sorted_benign_scores": [0.0, 1.0, 2.0]},
        )
        self.descriptor = {
            "kind": "reconstruction",
            "version": 1,
            "template_id": "nodlink_process_reconstruction",
            "partition": "CADETS_E3",
            "profile": {"epochs": 2, "device": "cpu"},
            "seed": 12,
            "window_ns": 20,
            "source_snapshot_hash": "sha256:fixture",
            "frozen_config_hash": None,
            "relation_vocabulary": tiny_view()["relation_vocabulary"],
            "implementation": "pidsmaker_fasttext_v1",
            "update_order": "score_before_update",
            "resources": {
                "weights": {
                    "path": str(self.root / "weights.pt"),
                    "hash": file_hash(self.root / "weights.pt"),
                },
                "calibration": {
                    "path": str(self.root / "calibration.json"),
                    "hash": file_hash(self.root / "calibration.json"),
                },
                "text": {
                    "path": str(text),
                    "files": {p.name: file_hash(p) for p in text.iterdir()},
                },
            },
        }
        self.nodes = {
            n["node_uuid"]: Node.model_validate(n) for n in tiny_view()["nodes"]
        }
        self.calls = []
        owner = self

        class Dataset:
            def node(self, uuid, visibility):
                owner.calls.append((uuid, visibility))
                return owner.nodes[uuid]

        self.dataset = Dataset()

    def test_real_forward_snapshot_and_no_score_cache(self):
        from preprocessing.features import nodlink_features
        from detectors.inference import reconstruction_scores, reconstruction_rows
        import torch

        backend = load_backends({"n": self.descriptor}, self.dataset)["n"]
        edges = [Edge.model_validate(e) for e in tiny_view()["edges"]]
        state = backend.snapshot()
        with patch(
            "storage.iter_visible_rows", side_effect=AssertionError("cached scoring")
        ):
            rows, telemetry = measure_window(backend, "n", 0, 20, edges)
        self.assertEqual(len(rows), 3)
        self.assertGreater(telemetry["inference_ms"], 0)
        self.assertTrue(all(r["available_ns"] == 20 for r in rows))
        self.assertTrue(
            all(r["required_edge_ids"] == ["edge:1", "edge:2"] for r in rows)
        )
        backend.restore(json.loads(json.dumps(state)))
        repeated, _ = measure_window(backend, "n", 0, 20, edges)
        self.assertEqual(rows, repeated)
        view = tiny_view()
        view["split"] = "test"
        data, metadata = nodlink_features(None, view, backend.reference)
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(torch.tensor(state["cpu_rng"], dtype=torch.uint8))
            expected = reconstruction_scores(
                self.descriptor["template_id"], self.model, data
            )
        self.assertEqual(
            rows, reconstruction_rows(expected, metadata, backend.calibration)
        )
        from config import CANDIDATE_METADATA
        from detectors.service import FrozenDetectorRegistry
        from storage import digest

        key = self.descriptor["template_id"]
        registry = FrozenDetectorRegistry(
            "CADETS_E3",
            {
                key: {
                    "partition": "CADETS_E3",
                    "rows": [],
                    "score_hash": digest([]),
                    "threshold": 1.0,
                }
            },
            {key: CANDIDATE_METADATA[key]},
            profile="cold_integrated",
            backends={key: backend},
            qualification_mode=True,
        )
        registry.advance_window(0, 900_000_000_000, edges)
        self.assertEqual(len(registry.rows[key]), 3)
        # 实际改变权重会改变评分，证明不是读取冻结分数。
        with torch.no_grad():
            self.model.decoder.linear3.bias.add_(10)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(12)
            changed = reconstruction_scores(
                self.descriptor["template_id"], self.model, data
            )
        self.assertNotEqual(expected, changed)
        backend.reset()
        self.assertEqual(measure_window(backend, "n", 20, 40, [])[0], [])

    def test_native_graph_waits_for_closure_and_restores_pending_events(self):
        from preprocessing.datasets import date_bounds

        begin, end = date_bounds("1970-01-01")
        descriptor = {
            **self.descriptor,
            "graph_mode": "pidsmaker",
            "test_dates": ["1970-01-01"],
        }
        backend = load_backends({"n": descriptor}, self.dataset)["n"]
        edges = [
            Edge.model_validate({**e, "event_ns": e["event_ns"] + begin})
            for e in tiny_view()["edges"]
        ]
        self.assertEqual(measure_window(backend, "n", begin, begin + 20, edges)[0], [])
        state = json.loads(json.dumps(backend.snapshot()))
        rows = measure_window(backend, "n", begin + 20, end, [])[0]
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(r["available_ns"] == end for r in rows))
        backend.restore(state)
        self.assertEqual(rows, measure_window(backend, "n", begin + 20, end, [])[0])

    def test_ocr_actual_forward_with_full_graph_loader(self):
        # 无本地采样扩展时，用确定的全图邻居批次验证真实OCR模型前向；
        # 不声称此测试覆盖服务器NeighborLoader采样实现。
        import torch
        from detectors.models import OCRAPTModel
        from preprocessing.features import ocr_features

        profile = {"gpu": -1, "num_relations": 2, "hid_dim": 4, "num_neigh": -1}
        model = OCRAPTModel(**profile)
        model.num_nodes, model.in_dim = 3, 4
        model.model = model.init_model(**model.kwargs)
        model.model.c = torch.zeros(4)
        model.model.r = torch.tensor(0.0)
        torch.save(
            {
                "state_dict": model.model.state_dict(),
                "num_nodes": 3,
                "in_dim": 4,
                "center": model.model.c,
                "radius": model.model.r,
            },
            self.root / "ocr.pt",
        )
        descriptor = {
            **self.descriptor,
            "template_id": "ocrapt_local_subgraph",
            "implementation": "ocr_relation_degree_v1",
            "profile": profile,
            "resources": {
                "weights": {
                    "path": str(self.root / "ocr.pt"),
                    "hash": file_hash(self.root / "ocr.pt"),
                },
                "calibration": self.descriptor["resources"]["calibration"],
            },
        }
        backend = load_backends({"o": descriptor}, self.dataset)["o"]
        data, _ = ocr_features(None, tiny_view())
        with torch.no_grad():
            embedding = model.model(data.x, data.edge_index, data.edge_attr)
            expected = model.model.loss_func(embedding, train=False)[1].tolist()

        def full_graph(data, *args, **kwargs):
            data = data.clone()
            data.batch_size = len(data.x)
            data.n_id = torch.arange(len(data.x))
            return [data]

        with patch("detectors.models.NeighborLoader", full_graph):
            rows, _ = measure_window(
                backend,
                "o",
                0,
                20,
                [Edge.model_validate(e) for e in tiny_view()["edges"]],
            )
        self.assertEqual([r["score"] for r in rows], expected)
        self.assertTrue(torch.equal(backend.model.model.c, model.model.c))
        self.assertTrue(torch.equal(backend.model.model.r, model.model.r))

    def test_preparation_publishes_loadable_frozen_resources(self):
        from detectors.training import prepare_reconstruction_detector
        from preprocessing.datasets import date_bounds

        begin, end = date_bounds("1970-01-01")
        index = {
            "partition": "CADETS_E3",
            "source_snapshot_hash": "sha256:fixture",
            "graph_mode": "pidsmaker",
            "window_ns": 900_000_000_000,
            "test_dates": ["1970-01-01"],
            "views": {},
        }
        for split in ("train", "validation", "test"):
            view = tiny_view()
            view.update(
                split=split, start_ns=begin, end_ns=begin + 20, available_ns=end
            )
            for edge in view["edges"]:
                edge["event_ns"] += begin
            for node in view["nodes"]:
                node["attributes"] = {
                    "cmd": "common " + node["node_uuid"],
                    "path": "common /" + node["node_uuid"],
                }
            path = self.root / (split + ".json")
            atomic_json(path, view)
            index["views"][split] = [{"path": str(path), "hash": file_hash(path)}]
        atomic_json(self.root / "views.json", index)
        artifact = prepare_reconstruction_detector(
            {
                "source_index": str(self.root / "views.json"),
                "template": "nodlink_process_reconstruction",
                "implementation_root": str(self.root),
                "profile": {"epochs": 1, "device": "cpu"},
                "seed": 12,
                "embedding_epochs": 1,
                "artifact_store": str(self.root / "processed"),
                "result_run": str(self.root / "run"),
                "output": str(self.root / "scratch"),
            }
        )
        descriptor = artifact["runtime_backend"]
        self.assertEqual(descriptor["graph_mode"], "pidsmaker")
        self.assertIn("text", artifact["dependency_hashes"])
        self.assertTrue(
            Path(descriptor["resources"]["text"]["path"], "fasttext.pkl").is_file()
        )
        backend = load_backends({"n": descriptor}, self.dataset)["n"]
        self.assertFalse(backend.uses_precomputed_scores)

    def test_changed_weights_rejected_before_model_load(self):
        (self.root / "weights.pt").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "frozen model"):
            load_backends({"n": self.descriptor}, self.dataset)

    def test_reference_tokenization_and_reverse_edge_multiplicity(self):
        from preprocessing.features import tokenize_netflow, nodlink_features
        from nltk.tokenize import word_tokenize

        backend = load_backends({"n": self.descriptor}, self.dataset)["n"]
        text = "::ffff:192.0.2.1 443"
        self.assertEqual(
            tokenize_netflow(text),
            word_tokenize(text.replace(":", " : ").replace(".", " . ")),
        )
        view = tiny_view()
        extra = copy.deepcopy(view["edges"][0])
        extra["edge_id"] = "edge:3"
        view["edges"].append(extra)
        data, _ = nodlink_features(None, view, backend.reference)
        self.assertEqual(data.edge_index.shape[1], 6)


if __name__ == "__main__":
    unittest.main()
