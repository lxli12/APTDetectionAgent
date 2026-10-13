# 回归测试：知识规范化、词法排序与合成神经检索。
"""Local development checks: synthetic neural scores are never experimental results."""

from collections import Counter
import os
from pathlib import Path

import numpy as np
import pytest

from storage import atomic_json, digest, file_hash
from env.knowledge import identity, verify_artifact
from env.knowledge import load_config
from env.knowledge import normalize, generic_description
from env.knowledge import build_lexical, bm25
from env.knowledge import FrozenAttackKnowledgeService

ROOT = Path(__file__).resolve().parents[1]


# 加载并规范化知识检索测试语料。
@pytest.fixture(scope="module")
def corpus():
    config = load_config(
        Path(
            os.environ.get(
                "APT_TEST_KNOWLEDGE_CONFIG", ROOT / "configs/knowledge/attack.yaml"
            )
        )
    )
    return config, normalize(config)


# 在临时目录构建可校验的合成知识产物。
@pytest.fixture
def artifact(tmp_path, corpus):
    config, data = corpus
    rows = data["objects"]
    for name, value in {
        "objects.json": rows,
        "relations.json": data["relations"],
        "observable_mapping.json": data["observable_mapping"],
        "lexical.json": build_lexical(rows),
    }.items():
        atomic_json(tmp_path / name, value)
    (tmp_path / "observable_mapping.yaml").write_text(
        config.observable_mapping.read_text()
    )
    np.save(
        tmp_path / "embeddings.npy",
        np.zeros((len(rows), 2), dtype=np.float32),
        allow_pickle=False,
    )
    for name in ("encoder", "reranker"):
        atomic_json(
            tmp_path / f"models/{name}/config.json", {"development_fixture": True}
        )
    files = {
        str(p.relative_to(tmp_path)): file_hash(p)
        for p in tmp_path.rglob("*")
        if p.is_file()
    }
    manifest = {
        **identity(config),
        "status": "COMPLETE",
        "files": files,
        "object_count": len(rows),
        "relation_count": len(data["relations"]),
        "embedding_shape": [len(rows), 2],
    }
    atomic_json(tmp_path / "manifest.json", manifest)
    atomic_json(tmp_path / "checksums.json", files)
    (tmp_path / "READY").write_text(digest(manifest))
    return tmp_path, manifest


# 验证官方 STIX 白名单和关系桥接正确。
def test_official_stix_allowlist_and_relation_bridge(corpus):
    _, data = corpus
    rows = {o["attack_id"]: o for o in data["objects"]}
    counts = Counter(o["object_type"] for o in rows.values())
    assert counts["technique"] > 200 and counts["sub_technique"] > 400
    assert not set(counts) & {"software", "group", "campaign", "analytic"}
    assert rows["T1059.004"]["parent_id"] == "T1059"
    assert "Linux" in rows["T1059.004"]["platforms"]
    assert "process_start" in rows["T1059.004"]["observable_types"]
    assert any("Android" in o["platforms"] for o in rows.values())
    assert not any(
        o["attack_id"].startswith(("G0", "S0", "C0", "AN0")) for o in rows.values()
    )
    assert all(r["source"] in rows and r["target"] in rows for r in data["relations"])
    assert all("uses" != r["relation"] for r in data["relations"])


# 验证知识来源指纹或映射错误时拒绝继续。
def test_source_hash_and_mapping_fail_closed(tmp_path, corpus):
    config, _ = corpus
    bad = config.model_copy(deep=True)
    bad.sources[0].sha256 = "sha256:" + "0" * 64
    with pytest.raises(ValueError, match="checksum"):
        normalize(bad)
    bad = config.model_copy(deep=True)
    text = config.observable_mapping.read_text().replace(
        "EVENT_CLONE", "INVENTED_RELATION"
    )
    mapping = tmp_path / "map.yaml"
    mapping.write_text(text)
    bad.observable_mapping = mapping
    with pytest.raises(ValueError, match="unsupported provenance"):
        normalize(bad)


# 验证知识查询不暴露具体攻击过程段落。
def test_procedure_paragraph_not_exposed():
    text = "Generic fact.\n\n[Group](https://attack.mitre.org/groups/G0001) used a tool.\n\nAnother fact.(Citation: Example)"
    result = generic_description(text)
    assert result == "Generic fact.\n\nAnother fact."


# 验证知识清单可验证且篡改能被发现。
def test_verified_manifest_and_tamper(artifact):
    root, manifest = artifact
    assert verify_artifact(root, digest(manifest)) == manifest
    with pytest.raises(ValueError, match="manifest hash"):
        verify_artifact(root, "sha256:" + "0" * 64)
    (root / "objects.json").write_text("[]")
    with pytest.raises(ValueError, match="integrity"):
        verify_artifact(root)


# 验证神经检索遵守筛选、数量与不可变约束。
def test_filtered_neural_retrieval_bounded_and_immutable(artifact):
    root, _ = artifact
    service = FrozenAttackKnowledgeService(root)

    # 提供固定语义分数和重排结果的神经检索替身。
    class NeuralFixture:
        # 生成可预测的合成语义相关度分数。
        def semantic_scores(self, query, candidates):
            assert all("Linux" in service.objects[i]["platforms"] for i in candidates)
            return {i: 1.0 for i in candidates}

        # 生成可预测的合成重排分数。
        def rerank(self, query, documents):
            assert len(documents) <= 40
            return [float("T1059.004" in text) for text in documents]

    service._neural = NeuralFixture()
    args = {
        "query": "T1059.004",
        "platforms": ["Linux"],
        "object_levels": ["sub_technique"],
        "evidence_refs": ["EV-known"],
        "top_k": 2,
    }
    first = service.execute("search_attack_knowledge", args, "call-1")
    second = service.execute("search_attack_knowledge", args, "call-2")
    assert len(first["knowledge_cards"]) == 2
    card = first["knowledge_cards"][0]
    assert card["attack_id"] == "T1059.004"
    assert card["knowledge_id"] == second["knowledge_cards"][0]["knowledge_id"]
    assert card["produced_by_call_id"] == "call-1"
    assert "one_hop_relations" in card["retrieval_path"]
    assert "evidence_card_ids" not in first
    page = service.execute(
        "search_attack_knowledge", {**args, "cursor": first["page"]["cursor"]}, "call-3"
    )
    assert {c["knowledge_id"] for c in first["knowledge_cards"]}.isdisjoint(
        c["knowledge_id"] for c in page["knowledge_cards"]
    )
    with pytest.raises(ValueError, match="cursor"):
        service.execute(
            "search_attack_knowledge",
            {**args, "query": "different", "cursor": first["page"]["cursor"]},
            "call-4",
        )


# 验证知识查询必须声明依据并遵守边界。
def test_knowledge_requires_basis_and_bounds(artifact):
    service = FrozenAttackKnowledgeService(artifact[0])
    with pytest.raises(ValueError, match="requires observed"):
        service.execute("search_attack_knowledge", {"query": "shell"}, "c")
    with pytest.raises(ValueError, match="top_k"):
        service.execute(
            "search_attack_knowledge",
            {"query": "shell", "knowledge_gap_id": "gap", "top_k": 9999},
            "c",
        )
    with pytest.raises(ValueError, match="one hop"):
        service.execute(
            "expand_attack_relations", {"attack_id": "T1059", "depth": 2}, "c"
        )
    with pytest.raises(ValueError, match="absent"):
        service.execute("get_attack_object", {"attack_id": "G0001"}, "c")
    result = service.execute(
        "search_attack_knowledge",
        {"query": "shell", "knowledge_gap_id": "gap", "platforms": ["FreeBSD"]},
        "c",
    )
    assert result["knowledge_cards"] == []


# 验证BM25 词法排序反映查询相关度。
def test_bm25_lexical_relevance():
    index = {
        "counts": [{"process": 2}, {"file": 3}],
        "document_frequency": {"process": 1, "file": 1},
        "lengths": [2, 3],
    }
    scores = bm25(index, "process", [0, 1], 1.5, 0.75)
    assert scores[0] > 0 and scores[1] == 0


# 验证战术关系查询遵守领域范围。
def test_tactic_relationship_respects_domain(corpus):
    _, data = corpus
    by_id = {o["attack_id"]: o for o in data["objects"]}
    for relation in data["relations"]:
        if relation["relation"] == "belongs_to":
            assert set(by_id[relation["source"]]["domains"]) & set(
                by_id[relation["target"]]["domains"]
            )


# 验证精确知识 ID 在近似候选截断后仍保留。
def test_exact_id_survives_candidate_cutoff(artifact, monkeypatch):
    """An exact allowed ID is retained even when both approximate ranks omit it."""
    service = FrozenAttackKnowledgeService(artifact[0])
    exact = service.by_id["T1059.004"]
    service.config.update(
        lexical_candidates=1, semantic_candidates=1, rerank_candidates=2
    )

    # 构造故意遗漏精确命中的近似排序场景。
    class AdversarialRanks:
        # 将精确 ID 放到语义排名截断之外。
        def semantic_scores(self, query, candidates):
            return {i: -100.0 if i == exact else 1.0 for i in candidates}

        # 返回不利于精确 ID 的重排结果。
        def rerank(self, query, documents):
            return [0.0] * len(documents)

    monkeypatch.setattr(
        "env.knowledge.bm25",
        lambda index, query, candidates, k1, b: {
            i: -100.0 if i == exact else 1.0 for i in candidates
        },
    )
    service._neural = AdversarialRanks()
    result = service.execute(
        "search_attack_knowledge",
        {"query": "T1059.004", "knowledge_gap_id": "gap", "top_k": 1},
        "call",
    )
    assert result["knowledge_cards"][0]["attack_id"] == "T1059.004"
