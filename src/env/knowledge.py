"""离线知识规范化与索引构建，以及冻结知识查询。"""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Literal
from uuid import UUID
import base64
import fcntl
import importlib.metadata
import json
import math
import os
import re
import shutil
import tempfile

from pydantic import BaseModel, ConfigDict, Field, model_validator
import yaml

from env.tools.feedback import PublicValidationError
from storage import atomic_json, canonical, digest, file_hash

# 定义知识来源、模型版本与检索上限的严格配置。


# ── 知识来源与检索配置 ──
# 拒绝知识配置中的未知字段。
class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# 声明官方知识来源及固定文件身份。
class Source(StrictModel):
    domain: Literal["enterprise-attack", "mobile-attack"]
    path: Path
    sha256: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")


# 声明本地检索模型的固定版本。
class ModelRevision(StrictModel):
    model_id: str
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")


# 设置词法、语义候选与重排数量限制。
class RetrievalConfig(StrictModel):
    encoder: ModelRevision
    reranker: ModelRevision
    embedding_batch_size: int = Field(default=32, ge=1)
    lexical_candidates: int = Field(default=40, ge=1)
    semantic_candidates: int = Field(default=40, ge=1)
    rerank_candidates: int = Field(default=40, ge=1)
    top_k: int = Field(default=10, ge=1)
    max_top_k: int = Field(default=20, ge=1)
    max_relation_limit: int = Field(default=30, ge=1)
    max_description_chars: int = Field(default=2500, ge=100)
    bm25_k1: float = Field(default=1.5, gt=0)
    bm25_b: float = Field(default=0.75, ge=0, le=1)

    # 检查检索候选数与最终结果上限的关系。
    @model_validator(mode="after")
    def candidate_limits(self):
        if self.top_k > self.max_top_k or self.max_top_k > self.rerank_candidates:
            raise ValueError("top_k <= max_top_k <= rerank_candidates required")
        return self


# 汇总知识来源、模型及检索配置。
class KnowledgeConfig(StrictModel):
    schema_version: Literal[1] = 1
    knowledge_version: str
    sources: list[Source] = Field(min_length=1)
    observable_mapping: Path
    output_root: Path
    retrieval: RetrievalConfig


# 读取并验证知识准备配置。
def load_config(path):
    path = Path(path).resolve()
    config = KnowledgeConfig.model_validate(yaml.safe_load(path.read_text()))
    for source in config.sources:
        source.path = (path.parent / source.path).resolve()
    config.observable_mapping = (path.parent / config.observable_mapping).resolve()
    config.output_root = (path.parent / config.output_root).resolve()
    return config


normalize_NORMALIZATION_VERSION = "attack-allowlist-v1"
# 限定可进入运行时知识库的对象类型。
normalize_OBJECT_TYPES = {
    "attack-pattern": "technique",
    "x-mitre-tactic": "tactic",
    "x-mitre-data-source": "data_source",
    "x-mitre-data-component": "data_component",
    "x-mitre-detection-strategy": "detection_strategy",
    "course-of-action": "mitigation",
}
# 限定可公开查询的知识结构关系类型。
normalize_RELATION_TYPES = {
    "subtechnique_of",
    "belongs_to",
    "applies_to",
    "observable_by",
    "detected_by",
    "mitigated_by",
}


# 从外部引用中提取 ATT&CK 标识。
def attack_id(obj):
    for ref in obj.get("external_references", []):
        if ref.get("source_name") in {"mitre-attack", "mitre-mobile-attack"}:
            if ref.get("external_id"):
                return ref["external_id"]
    return obj["id"]


# 清理描述中的非通用内容以保留知识解释。
def generic_description(text):
    # Exclude complete paragraphs linking to CTI/procedure entities. The original
    # remains in the raw bundle; no replacement fact is invented.
    forbidden = r"(?:attack\.mitre\.org)?/(?:groups|campaigns|software)/"
    paragraphs = [p for p in text.split("\n\n") if not re.search(forbidden, p)]
    return re.sub(r"\(Citation:[^)]+\)", "", "\n\n".join(paragraphs)).strip()


# 判断 STIX 对象是否仍有效且未被撤销。
def _alive(obj):
    return not obj.get("revoked", False) and not obj.get("x_mitre_deprecated", False)


# ── 公开知识规范化 ──
# 读取并校验固定官方知识来源。
def load_sources(config):
    raw = {}
    # 读取固定来源并校验版本、对象身份和字段类型。
    for source in config.sources:
        if file_hash(source.path) != source.sha256:
            raise ValueError("STIX source checksum mismatch")
        bundle = json.loads(source.path.read_text())
        if bundle.get("type") != "bundle" or not isinstance(
            bundle.get("objects"), list
        ):
            raise ValueError("STIX bundle required")
        collections = [
            o for o in bundle["objects"] if o.get("type") == "x-mitre-collection"
        ]
        if (
            len(collections) != 1
            or "attack-v" + collections[0]["x_mitre_version"]
            != config.knowledge_version
            or collections[0]["name"]
            != {
                "enterprise-attack": "Enterprise ATT&CK",
                "mobile-attack": "Mobile ATT&CK",
            }[source.domain]
        ):
            raise ValueError("STIX collection version mismatch")
        for obj in bundle["objects"]:
            if not isinstance(obj.get("id"), str) or not obj["id"].startswith(
                obj["type"] + "--"
            ):
                raise ValueError("invalid STIX object identity")
            UUID(obj["id"].split("--", 1)[1])
            if obj["type"] in {
                *normalize_OBJECT_TYPES,
                "relationship",
                "x-mitre-analytic",
            }:
                if obj.get("spec_version") != "2.1" or not obj.get("modified"):
                    raise ValueError("STIX 2.1 versioned object required")
                for timestamp in ("created", "modified"):
                    if (
                        not isinstance(obj.get(timestamp), str)
                        or datetime.fromisoformat(
                            obj[timestamp].replace("Z", "+00:00")
                        ).tzinfo
                        is None
                    ):
                        raise ValueError("STIX timestamps must have a timezone")
                for flag in (
                    "revoked",
                    "x_mitre_deprecated",
                    "x_mitre_is_subtechnique",
                ):
                    if flag in obj and type(obj[flag]) is not bool:
                        raise ValueError("invalid STIX boolean")
                if obj["type"] in normalize_OBJECT_TYPES:
                    if not isinstance(obj.get("name"), str) or not obj["name"]:
                        raise ValueError("STIX knowledge objects require a name")
                    if not isinstance(obj.get("description", ""), str):
                        raise ValueError("invalid STIX description")
                if obj["type"] == "relationship":
                    for field in ("source_ref", "target_ref", "relationship_type"):
                        if not isinstance(obj.get(field), str) or not obj[field]:
                            raise ValueError("invalid STIX relationship")
            previous = raw.get(obj["id"])
            if previous and previous != obj:
                # Domains can contain the same object at different revisions;
                # only deterministic latest modified is retained.
                if previous.get("modified") == obj.get("modified"):
                    raise ValueError("conflicting STIX object at identical revision")
                obj = max((previous, obj), key=lambda x: x.get("modified", ""))
            raw[obj["id"]] = obj
    return raw


# 检查可观测特征映射的字段与引用合法性。
def validate_mapping(mapping, objects):
    if (
        set(mapping)
        != {"schema_version", "source", "schema_source", "primitives", "limitations"}
        or mapping["schema_version"] != 1
    ):
        raise ValueError("invalid observable mapping schema")
    # 统一使用预处理层定义的关系词表，避免读取源码文件。
    from preprocessing.datasets import source_relations

    vocabulary = set(source_relations("CADETS_E3")) | set(source_relations("optc_h201"))
    components = {
        x["attack_id"] for x in objects.values() if x["object_type"] == "data_component"
    }
    # 验证可观测原语映射的字段和知识对象引用。
    for primitive, rule in mapping["primitives"].items():
        if not re.fullmatch(r"[a-z_]+", primitive) or set(rule) != {
            "data_components",
            "relations",
            "node_types",
        }:
            raise ValueError("invalid observable primitive")
        if (
            not rule["data_components"]
            or not set(rule["data_components"]) <= components
        ):
            raise ValueError("observable mapping references unknown data component")
        if (
            not rule["relations"]
            or not set(rule["relations"]) <= vocabulary
            or not rule["node_types"]
        ):
            raise ValueError(
                "observable mapping references unsupported provenance schema"
            )


# 筛选允许字段与结构关系并生成规范化知识对象。
def normalize(config):
    raw = load_sources(config)
    selected = {
        k: v
        for k, v in raw.items()
        if v["type"] in normalize_OBJECT_TYPES and _alive(v)
    }
    objects = {}
    # 提取允许字段并将选定对象转换为统一知识记录。
    for sid, obj in sorted(selected.items()):
        oid = attack_id(obj)
        if oid in objects and objects[oid]["source_object_ids"] != [sid]:
            raise ValueError("ambiguous ATT&CK external ID")
        level = normalize_OBJECT_TYPES[obj["type"]]
        if obj.get("x_mitre_is_subtechnique"):
            level = "sub_technique"
        objects[oid] = {
            "attack_id": oid,
            "object_type": level,
            "name": obj["name"],
            "description": generic_description(obj.get("description", "")),
            "parent_id": None,
            "tactics": [],
            "platforms": sorted(obj.get("x_mitre_platforms", [])),
            "data_components": [],
            "data_component_ids": [],
            "observable_types": [],
            "source_object_ids": [sid],
            "source_refs": [f"official-stix:{sid}@{obj['modified']}"],
            "modified": obj["modified"],
            "domains": sorted(obj.get("x_mitre_domains", [])),
        }
    sid_to_id = {sid: attack_id(obj) for sid, obj in selected.items()}
    tactics = {
        (domain, obj.get("x_mitre_shortname")): sid_to_id[sid]
        for sid, obj in selected.items()
        if obj["type"] == "x-mitre-tactic"
        for domain in obj.get("x_mitre_domains", [])
    }
    relationships = {}

    def relate(source, relation, target, provenance):
        if source not in objects or target not in objects:
            return
        key = (source, relation, target)
        row = relationships.setdefault(
            key,
            {
                "source": source,
                "relation": relation,
                "target": target,
                "source_object_ids": [],
            },
        )
        row["source_object_ids"] = sorted(
            set(row["source_object_ids"]) | set(provenance)
        )

    for sid, obj in selected.items():
        oid = sid_to_id[sid]
        if obj["type"] != "attack-pattern":
            continue
        phases = sorted(
            {
                p["phase_name"]
                for p in obj.get("kill_chain_phases", [])
                if p.get("kill_chain_name") in {"mitre-attack", "mitre-mobile-attack"}
            }
        )
        objects[oid]["tactics"] = phases
        for phase in phases:
            for domain in obj.get("x_mitre_domains", []):
                if (domain, phase) in tactics:
                    relate(oid, "belongs_to", tactics[(domain, phase)], [sid])
        for platform in objects[oid]["platforms"]:
            pid = "platform:" + platform
            if pid not in objects:
                objects[pid] = {
                    **objects[oid],
                    "attack_id": pid,
                    "object_type": "platform",
                    "name": platform,
                    "description": "Platform value in official ATT&CK x_mitre_platforms.",
                    "parent_id": None,
                    "tactics": [],
                    "platforms": [platform],
                    "source_object_ids": [sid],
                    "source_refs": list(objects[oid]["source_refs"]),
                }
            else:
                objects[pid]["source_object_ids"] = sorted(
                    set(objects[pid]["source_object_ids"]) | {sid}
                )
                objects[pid]["source_refs"] = sorted(
                    set(objects[pid]["source_refs"]) | set(objects[oid]["source_refs"])
                )
            relate(oid, "applies_to", pid, [sid])
    # 只把允许的结构关系纳入知识关联索引。
    for sid, obj in raw.items():
        if obj["type"] != "relationship" or not _alive(obj):
            continue
        source, target = sid_to_id.get(obj.get("source_ref")), sid_to_id.get(
            obj.get("target_ref")
        )
        if not source or not target:
            continue
        kind = obj.get("relationship_type")
        if kind == "subtechnique-of":
            relate(source, "subtechnique_of", target, [sid])
            objects[source]["parent_id"] = target
        elif kind == "mitigates" and objects[source]["object_type"] == "mitigation":
            relate(target, "mitigated_by", source, [sid])
        elif kind == "detects":
            level = objects[source]["object_type"]
            if level == "data_component":
                relate(target, "observable_by", source, [sid])
            elif level == "detection_strategy":
                relate(target, "detected_by", source, [sid])
                # ATT&CK v18+ bridges strategy -> analytic -> data component.
                # Analytics are used ONLY for structural references, never text
                # or separately queryable objects (outside the allow-list).
                strategy = raw[obj["source_ref"]]
                for aid in strategy.get("x_mitre_analytic_refs", []):
                    analytic = raw.get(aid, {})
                    if not _alive(analytic):
                        continue
                    for ref in analytic.get("x_mitre_log_source_references", []):
                        dc = sid_to_id.get(ref.get("x_mitre_data_component_ref"))
                        if dc:
                            relate(
                                target,
                                "observable_by",
                                dc,
                                [sid, obj["source_ref"], aid],
                            )
                            objects[source]["data_component_ids"].append(dc)
                    objects[source]["platforms"] += analytic.get(
                        "x_mitre_platforms", []
                    )
    for row in relationships.values():
        if row["relation"] == "observable_by":
            objects[row["source"]]["data_component_ids"].append(row["target"])
    mapping = yaml.safe_load(config.observable_mapping.read_text())
    validate_mapping(mapping, objects)
    for obj in objects.values():
        ids = set(obj["data_component_ids"])
        if obj["object_type"] == "data_component":
            ids.add(obj["attack_id"])
        obj["data_component_ids"] = sorted(ids)
        obj["data_components"] = sorted({objects[oid]["name"] for oid in ids})
        obj["platforms"] = sorted(set(obj["platforms"]))
        obj["observable_types"] = sorted(
            p
            for p, rule in mapping["primitives"].items()
            if ids & set(rule["data_components"])
        )
    return {
        "objects": [objects[k] for k in sorted(objects)],
        "relations": [relationships[k] for k in sorted(relationships)],
        "observable_mapping": mapping,
    }


# 提供确定性词法检索与固定本地神经检索实现。


# ── 词法检索 ──
def tokens(text):
    return re.findall(r"[a-z]+[0-9]+(?:\.[0-9]+)?|[a-z0-9_]+", text.lower())


# 组合知识对象中可检索的文本字段。
def object_text(obj):
    return "\n".join(
        [
            obj["attack_id"],
            obj["name"],
            obj["description"],
            " ".join(obj["tactics"]),
            " ".join(obj["platforms"]),
            " ".join(obj["data_components"]),
        ]
    )


# 构建词项频率与文档长度统计。
def build_lexical(objects):
    counts = [dict(Counter(tokens(object_text(o)))) for o in objects]
    frequencies = Counter(term for doc in counts for term in doc)
    return {
        "counts": counts,
        "document_frequency": dict(frequencies),
        "lengths": [sum(doc.values()) for doc in counts],
    }


# 计算查询与知识文档的 BM25 相关度。
def bm25(index, query, candidates, k1, b):
    n = len(index["counts"])
    average = sum(index["lengths"]) / max(1, n)
    query_terms = set(tokens(query))
    result = {}
    for i in candidates:
        doc, size = index["counts"][i], index["lengths"][i]
        score = 0.0
        for term in query_terms:
            count = doc.get(term, 0)
            if not count:
                continue
            df = index["document_frequency"].get(term, 0)
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            score += (
                idf
                * count
                * (k1 + 1)
                / (count + k1 * (1 - b + b * size / max(1, average)))
            )
        result[i] = score
    return result


# ── 语义检索与重排 ──
# 仅从已校验的产物内加载编码器和重排模型。
class LocalNeuralRetriever:
    """Only verified artifact-local model files; no network, fitting or fallback."""

    def __init__(self, root):
        import numpy as np
        from sentence_transformers import CrossEncoder, SentenceTransformer

        self.np = np
        self.encoder = SentenceTransformer(
            str(root / "models/encoder"),
            local_files_only=True,
            trust_remote_code=False,
            device="cpu",
        )
        self.reranker = CrossEncoder(
            str(root / "models/reranker"),
            local_files_only=True,
            trust_remote_code=False,
            device="cpu",
        )
        self.embeddings = np.load(
            root / "embeddings.npy", allow_pickle=False, mmap_mode="r"
        )

    # 计算查询向量与冻结文档向量的相似度。
    def semantic_scores(self, query, candidates):
        vector = self.encoder.encode(
            [query], normalize_embeddings=True, show_progress_bar=False
        )[0]
        values = self.embeddings[candidates] @ vector
        return dict(zip(candidates, map(float, values)))

    # 对候选知识文本进行神经相关度重排。
    def rerank(self, query, documents):
        return list(
            map(
                float,
                self.reranker.predict(
                    [(query, text) for text in documents], show_progress_bar=False
                ),
            )
        )


# 离线规范化 ATT&CK 数据并构建、封装与校验冻结检索索引。


# ── 索引身份和离线构建 ──
# 计算知识构建相关实现的内容指纹。
def implementation_hash():
    return digest(
        {
            str(p.relative_to(Path(__file__).parent)): file_hash(p)
            for p in sorted(Path(__file__).parent.rglob("*.py"))
        }
    )


# 汇总知识配置、来源与实现的冻结身份。
def identity(config):
    return {
        "schema_version": 1,
        "knowledge_version": config.knowledge_version,
        "sources": [
            {"domain": s.domain, "path": s.path.name, "sha256": s.sha256}
            for s in config.sources
        ],
        "normalization_version": normalize_NORMALIZATION_VERSION,
        "implementation_hash": implementation_hash(),
        "observable_mapping_hash": file_hash(config.observable_mapping),
        "retrieval_config": config.retrieval.model_dump(),
    }


def normalize_to_disk(config):
    data = normalize(config)
    ident = identity(config)
    key = digest(ident)
    root = config.output_root / "normalized" / key[7:]
    root.mkdir(parents=True, exist_ok=True)
    atomic_json(root / "normalized.json", data)
    atomic_json(
        root / "normalization.json",
        {**ident, "status": "NORMALIZED", "normalized_hash": digest(data)},
    )
    return root


# 复制构建索引所需的固定本地模型文件。
def _copy_model(spec, destination, cache_dir, download):
    from huggingface_hub import snapshot_download

    source = snapshot_download(
        repo_id=spec.model_id,
        revision=spec.revision,
        cache_dir=cache_dir,
        local_files_only=not download,
        allow_patterns=["*.json", "*.txt", "*.safetensors", "*.model"],
    )
    shutil.copytree(source, destination, symlinks=False)
    if not list(destination.rglob("*.safetensors")):
        raise ValueError("pinned model must provide safetensors weights")


# 离线生成词法与神经索引并发布知识产物。
def build_index(config, *, cache_dir=None, download_models=False):
    """Explicit offline job; the online service never imports this function."""
    import numpy as np
    from sentence_transformers import CrossEncoder, SentenceTransformer

    norm = normalize_to_disk(config)
    ident = identity(config)
    root = config.output_root / digest(ident)[7:]
    root.parent.mkdir(parents=True, exist_ok=True)
    # 在构建锁内发布知识索引，避免并发产生不完整资源。
    with open(root.with_suffix(".lock"), "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if root.exists():
            verify_artifact(root)
            return root
        temp = Path(tempfile.mkdtemp(prefix=".knowledge-", dir=root.parent))
        try:
            data = json.loads((norm / "normalized.json").read_text())
            atomic_json(temp / "objects.json", data["objects"])
            atomic_json(temp / "relations.json", data["relations"])
            atomic_json(temp / "observable_mapping.json", data["observable_mapping"])
            shutil.copyfile(config.observable_mapping, temp / "observable_mapping.yaml")
            atomic_json(temp / "lexical.json", build_lexical(data["objects"]))
            _copy_model(
                config.retrieval.encoder,
                temp / "models/encoder",
                cache_dir,
                download_models,
            )
            _copy_model(
                config.retrieval.reranker,
                temp / "models/reranker",
                cache_dir,
                download_models,
            )
            encoder = SentenceTransformer(
                str(temp / "models/encoder"),
                local_files_only=True,
                trust_remote_code=False,
                device="cpu",
            )
            vectors = encoder.encode(
                [object_text(o) for o in data["objects"]],
                normalize_embeddings=True,
                batch_size=config.retrieval.embedding_batch_size,
                show_progress_bar=False,
            )
            if (
                vectors.ndim != 2
                or vectors.shape[0] != len(data["objects"])
                or not np.isfinite(vectors).all()
            ):
                raise ValueError("invalid embedding index")
            np.save(temp / "embeddings.npy", vectors, allow_pickle=False)
            reranker = CrossEncoder(
                str(temp / "models/reranker"),
                local_files_only=True,
                trust_remote_code=False,
                device="cpu",
            )
            check = np.asarray(
                reranker.predict(
                    [("process activity", object_text(data["objects"][0]))],
                    show_progress_bar=False,
                )
            )
            if check.size != 1 or not np.isfinite(check).all():
                raise ValueError("invalid pinned reranker output")
            files = {
                str(p.relative_to(temp)): file_hash(p)
                for p in sorted(temp.rglob("*"))
                if p.is_file()
            }
            manifest = {
                **ident,
                "status": "COMPLETE",
                "object_count": len(data["objects"]),
                "relation_count": len(data["relations"]),
                "embedding_shape": list(vectors.shape),
                "runtime_versions": {
                    name: importlib.metadata.version(name)
                    for name in (
                        "sentence-transformers",
                        "numpy",
                        "torch",
                        "huggingface-hub",
                    )
                },
                "files": files,
            }
            atomic_json(temp / "manifest.json", manifest)
            atomic_json(temp / "checksums.json", files)
            (temp / "READY").write_text(digest(manifest))
            verify_artifact(temp)
            for path in temp.rglob("*"):
                if path.is_file():
                    with path.open("rb") as handle:
                        os.fsync(handle.fileno())
            os.rename(temp, root)
            fd = os.open(root.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
            root.with_suffix(".failed.json").unlink(missing_ok=True)
        except BaseException as exc:
            atomic_json(
                root.with_suffix(".failed.json"), {"error_type": type(exc).__name__}
            )
            shutil.rmtree(temp, ignore_errors=True)
            raise
    return root


# 校验知识清单、索引和本地模型文件。
def verify_artifact(path, expected_manifest_hash=None):
    root = Path(path).resolve()
    if not (root / "READY").is_file():
        raise FileNotFoundError("knowledge artifact not ready")
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("status") != "COMPLETE" or manifest.get("schema_version") != 1:
        raise ValueError("knowledge manifest is not COMPLETE")
    # TEMP-EXPERIMENT: 正式实验前删除或移出主实现；现有中断续跑保留（development/release-cleanup.txt）。
    if manifest.get("implementation_hash") != implementation_hash():
        from env.runtime_compat import compatible_knowledge

        if not compatible_knowledge(
            manifest.get("implementation_hash"), implementation_hash()
        ):
            raise ValueError("knowledge implementation differs from frozen index")
    RetrievalConfig.model_validate(manifest["retrieval_config"])
    actual = digest(manifest)
    if (root / "READY").read_text().strip() != actual or (
        expected_manifest_hash and actual != expected_manifest_hash
    ):
        raise ValueError("knowledge manifest hash mismatch")
    files = manifest["files"]
    required = {
        "objects.json",
        "relations.json",
        "observable_mapping.json",
        "observable_mapping.yaml",
        "lexical.json",
        "embeddings.npy",
    }
    if (
        not required <= set(files)
        or not any(p.startswith("models/encoder/") for p in files)
        or not any(p.startswith("models/reranker/") for p in files)
    ):
        raise ValueError("knowledge artifact missing index or pinned models")
    if json.loads((root / "checksums.json").read_text()) != files:
        raise ValueError("knowledge checksums manifest mismatch")
    actual_files = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
    if actual_files != set(files) | {"manifest.json", "checksums.json", "READY"}:
        raise ValueError("unexpected or missing knowledge file")
    for name, checksum in files.items():
        target = root / name
        if (
            target.is_symlink()
            or root not in target.resolve().parents
            or file_hash(target) != checksum
        ):
            raise ValueError("knowledge file integrity mismatch")
    objects = json.loads((root / "objects.json").read_text())
    levels = set(normalize_OBJECT_TYPES.values()) | {"sub_technique", "platform"}
    object_map = {obj["attack_id"]: obj for obj in objects}
    if len(object_map) != len(objects) or len(objects) != manifest["object_count"]:
        raise ValueError("knowledge object count/identity mismatch")
    if any(o["object_type"] not in levels for o in objects):
        raise ValueError("forbidden knowledge object")
    relations = json.loads((root / "relations.json").read_text())
    if len(relations) != manifest["relation_count"] or any(
        r["relation"] not in normalize_RELATION_TYPES
        or r["source"] not in object_map
        or r["target"] not in object_map
        for r in relations
    ):
        raise ValueError("invalid normalized relationship")
    mapping = json.loads((root / "observable_mapping.json").read_text())
    if (
        file_hash(root / "observable_mapping.yaml")
        != manifest["observable_mapping_hash"]
        or yaml.safe_load((root / "observable_mapping.yaml").read_text()) != mapping
    ):
        raise ValueError("observable mapping source differs from manifest")
    validate_mapping(mapping, object_map)
    lexical = json.loads((root / "lexical.json").read_text())
    if lexical != build_lexical(objects):
        raise ValueError("lexical index differs from normalized objects")
    import numpy as np

    vectors = np.load(root / "embeddings.npy", allow_pickle=False, mmap_mode="r")
    if (
        list(vectors.shape) != manifest["embedding_shape"]
        or vectors.shape[0] != len(objects)
        or not np.isfinite(vectors).all()
    ):
        raise ValueError("invalid embedding shape or values")
    return manifest


# 提供只读、限量且可追溯的冻结 ATT&CK 知识查询工具。


# ── 运行时知识访问 ──
# 校验冻结知识产物并提供查询与关联浏览。
class FrozenAttackKnowledgeService:
    def __init__(self, artifact_dir, expected_manifest_hash=None):
        self.root = Path(artifact_dir).resolve()
        self.manifest = verify_artifact(self.root, expected_manifest_hash)
        self.manifest_hash = digest(self.manifest)
        self.config = self.manifest["retrieval_config"]
        self.objects = json.loads((self.root / "objects.json").read_text())
        self.by_id = {o["attack_id"]: i for i, o in enumerate(self.objects)}
        self.relations = json.loads((self.root / "relations.json").read_text())
        self.lexical = json.loads((self.root / "lexical.json").read_text())
        self.mapping = json.loads((self.root / "observable_mapping.json").read_text())
        self._neural = None

    # 按需加载已验证的本地神经检索后端。
    @property
    def neural(self):
        if self._neural is None:
            self._neural = LocalNeuralRetriever(self.root)
        return self._neural

    def _card(self, index, query_hash, call_id, path, matched):
        obj = self.objects[index]
        limit = self.config["max_description_chars"]
        return {
            "knowledge_id": "KN-"
            + digest([self.manifest_hash, obj["attack_id"], query_hash])[7:31],
            "attack_id": obj["attack_id"],
            "object_type": obj["object_type"],
            "name": obj["name"],
            "description": obj["description"][:limit],
            "parent_id": obj["parent_id"],
            "tactics": obj["tactics"],
            "platforms": obj["platforms"],
            "data_components": obj["data_components"],
            "matched_fields": sorted(matched),
            "retrieval_path": path,
            "source_object_ids": obj["source_object_ids"],
            "knowledge_version": self.manifest["knowledge_version"],
            "source_refs": obj["source_refs"],
            "produced_by_call_id": call_id,
            "query_hash": query_hash,
            "limitations": [
                "generic knowledge; not evidence for this run",
                "observable mapping is project-authored, not an ATT&CK finding",
            ]
            + (
                ["description truncated; refer to pinned source object"]
                if len(obj["description"]) > limit
                else []
            ),
        }

    # 按结果上限与游标生成知识分页。
    def _page(self, indices, args, query_hash, limit):
        offset = 0
        if args.get("cursor"):
            try:
                cursor = json.loads(base64.urlsafe_b64decode(args["cursor"]).decode())
                if (
                    cursor["query"] != query_hash
                    or cursor["manifest"] != self.manifest_hash
                ):
                    raise ValueError("cursor resource/query mismatch")
                offset = cursor["offset"]
                if type(offset) is not int or offset < 0 or offset >= len(indices):
                    raise ValueError("invalid cursor offset")
            except (KeyError, TypeError, ValueError, UnicodeError) as exc:
                raise PublicValidationError("invalid knowledge cursor") from exc
        selected = indices[offset : offset + limit]
        truncated = offset + limit < len(indices)
        cursor = None
        if truncated:
            cursor = base64.urlsafe_b64encode(
                canonical(
                    {
                        "query": query_hash,
                        "manifest": self.manifest_hash,
                        "offset": offset + limit,
                    }
                ).encode()
            ).decode()
        return selected, {"cursor": cursor, "truncated": truncated}

    # 查询允许公开的知识对象关联。
    def _relations(self, ids, kinds):
        return [
            r
            for r in self.relations
            if r["relation"] in kinds and (r["source"] in ids or r["target"] in ids)
        ]

    # 分派知识工具请求并返回受限查询结果。
    def execute(self, tool_name, arguments, call_id):
        args = dict(arguments)
        query_hash = digest(
            {
                "tool": tool_name,
                "arguments": {k: v for k, v in args.items() if k != "cursor"},
                "manifest": self.manifest_hash,
            }
        )
        matched, related = set(), []
        # 根据工具名称执行知识搜索、对象读取或关系扩展。
        if tool_name == "search_attack_knowledge":
            if not args.get("evidence_refs") and not args.get("knowledge_gap_id"):
                raise PublicValidationError(
                    "knowledge search requires observed evidence or a knowledge gap"
                )
            query = args.get("query", "").strip()
            if not query:
                raise PublicValidationError("knowledge search query cannot be empty")
            limit = args.get("top_k", self.config["top_k"])
            if type(limit) is not int or not 1 <= limit <= self.config["max_top_k"]:
                raise PublicValidationError("knowledge top_k outside frozen limit")
            fields = {
                "platforms": "platforms",
                "observable_types": "observable_types",
                "tactics": "tactics",
                "object_levels": "object_type",
            }
            candidates = list(range(len(self.objects)))
            for arg, field in fields.items():
                values = args.get(arg, [])
                if not isinstance(values, list) or any(
                    not isinstance(v, str) for v in values
                ):
                    raise PublicValidationError(
                        "knowledge filter must be a string list"
                    )
                if values:
                    requested = {v.casefold() for v in values}
                    candidates = [
                        i
                        for i in candidates
                        if requested
                        & {
                            v.casefold()
                            for v in (
                                [self.objects[i][field]]
                                if field == "object_type"
                                else self.objects[i][field]
                            )
                        }
                    ]
                    matched.add(field)
            path = [
                "structured_filter",
                "attack_id_bm25",
                "embedding",
                "rerank",
                "one_hop_relations",
            ]
            if candidates:
                lexical = bm25(
                    self.lexical,
                    query,
                    candidates,
                    self.config["bm25_k1"],
                    self.config["bm25_b"],
                )
                semantic = self.neural.semantic_scores(query, candidates)
                if set(semantic) != set(candidates) or any(
                    not math.isfinite(v) for v in semantic.values()
                ):
                    raise ValueError("invalid semantic retrieval scores")
                exact = [
                    i
                    for i in candidates
                    if self.objects[i]["attack_id"].casefold() == query.casefold()
                ]
                lexical_order = sorted(
                    candidates,
                    key=lambda i: (-lexical[i], self.objects[i]["attack_id"]),
                )[: self.config["lexical_candidates"]]
                semantic_order = sorted(
                    candidates,
                    key=lambda i: (-semantic[i], self.objects[i]["attack_id"]),
                )[: self.config["semantic_candidates"]]
                fusion = dict.fromkeys(exact, 0.0)
                for ranking in (lexical_order, semantic_order):
                    for rank, i in enumerate(ranking):
                        fusion[i] = fusion.get(i, 0) + 1 / (60 + rank + 1)
                ranked = sorted(
                    fusion,
                    key=lambda i: (
                        i not in exact,
                        -fusion[i],
                        self.objects[i]["attack_id"],
                    ),
                )[: self.config["rerank_candidates"]]
                scores = self.neural.rerank(
                    query, [object_text(self.objects[i]) for i in ranked]
                )
                if len(scores) != len(ranked) or any(
                    not math.isfinite(s) for s in scores
                ):
                    raise ValueError("invalid knowledge reranker output")
                score_map = dict(zip(ranked, scores))
                ranked.sort(
                    key=lambda i: (
                        i not in exact,
                        -score_map[i],
                        self.objects[i]["attack_id"],
                    )
                )
                matched.add("attack_id" if exact else "description")
            else:
                ranked = []
            selected, page = self._page(ranked, args, query_hash, limit)
            related = self._relations(
                {self.objects[i]["attack_id"] for i in selected},
                normalize_RELATION_TYPES,
            )
        elif tool_name in {"get_attack_object", "expand_attack_relations"}:
            oid = args.get("attack_id")
            if oid not in self.by_id:
                raise PublicValidationError(
                    "ATT&CK ID absent from allowed frozen corpus"
                )
            matched = {"attack_id"}
            if tool_name == "get_attack_object":
                selected, page = [self.by_id[oid]], {"cursor": None, "truncated": False}
                path = ["attack_id"]
            else:
                if args.get("depth", 1) != 1:
                    raise PublicValidationError("knowledge expansion is one hop")
                kinds = set(args.get("relation_types") or normalize_RELATION_TYPES)
                if not kinds <= normalize_RELATION_TYPES:
                    raise PublicValidationError("unsupported knowledge relation")
                limit = args.get("limit", self.config["max_relation_limit"])
                if (
                    type(limit) is not int
                    or not 1 <= limit <= self.config["max_relation_limit"]
                ):
                    raise PublicValidationError(
                        "knowledge relation limit outside frozen manifest"
                    )
                related = self._relations({oid}, kinds)
                ids = sorted(
                    {
                        r["target"] if r["source"] == oid else r["source"]
                        for r in related
                    }
                )
                selected, page = self._page(
                    [self.by_id[x] for x in ids], args, query_hash, limit
                )
                returned = {self.objects[i]["attack_id"] for i in selected}
                related = [
                    r
                    for r in related
                    if (r["target"] if r["source"] == oid else r["source"]) in returned
                ]
                path = ["attack_id", "one_hop_relations"]
        else:
            raise ValueError("unknown knowledge tool")
        relation_cap = self.config["max_relation_limit"]
        return {
            "knowledge_cards": [
                self._card(i, query_hash, call_id, path, matched) for i in selected
            ],
            "page": page,
            "artifact_refs": [self.manifest_hash],
            "relations": related[:relation_cap],
            "relations_truncated": len(related) > relation_cap,
        }
