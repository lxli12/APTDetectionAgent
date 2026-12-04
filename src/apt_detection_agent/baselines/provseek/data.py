"""管理 ProvSeek 已发布事件查询与作者 CTI 向量，不读取测试标签。

查询与稀有事件过滤依据 Mukherjee、Kantarcioglu 的 provseek-anonymous-DDDD。
"""

import json
import os
from pathlib import Path
import sqlite3
import tempfile
import urllib.request
import zipfile

import numpy as np

from apt_detection_agent.baselines.provseek.model import event_rows, score_rows, vectorize
from apt_detection_agent.utils.configuration import agent_defaults
from apt_detection_agent.utils.storage import atomic_json


class EvidenceStore:
    """只存入已发布事件，按作者查询候选计算 AE 分数并复用已有结果。"""

    def __init__(self, path, model, checkpoint, threshold, device, options):
        """建立本次运行的查询库，绑定冻结 AE 和方法过滤参数。"""
        self.model, self.checkpoint, self.threshold = model, checkpoint, threshold
        self.device, self.options = device, options
        self.db = sqlite3.connect(path)
        self.db.executescript("""
        CREATE TABLE events(edge_id TEXT PRIMARY KEY,event_ns INTEGER,source_id TEXT,source_type TEXT,source_label TEXT,
            event_type TEXT,dest_id TEXT,dest_type TEXT,dest_label TEXT,dup_count INTEGER,src_outdeg INTEGER,dst_indeg INTEGER,ae_score REAL);
        CREATE INDEX events_source ON events(source_id);
        CREATE INDEX events_dest ON events(dest_id);
        """)

    def publish(self, edges, nodes):
        """一次聚合当前窗口计数，AE 仍只处理随后实际查到的稀有候选。"""
        rows = event_rows(edges, nodes)
        self.db.executemany("INSERT INTO events VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)", [
            (row["edge_id"], row["event_ns"], row["source_id"], row["source_type"], row["source_label"], row["event_type"],
             row["dest_id"], row["dest_type"], row["dest_label"], row["dup_count"], row["src_outdeg"], row["dst_indeg"], None)
            for row in rows
        ])
        self.db.commit()

    def lookup(self, artifact_type, artifact_label, after, current_start=None):
        """按类型与属性查事件，并保留作者查询内低频桶、同关系去重及 AE 过滤。"""
        label = artifact_label.replace("\\", "/").rsplit("/", 1)[-1] if artifact_type != "ip" else artifact_label
        params = [artifact_type, "%" + label.lower() + "%"]
        where = "dest_type=? AND lower(dest_label) LIKE ?"
        if artifact_type == "file":
            where += " AND dest_label <> '/proc' AND dest_label NOT LIKE '/proc/%'"
        if current_start is not None:
            where += " AND event_ns>=?"
            params.append(current_start)
        common = f"""WITH candidates AS (SELECT * FROM events WHERE {where}),
        rarity AS (SELECT dup_count FROM candidates ORDER BY dup_count LIMIT 1 OFFSET
            (SELECT MAX(0,CAST(COUNT(*) * ? AS INTEGER)-1) FROM candidates)),
        grouped AS (SELECT *,ROW_NUMBER() OVER(PARTITION BY source_id,source_type,dest_id,dest_type,event_type ORDER BY edge_id) AS duplicate_rank
            FROM candidates WHERE dup_count <= (SELECT dup_count FROM rarity)) """
        arguments = (*params, self.options["rare_fraction"])
        cursor = self.db.execute(common + "SELECT * FROM grouped WHERE duplicate_rank=1 AND ae_score IS NULL AND edge_id>?", (*arguments, after))
        names = [entry[0] for entry in cursor.description]
        unscored = [dict(zip(names, row)) for row in cursor.fetchall()]
        if unscored:
            checkpoint = self.checkpoint
            matrix = vectorize(unscored, checkpoint["vocabulary"], checkpoint["db_vocabulary"], checkpoint["partition"])
            scores = score_rows(self.model, matrix, checkpoint["options"]["batch_size"], self.device)
            self.db.executemany("UPDATE events SET ae_score=? WHERE edge_id=?", [(float(score), row["edge_id"]) for row, score in zip(unscored, scores)])
            self.db.commit()
        sql = common + "SELECT edge_id,event_ns,source_id,source_type,source_label,event_type,dest_id,dest_type,dest_label,dup_count,ae_score FROM grouped WHERE duplicate_rank=1 AND ae_score>? AND edge_id>? ORDER BY edge_id LIMIT ?"
        return self._page(sql, (*arguments, self.threshold, after, self.options["query_page_size"] + 1))

    def related(self, node_id, after):
        """返回已发布范围内与指定 UUID 相关的真实事件，不再套 AE 过滤。"""
        return self._page(
            "SELECT * FROM events WHERE (source_id=? OR dest_id=?) AND edge_id>? ORDER BY edge_id LIMIT ?",
            (node_id, node_id, after, self.options["query_page_size"] + 1),
        )

    def event(self, edge_id):
        """按原始边引用定位已发布事件。"""
        return self._page("SELECT * FROM events WHERE edge_id=?", (edge_id,))

    def evidence_edges(self, edge_ids):
        """一次读取最终报告引用的原始事件，直接映射为项目评价所需证据字段。"""
        rows = self.db.execute(
            "SELECT edge_id,source_id,dest_id,event_ns,event_type FROM events WHERE edge_id IN (SELECT value FROM json_each(?))",
            (json.dumps(edge_ids),),
        )
        return {edge_id: {"edge_id": edge_id, "src_uuid": src, "dst_uuid": dst, "event_ns": ns, "relation": relation}
                for edge_id, src, dst, ns, relation in rows}

    def close(self):
        """关闭本次运行的事件查询库。"""
        self.db.close()

    def _page(self, sql, params):
        """一次批量查询并返回明确续页位置，不静默截断查询。"""
        cursor = self.db.execute(sql, params)
        names = [entry[0] for entry in cursor.description]
        rows = [dict(zip(names, row)) for row in cursor.fetchall()]
        size = self.options["query_page_size"]
        return {"events": rows[:size], "next_after": rows[size - 1]["edge_id"] if len(rows) > size else None}


def import_cti(archive, destination):
    """一次导入作者 Chroma 内现有文本和 FLOAT32 向量，不携带原始标签 CSV。"""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle, tempfile.TemporaryDirectory() as temporary:
        source = next(name for name in bundle.namelist() if name.endswith("chroma_db/chroma.sqlite3"))
        database = Path(temporary) / "chroma.sqlite3"
        database.write_bytes(bundle.read(source))
        with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as db:
            rows = db.execute("""SELECT q.vector,d.string_value,s.string_value FROM embeddings e
                JOIN embeddings_queue q ON q.id=e.embedding_id
                JOIN embedding_metadata d ON d.id=e.id AND d.key='chroma:document'
                JOIN embedding_metadata s ON s.id=e.id AND s.key='source' ORDER BY e.id""").fetchall()
    np.save(destination / "vectors.npy", np.stack([np.frombuffer(vector, dtype=np.float32) for vector, _, _ in rows]))
    atomic_json(destination / "documents.json", [{"text": text, "source": Path(source).name} for _, text, source in rows])


class CTIRetriever:
    """对作者 ada-002 向量做精确平方 L2 检索，保留 Chroma 默认距离语义。"""

    def __init__(self, directory, options):
        """仅在 allowed 模式装载情报，不读取任何节点真值清单。"""
        self.options = options
        self.vectors = np.load(Path(directory) / "vectors.npy")
        self.documents = json.loads((Path(directory) / "documents.json").read_text())

    def search(self, query):
        """使用作者嵌入模型编码问题并返回相同向量空间内的近邻文本。"""
        request = urllib.request.Request(
            self.options["embedding_base_url"].rstrip("/") + "/embeddings",
            data=json.dumps({"model": self.options["embedding_model"], "input": query}).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ[self.options["api_key_env"]]},
        )
        with urllib.request.urlopen(request, timeout=agent_defaults()["api"]["request_timeout_seconds"]) as response:
            body = json.load(response)
        vector = np.asarray(body["data"][0]["embedding"], dtype=np.float32)
        indices = np.argsort(((self.vectors - vector) ** 2).sum(axis=1), kind="stable")[:self.options["top_k"]]
        return {"documents": [self.documents[index] for index in indices], "embedding_usage": body.get("usage", {})}
