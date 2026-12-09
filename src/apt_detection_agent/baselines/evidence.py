"""批量保存 baseline 已发布原始事件和实体索引，复用 UUID 证据查询。"""

import json
import sqlite3


class Evidence:
    """保存原始身份和事件，按作者标签查询上下文，不新增 UUID 歧义校验。"""

    def __init__(self, path):
        """建立本次运行的证据和实体属性索引。"""
        self.db = sqlite3.connect(path)
        self.db.executescript("""
        CREATE TABLE nodes(uuid TEXT PRIMARY KEY,kind TEXT,label TEXT,attrs TEXT);
        CREATE TABLE aliases(alias TEXT,uuid TEXT);
        CREATE INDEX aliases_label ON aliases(alias);
        CREATE TABLE events(edge_id TEXT PRIMARY KEY,src TEXT,dst TEXT,ns INTEGER,relation TEXT);
        CREATE INDEX events_src ON events(src);
        CREATE INDEX events_dst ON events(dst);
        """)

    def publish(self, edges, new_nodes):
        """新增实体只索引一次，事件按原始引用批量追加。"""
        records, aliases = [], []
        for uuid, node in new_nodes.items():
            attrs, kind = node["attributes"], node["node_type"]
            label = attrs.get("cmd") or attrs.get("path") or attrs.get("dst_addr") or uuid
            records.append((uuid, kind, label, json.dumps(attrs)))
            labels = {label.lower(), label.replace("\\", "/").rsplit("/", 1)[-1].lower()}
            for field in ("path", "src_addr", "dst_addr"):
                if attrs.get(field):
                    value = str(attrs[field]).lower()
                    labels.update((value, value.replace("\\", "/").rsplit("/", 1)[-1]))
            aliases.extend((value, uuid) for value in labels)
        self.db.executemany("INSERT INTO nodes VALUES(?,?,?,?)", records)
        self.db.executemany("INSERT INTO aliases VALUES(?,?)", aliases)
        self.db.executemany("INSERT INTO events VALUES(?,?,?,?,?)", [(e.edge_id, e.src_uuid, e.dst_uuid, e.event_ns, e.relation) for e in edges])
        self.db.commit()

    def context(self, label, kind):
        """按作者标签选择指定类型实体的一跳已发布事件。"""
        label = label.replace("`", "").replace("\\", "/").rsplit("/", 1)[-1].split(" ")[-1].lower()
        nodes = self.db.execute("SELECT DISTINCT n.uuid FROM aliases a JOIN nodes n ON n.uuid=a.uuid WHERE a.alias=? AND n.kind=?", (label, kind)).fetchall()
        uuids = json.dumps([row[0] for row in nodes])
        return [row[0] for row in self.db.execute("SELECT edge_id FROM events WHERE src IN (SELECT value FROM json_each(?)) OR dst IN (SELECT value FROM json_each(?)) ORDER BY ns,edge_id", (uuids, uuids))]

    def evidence_edges(self, edge_ids):
        """一次批量映射最终报告引用的真实事件。"""
        rows = self.db.execute("SELECT edge_id,src,dst,ns,relation FROM events WHERE edge_id IN (SELECT value FROM json_each(?))", (json.dumps(edge_ids),))
        return {edge_id: {"edge_id": edge_id, "src_uuid": src, "dst_uuid": dst, "event_ns": ns, "relation": relation} for edge_id, src, dst, ns, relation in rows}

    def context_uuid(self, uuid, start=None, end=None, limit=None):
        """查询已发布实体的一跳事件；limit 只保留最近若干条并按时间正序返回。"""
        bounds = " AND e.ns>=? AND e.ns<?" if start is not None else ""
        parameters = [uuid, uuid, *((start, end) if start is not None else ())]
        if limit is not None:
            parameters.append(limit)
        rows = self.db.execute(
            """SELECT e.edge_id,e.src,e.dst,e.ns,e.relation,s.label,d.label
            FROM events e JOIN nodes s ON s.uuid=e.src JOIN nodes d ON d.uuid=e.dst
            WHERE (e.src=? OR e.dst=?)"""
            + bounds
            + (" ORDER BY e.ns DESC,e.edge_id DESC LIMIT ?" if limit is not None else " ORDER BY e.ns,e.edge_id"),
            parameters,
        ).fetchall()
        if limit is not None:
            rows.reverse()
        return [{"edge_id": edge, "src_uuid": src, "dst_uuid": dst, "event_ns": ns, "relation": relation,
                 "source_label": source, "dest_label": target} for edge, src, dst, ns, relation, source, target in rows]

    def catalog(self, labels):
        """按原生标签别名批量映射候选 UUID，不加入额外身份歧义检查。"""
        labels = list(dict.fromkeys(str(label).replace("`", "").replace("\\", "/").rsplit("/", 1)[-1].lower() for label in labels))
        rows = self.db.execute("SELECT DISTINCT n.uuid,n.kind,n.label FROM nodes n JOIN aliases a ON a.uuid=n.uuid WHERE a.alias IN (SELECT value FROM json_each(?))", (json.dumps(labels),))
        return [{"uuid": uuid, "type": kind, "label": label} for uuid, kind, label in rows]

    def close(self):
        """释放本次运行的证据索引。"""
        self.db.close()
