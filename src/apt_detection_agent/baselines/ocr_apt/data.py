"""把 OCR-APT 已发布子图转换为作者按分钟聚合的取证文档。"""

from collections import defaultdict
from datetime import datetime, timezone
import json

from apt_detection_agent.baselines.evidence import Evidence as EventEvidence


class Evidence(EventEvidence):
    """在共享事件索引之上组织 OCR-APT 原生文档，不改变原始事件。"""

    def document(self, edge_ids):
        """去除同秒重复动作并按分钟计数，保留原始 UUID 目录供最终预测投影。"""
        rows = self.db.execute("""SELECT e.edge_id,e.src,e.dst,e.ns,e.relation,s.label,s.kind,d.label,d.kind
            FROM events e JOIN nodes s ON s.uuid=e.src JOIN nodes d ON d.uuid=e.dst
            WHERE e.edge_id IN (SELECT value FROM json_each(?)) ORDER BY e.ns,e.edge_id""", (json.dumps(edge_ids),)).fetchall()
        unique, groups, catalog = set(), defaultdict(int), {}
        for edge_id, src, dst, ns, relation, source_label, source_kind, dest_label, dest_kind in rows:
            description = " ".join(f"{source_label} {relation.replace('EVENT_', '').upper()} the {dest_kind}: {dest_label}".split())
            key = (description, ns // 1_000_000_000)
            if key not in unique:
                groups[(ns // 60_000_000_000, description)] += 1
                unique.add(key)
            catalog[src] = {"uuid": src, "type": source_kind, "label": source_label}
            catalog[dst] = {"uuid": dst, "type": dest_kind, "label": dest_label}
        lines = []
        for (minute, description), count in sorted(groups.items()):
            stamp = datetime.fromtimestamp(minute * 60, timezone.utc).strftime("%Y-%m-%d %H:%M")
            lines.append(description + (f" ({count} times)" if count > 1 else "") + f" on {stamp}.")
        return {"text": "\n".join(lines), "nodes": list(catalog.values()), "edge_ids": edge_ids}

