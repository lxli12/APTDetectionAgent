"""OCR-APT 官方检索、IOC 过滤与报告生成流程。

源自 CoDS-GCS/OCR-APT d927daf（Apache-2.0）；只替换服务配置和图查询存储。
"""

import ast
from copy import deepcopy
import json
from pathlib import Path
import re
import sqlite3
import time

import pandas as pd
from llama_index.core import Document, VectorStoreIndex
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.vector_stores import MetadataFilters, MetadataFilter
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding

from baseline.services import api_key
from apt_detection_agent.utils.storage import atomic_json

All_Prompts = {
    p.stem: p.read_text() for p in (Path(__file__).parent / "prompts").glob("*.txt")
}
SIM_TOP_K = 1


class Investigator:
    def __init__(self, config, seed, store, anomalies, output):
        self.config = config
        self.store = store
        self.anomalies = set(anomalies)
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.TOKEN_LIMIT = config["memory_token_limit"]
        self.MAX_IOC_CONTEXT_ATTEMPT = config["max_ioc_context_attempts"]
        llm = config["llm"]
        embedding = config["embedding"]
        self.llm = OpenAI(
            model=llm["model"],
            api_base=llm["base_url"],
            api_key=api_key(llm),
            temperature=llm["temperature"],
            timeout=llm["timeout"],
            additional_kwargs={"seed": seed},
        )
        self.embed_model = OpenAIEmbedding(
            model=embedding["model"],
            api_base=embedding["base_url"],
            api_key=api_key(embedding),
        )
        self.splitter = SentenceSplitter(
            chunk_size=config["chunk_size"], paragraph_separator="\n"
        )
        self.calls = 0
        self.calls_dir = self.output / "calls" / str(time.time_ns())
        self.calls_dir.mkdir(parents=True)

    def prompt_chat_engine(self, chat_engine, prompt):
        # 服务错误必须抛出，不能将缺失的报告标为完成。
        self.calls += 1
        path = self.calls_dir / f"{self.calls:04d}.json"
        try:
            response = chat_engine.chat(prompt).response
        except Exception as error:
            atomic_json(
                path,
                {
                    "prompt": prompt,
                    "error_type": type(error).__name__,
                    "message": str(error),
                },
                indent=2,
            )
            raise
        atomic_json(path, {"prompt": prompt, "response": response}, indent=2)
        return response

    def index_documents(self, documents, index=None):
        nodes = self.splitter.get_nodes_from_documents(documents)
        if index is None:
            return VectorStoreIndex(nodes, embed_model=self.embed_model)
        index.insert_nodes(nodes)
        return index

    def init_chat_engine(
        self, index, instructions, memory, filter_map=None, k=SIM_TOP_K
    ):
        k = self.config["similarity_top_k"]
        print("Initialize the LLM model:", self.llm.model)
        if filter_map is not None:
            chat_engine = index.as_chat_engine(
                llm=self.llm,
                chat_mode="context",
                memory=memory,
                system_prompt=instructions,
                filters=filter_map,
                similarity_top_k=k,
            )
        else:
            chat_engine = index.as_chat_engine(
                llm=self.llm,
                chat_mode="context",
                memory=memory,
                system_prompt=instructions,
                similarity_top_k=k,
            )
        return chat_engine

    def generate_comprehensive_report(
        self,
        generated_reports_index,
        prompt=All_Prompts["standard_summarize_comp_report"],
        memory=None,
        the_filter_map=None,
    ):
        respons_time = time.time()
        if memory is None:
            print("Initialze the memory")
            tmp_memory = ChatMemoryBuffer.from_defaults(token_limit=self.TOKEN_LIMIT)
            chat_engine = self.init_chat_engine(
                generated_reports_index,
                All_Prompts["instructions"],
                tmp_memory,
                filter_map=the_filter_map,
            )
            del tmp_memory
        else:
            chat_engine = self.init_chat_engine(
                generated_reports_index,
                All_Prompts["instructions"],
                memory,
                filter_map=the_filter_map,
            )
        attack_reports_names = (
            '"' + '", "'.join(list(generated_reports_index.ref_doc_info.keys())) + '"'
        )
        print("Names of provided documents are: ", attack_reports_names)
        print("Prompt:", prompt)
        comprehensive_report = self.prompt_chat_engine(chat_engine, prompt)
        print("response times is: ", time.time() - respons_time)
        return (comprehensive_report, memory, chat_engine)

    def retrieve_and_generated_comprehensive_report(
        self,
        generated_reports_index,
        split_by_APT_stages=False,
        generate_prompt=All_Prompts["summarize_comp_report_iocs"],
        retrieve_prompt=None,
        memory=None,
    ):
        respons_time = time.time()
        if memory is None:
            print("Initialze the memory")
            tmp_memory = ChatMemoryBuffer.from_defaults(token_limit=self.TOKEN_LIMIT)
            chat_engine = self.init_chat_engine(
                generated_reports_index, All_Prompts["instructions"], tmp_memory
            )
            del tmp_memory
        else:
            chat_engine = self.init_chat_engine(
                generated_reports_index, All_Prompts["instructions"], memory
            )
        attack_reports_names = (
            '"' + '", "'.join(list(generated_reports_index.ref_doc_info.keys())) + '"'
        )
        print("Names of provided documents are: ", attack_reports_names)
        if split_by_APT_stages:
            if retrieve_prompt is None:
                retrieve_prompt = All_Prompts["retrieve_ioc_multiStage_comp"]
            APT_stages = [
                "Initial Compromise",
                "Internal Reconnaissance",
                "Command and Control",
                "Privilege Escalation",
                "Lateral Movement",
                "Maintain Persistence",
                "Data Exfiltration",
                "Covering Tracks",
            ]
            ioc_lst = []
            for stage in APT_stages:
                ioc_lst.extend(
                    self.retrieve_IOC_list(
                        chat_engine,
                        retrieve_prompt.replace("{STAGE}", stage).replace(
                            "{REPORTS}", attack_reports_names
                        ),
                        filter_hallucination=False,
                    )
                )
        else:
            if retrieve_prompt is None:
                retrieve_prompt = All_Prompts["retrieve_ioc_comp"]
            ioc_lst = self.retrieve_IOC_list(
                chat_engine, retrieve_prompt, filter_hallucination=False
            )
        if ioc_lst is None or len(ioc_lst) == 0:
            return (None, None, None)
        try:
            IOC_LIST = '"' + '", "'.join(ioc_lst) + '"'
        except Exception as e:
            print(f"An error occurred: {e}")
            return (None, None, None)
        generate_prompt = generate_prompt.replace("{IOC_LIST}", IOC_LIST)
        print("Prompt: ", generate_prompt)
        comprehensive_report = self.prompt_chat_engine(chat_engine, generate_prompt)
        print("response times is: ", time.time() - respons_time)
        return (comprehensive_report, memory, chat_engine)

    def index_generated_reports(
        self, generated_reports, generated_reports_index=None, report_of_interest=None
    ):
        generated_reports_docs = []
        if report_of_interest is None:
            for report_id, report in generated_reports.items():
                generated_reports_docs.append(
                    Document(
                        text=report, doc_id=report_id, metadata={"file_name": report_id}
                    )
                )
        else:
            generated_reports_docs.append(
                Document(
                    text=generated_reports[report_of_interest],
                    doc_id=report_of_interest,
                    metadata={"file_name": report_of_interest},
                )
            )
        if generated_reports_index is None or len(generated_reports_docs) > 1:
            generated_reports_index = VectorStoreIndex.from_documents(
                generated_reports_docs, embed_model=self.embed_model
            )
        else:
            generated_reports_index.insert(generated_reports_docs[0])
        del generated_reports_docs
        return generated_reports_index

    def retrieve_and_summarize_documents(
        self,
        doc_ids,
        vector_index,
        processed_reports,
        split_by_APT_stages=False,
        summarize_prompt=All_Prompts["summarize_report"],
        retrieve_prompt=None,
        memory=None,
    ):
        generated_reports = {}
        filtered_ioc_lsts = {}
        for doc_id in doc_ids:
            respons_time = time.time()
            the_filter_map = MetadataFilters(
                filters=[MetadataFilter(key="file_name", value=doc_id, operator="==")]
            )
            if memory is None:
                print("Initialze the memory")
                tmp_memory = ChatMemoryBuffer.from_defaults(
                    token_limit=self.TOKEN_LIMIT
                )
                chat_engine = self.init_chat_engine(
                    vector_index,
                    All_Prompts["instructions"],
                    tmp_memory,
                    filter_map=the_filter_map,
                )
                del tmp_memory
            else:
                chat_engine = self.init_chat_engine(
                    vector_index,
                    All_Prompts["instructions"],
                    memory,
                    filter_map=the_filter_map,
                )
            if split_by_APT_stages:
                if retrieve_prompt is None:
                    retrieve_prompt = All_Prompts["retrieve_ioc_multiStage"]
                APT_stages = [
                    "Initial Compromise",
                    "Internal Reconnaissance",
                    "Command and Control",
                    "Privilege Escalation",
                    "Lateral Movement",
                    "Maintain Persistence",
                    "Data Exfiltration",
                    "Covering Tracks",
                ]
                filtered_ioc_lst = []
                for stage in APT_stages:
                    filtered_ioc_lst.extend(
                        self.retrieve_IOC_list(
                            chat_engine,
                            retrieve_prompt.replace("{DOC_ID}", doc_id).replace(
                                "{STAGE}", stage
                            ),
                            processed_reports[doc_id],
                        )
                    )
            else:
                if retrieve_prompt is None:
                    retrieve_prompt = All_Prompts["retrieve_ioc"]
                filtered_ioc_lst = self.retrieve_IOC_list(
                    chat_engine,
                    retrieve_prompt.replace("{DOC_ID}", doc_id),
                    processed_reports[doc_id],
                )
            print("Summarizing", doc_id)
            IOC_LIST = '"' + '", "'.join(filtered_ioc_lst) + '"'
            this_summarize_prompt = summarize_prompt.replace(
                "{DOC_ID}", doc_id
            ).replace("{IOC_LIST}", IOC_LIST)
            print("Prompt: ", this_summarize_prompt)
            generated_reports[doc_id] = self.prompt_chat_engine(
                chat_engine, this_summarize_prompt
            )
            if generated_reports[doc_id] is None:
                del generated_reports[doc_id]
            else:
                (self.output / (doc_id + ".md")).write_text(generated_reports[doc_id])
            filtered_ioc_lsts[doc_id] = filtered_ioc_lst
            print("response times is: ", time.time() - respons_time)
        del filtered_ioc_lsts
        return (generated_reports, memory)

    def retrieve_IOC_list(
        self,
        chat_engine,
        retrieve_prompt,
        processed_report=None,
        filter_hallucination=True,
    ):
        print("Prompt: ", retrieve_prompt)
        iocs_str = self.prompt_chat_engine(chat_engine, retrieve_prompt)
        if iocs_str is None:
            return []
        iocs_str = iocs_str.strip("```python\n").strip("```")
        iocs_list = self.extract_IOC_list(iocs_str)
        if filter_hallucination == False:
            ioc_lst = deepcopy(iocs_list)
        else:
            ioc_lst = self.detect_and_filter_hallucination(iocs_list, processed_report)
        return ioc_lst

    def detect_and_filter_hallucination(self, iocs_list, processed_report):
        print("Filter hallucination from IOCs list")
        n_hallucination = 0
        filtered_ioc_lst = deepcopy(iocs_list)
        for ioc in iocs_list:
            matched_ioc = processed_report[
                processed_report["description"].str.contains(
                    ioc, case=False, regex=False
                )
            ]
            if len(matched_ioc) == 0:
                print("***** Model Hallucination ********")
                print(
                    ioc,
                    "doesn't exist in the document.\n It will be dropped from the list",
                )
                n_hallucination += 1
                filtered_ioc_lst.remove(ioc)
        print("Number of detected hallucinations is: ", n_hallucination)
        return filtered_ioc_lst

    def extract_IOC_list(self, iocs_str):
        pattern = "\\[.*\\]"
        match = re.search(pattern, iocs_str, re.DOTALL)
        if match:
            list_str = match.group(0)
            try:
                iocs_list = ast.literal_eval(list_str)
            except (SyntaxError, ValueError) as e:
                print(f"Error converting output to list: {e}")
                return []
        else:
            print("No list found in the text.")
            return []
        return iocs_list

    def select_key_ioc(
        self, generated_reports, ioc_type="IP", report_of_interest=None, visited_iocs=[]
    ):
        comprehensive_reports_index = self.index_generated_reports(
            generated_reports, report_of_interest=report_of_interest
        )
        memory = ChatMemoryBuffer.from_defaults(token_limit=self.TOKEN_LIMIT)
        llm_judge = self.init_chat_engine(
            comprehensive_reports_index, All_Prompts["judge_instructions"], memory
        )
        ioc = self.prompt_chat_engine(
            llm_judge, All_Prompts["key_ioc"].replace("{IOC_TYPE}", ioc_type)
        )
        iocs_list = self.extract_IOC_list(ioc)
        if len(iocs_list) == 0:
            print("No IOC selected from the document")
            return None
        ioc = (
            iocs_list[0]
            .replace("`", "")
            .split("\\")[-1]
            .split("/")[-1]
            .split(" ")[-1]
            .lower()
        )
        attempt = 1
        while ioc in visited_iocs:
            if attempt > self.MAX_IOC_CONTEXT_ATTEMPT:
                return None
            visited_iocs_str = '"' + '", "'.join(visited_iocs) + '"'
            ioc = self.prompt_chat_engine(
                llm_judge,
                All_Prompts["following_key_ioc"]
                .replace("{IOC_TYPE}", ioc_type)
                .replace("{VISITED_IOC}", visited_iocs_str),
            )
            iocs_list = self.extract_IOC_list(ioc)
            if len(iocs_list) == 0:
                print("No IOC selected from the document")
                return None
            ioc = (
                iocs_list[0]
                .replace("`", "")
                .split("\\")[-1]
                .split("/")[-1]
                .split(" ")[-1]
                .lower()
            )
            attempt += 1
        return ioc

    @staticmethod
    def node_attribute(kind, attrs):
        """项目图字段映射为作者 node-attribute；不使用评价标签。"""
        attrs = json.loads(attrs) if isinstance(attrs, str) else attrs
        if kind == "NetFlowObject":
            return f"{attrs.get('src_addr','')}:{attrs.get('src_port','')}->{attrs.get('dst_addr','')}:{attrs.get('dst_port','')}"
        return str(attrs.get("cmd") or attrs.get("path") or "")

    def descriptions(self, edges):
        rows = []
        with sqlite3.connect(self.store) as db:
            identifiers = {u for a, b, _, _ in edges for u in (a, b)}
            info = {}
            for u in identifiers:
                row = db.execute(
                    "SELECT type,attrs FROM nodes WHERE uuid=?", (u,)
                ).fetchone()
                info[u] = (row[0], self.node_attribute(*row))
        for a, b, action, ns in edges:
            st, sa = info[a]
            ot, oa = info[b]
            if not sa or not oa:
                continue

            # 作者保留路径 basename，并删除端口后生成事件描述。
            def name(value, kind):
                if kind == "NetFlowObject":
                    if "->" in value:
                        value = (
                            value.split("->")[0].split(":")[0]
                            + "->"
                            + value.split("->")[-1].split(":")[0]
                        )
                    if ":" in value:
                        value = value.split(":")[0]
                    if "," in value:
                        value = value.split(",")[1]
                    if " " in value:
                        value = value.split(" ")[0]
                else:
                    value = value.split("/")[-1].split("\\")[-1]
                return value

            kind = {
                "NetFlowObject": "flow",
                "SUBJECT_PROCESS": "process",
                "FILE_OBJECT_FILE": "file",
            }.get(ot, ot)
            description = f"{name(sa,st)} {action.replace('EVENT_','').upper()} the {kind} : {name(oa,ot)}"
            stamp = (
                pd.Timestamp(ns, unit="ns", tz="UTC")
                .tz_convert("America/Nipigon")
                .floor("s")
            )
            rows.append({"description": description, "timestamp": stamp})
        return pd.DataFrame(
            rows, columns=["description", "timestamp"]
        ).drop_duplicates()

    def document(self, identifier, frame):
        frame = frame.copy()
        frame["description"] = frame.description.str.replace(
            "with attribute", "", regex=False
        ).str.replace(r"\s{2,}", " ", regex=True)
        grouped = (
            frame.groupby(frame.timestamp.dt.floor("min"))
            .description.value_counts()
            .reset_index(name="count")
        )
        grouped["description"] = grouped.apply(
            lambda r: r.description
            + (f" ({r['count']} times)" if r["count"] > 1 else ""),
            axis=1,
        )
        text = "".join(
            f"{r.description} on {r.timestamp.strftime('%Y-%m-%d %H:%M')}. \n"
            for r in grouped.itertuples()
        )
        return (
            Document(text=text, doc_id=identifier, metadata={"file_name": identifier}),
            grouped,
        )

    def context(self, ioc, kind):
        # 对应作者 anomalous=sub 的三条 SPARQL 查询，改为同一公开图的 SQLite 查询。
        rows = []
        with sqlite3.connect(self.store) as db:
            db.execute("CREATE TEMP TABLE anomalies(uuid TEXT PRIMARY KEY)")
            db.executemany(
                "INSERT INTO anomalies VALUES(?)",
                [(u,) for u in sorted(self.anomalies)],
            )
            query = """SELECT e.src,e.dst,e.relation,e.ns,s.type,s.attrs,d.type,d.attrs
                FROM edges e JOIN nodes s ON s.uuid=e.src JOIN nodes d ON d.uuid=e.dst
                WHERE (s.roles & 4)!=0 AND (d.roles & 4)!=0 AND e.src IN (SELECT uuid FROM anomalies)"""
            for a, b, r, t, st, sa, ot, oa in db.execute(query):
                if kind == "process":
                    match = (
                        st == "SUBJECT_PROCESS"
                        and ot in ("NetFlowObject", "FILE_OBJECT_FILE")
                        and ioc.lower() in self.node_attribute(st, sa).lower()
                    )
                else:
                    wanted = {"flow": "NetFlowObject", "file": "FILE_OBJECT_FILE"}[kind]
                    match = (
                        ot == wanted
                        and ioc.lower() in self.node_attribute(ot, oa).lower()
                    )
                if match:
                    rows.append((a, b, r, t))
        return self.descriptions(rows)

    def run(self, graphs):
        processed = {}
        documents = []
        for identifier, graph in graphs.items():
            frame = self.descriptions(
                [
                    (a, b, d["action"], d["timestamp"])
                    for a, b, d in graph.edges(data=True)
                ]
            )
            if frame.empty:
                continue
            doc, frame = self.document(identifier, frame)
            documents.append(doc)
            processed[identifier] = frame
        if not documents:
            atomic_json(
                self.output / "status.json",
                {"status": "no_investigable_subgraphs"},
                indent=2,
            )
            return
        index = self.index_documents(documents)
        reports, _ = self.retrieve_and_summarize_documents(
            list(processed), index, processed
        )
        report_index = self.index_generated_reports(reports)
        comprehensive, _, _ = self.retrieve_and_generated_comprehensive_report(
            report_index, split_by_APT_stages=True
        )
        if comprehensive is None:
            raise RuntimeError(
                "No comprehensive report returned by official IOC workflow"
            )
        visited = []
        number = 0
        for kind in ("IP", "process", "file"):
            current = f"comprehensive_report_{number}"
            reports[current] = comprehensive
            report_index = self.index_generated_reports(reports, report_index, current)
            for _ in range(self.MAX_IOC_CONTEXT_ATTEMPT):
                ioc = self.select_key_ioc(
                    reports,
                    ioc_type=kind,
                    report_of_interest=current,
                    visited_iocs=visited,
                )
                if ioc is None:
                    break
                visited.append(ioc)
                enriched = False
                for query_kind in (("flow",) if kind == "IP" else ("process", "file")):
                    frame = self.context(ioc, query_kind)
                    if frame.empty:
                        continue
                    context_id = f"context_{number}_{query_kind}"
                    doc, frame = self.document(context_id, frame)
                    processed[context_id] = frame
                    index = self.index_documents([doc], index)
                    additions, _ = self.retrieve_and_summarize_documents(
                        [context_id], index, processed, split_by_APT_stages=True
                    )
                    reports.update(additions)
                    report_index = self.index_generated_reports(
                        reports, report_index, context_id
                    )
                    filters = MetadataFilters(
                        filters=[
                            MetadataFilter(
                                key="file_name", value=current, operator="=="
                            ),
                            MetadataFilter(
                                key="file_name", value=context_id, operator="=="
                            ),
                        ],
                        condition="or",
                    )
                    comprehensive, _, _ = self.generate_comprehensive_report(
                        report_index,
                        prompt=All_Prompts["augment_comp_report"]
                        .replace("{COMP}", current)
                        .replace("{REPORT}", context_id),
                        the_filter_map=filters,
                    )
                    number += 1
                    current = f"comprehensive_report_{number}"
                    reports[current] = comprehensive
                    report_index = self.index_generated_reports(
                        reports, report_index, current
                    )
                    enriched = True
                if enriched:
                    break
            number += 1
        reports["final_comprehensive_report"] = comprehensive
        for name, text in reports.items():
            (self.output / (name + ".md")).write_text(text)
        index.storage_context.persist(persist_dir=str(self.output / "retrieval_index"))
        atomic_json(
            self.output / "status.json",
            {
                "status": "complete",
                "chat_calls": self.calls,
                "reports": len(reports),
                "llm_model": self.config["llm"]["model"],
                "embedding_model": self.config["embedding"]["model"],
            },
            indent=2,
        )
