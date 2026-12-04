"""为固定报告流程提供全文或精确向量检索，不增加 Agent 调查循环。"""

import json
from importlib import import_module

import numpy as np
from nltk.tokenize import PunktSentenceTokenizer

from apt_detection_agent.agent.model_adapter import baseline_embeddings
from apt_detection_agent.utils.configuration import agent_defaults


class Documents:
    """保存实际文档分块，向量模式使用作者嵌入模型和 top-k。"""

    def __init__(self, options, builder, record):
        """绑定唯一检索配置与模型 token 计数方法。"""
        self.options, self.builder, self.record = options, builder, record
        self.documents = {}
        self.vectors = {}
        self.punkt = PunktSentenceTokenizer()

    def insert(self, name, text):
        """按完整行组织 token 分块，保留原文，不把摘要冒充日志。"""
        if self.options["mode"] == "full_context":
            self.documents[name] = [text]
            return
        splitter = import_module("llama_index.core.node_parser").SentenceSplitter(
            chunk_size=self.options["chunk_tokens"], paragraph_separator="\n", tokenizer=self._token_positions, chunking_tokenizer_fn=self._sentences,
        )
        chunks = splitter.split_text(text)
        self.documents[name] = chunks
        self.vectors[name] = self._embed(chunks)

    def context(self, query, names=None):
        """全文模式返回完整选定文档；向量模式按余弦距离选取原始片段。"""
        names = list(self.documents) if names is None else names
        entries = [(name, index, text) for name in names for index, text in enumerate(self.documents[name])]
        if self.options["mode"] == "full_context" or not entries:
            return "\n".join(f"[{name}]\n{text}" for name, _, text in entries)
        query_vector = self._embed([query])[0]
        vectors = np.stack([self.vectors[name][index] for name, index, _ in entries])
        indices = np.argsort(-(vectors @ query_vector), kind="stable")[:self.options["top_k"]]
        return "\n".join(f"[{entries[i][0]}]\n{entries[i][2]}" for i in indices)

    def _embed(self, texts):
        """批量编码并记录嵌入用量，检索不依赖 Chroma 向量存储。"""
        values, usage = baseline_embeddings(texts, self.options["embedding"], agent_defaults()["api"]["request_timeout_seconds"])
        self.record("embedding", "document/query embedding", json.dumps(usage))
        values = np.asarray(values, dtype=np.float32)
        return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), np.finfo(np.float32).tiny)

    def _token_positions(self, text):
        """分块器只消费长度，复用项目 tokenizer 计数，不下载额外编码表。"""
        return range(self.builder.count(text))

    def _sentences(self, text):
        """复用相同 Punkt 分句算法，通过显式注入避免全局 NLTK 下载初始化。"""
        return import_module("llama_index.core.node_parser.text.utils").split_by_sentence_tokenizer_internal(text, self.punkt)
