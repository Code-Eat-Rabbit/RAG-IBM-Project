"""
检索模块 (Retrieval Module)
==========================

本模块为 RAG Pipeline 提供文档检索功能。它是连接向量数据库和问题处理的中间层，
负责从存储的文档中检索与用户查询最相关的内容。

在 RAG Pipeline 中的位置：
    questions_processing.py (问题处理)
            ↓
    retrieval.py (文档检索) ← 当前模块
            ↓
    reranking.py (LLM 重排序，可选)

三种检索策略对比：

| 策略 | 实现 | 优点 | 缺点 | 使用场景 |
|------|------|------|------|----------|
| BM25 | 关键词匹配 | 精确匹配、速度快 | 不理解语义 | 专业术语、特定数值 |
| Vector | FAISS 向量搜索 | 语义理解、泛化能力强 | 可能错失精确匹配 | 语义查询、概念理解 |
| Hybrid | Vector + LLM 重排序 | 最佳质量、两阶段验证 | 慢、成本高 | 关键问题、竞赛 |

主要依赖：
    - faiss: Facebook AI Similarity Search，高效的向量相似度搜索库
    - rank_bm25: BM25 算法实现，用于关键词检索
    - openai: 用于生成文本嵌入向量（text-embedding-3-large）

数据流向：
    输入: vector_dbs/*.faiss + documents/*.json
    输出: List[Dict] 格式: [{"distance": float, "page": int, "text": str}]
"""

import json
import logging
from typing import List, Tuple, Dict, Union
from rank_bm25 import BM25Okapi
import pickle
from pathlib import Path
import faiss
from openai import OpenAI
from dotenv import load_dotenv
import os
import numpy as np
from src.reranking import LLMReranker

_log = logging.getLogger(__name__)


class BM25Retriever:
    """
    BM25 关键词检索器

    BM25 (Best Matching 25) 是一种基于词频和逆文档频率的检索算法，
    用于评估文档与查询的相关性。它是对传统 TF-IDF 算法的改进。

    算法原理：
        - 考虑词项频率 (TF)：查询词在文档中出现的次数
        - 考虑逆文档频率 (IDF)：词项在整个文档集合中的稀有程度
        - 文档长度归一化：避免长文档占优势
        - 饱和参数：控制词项频率的影响

    适用场景：
        - 查询包含专业术语、公司名称、数值等精确关键词
        - 需要快速检索的简单场景

    使用示例：
        >>> retriever = BM25Retriever(bm25_db_dir, documents_dir)
        >>> results = retriever.retrieve_by_company_name(
        ...     company_name="ABC Corp",
        ...     query="revenue 2023",
        ...     top_n=5
        ... )
    """

    def __init__(self, bm25_db_dir: Path, documents_dir: Path):
        """
        初始化 BM25 检索器

        Args:
            bm25_db_dir: BM25 索引文件目录 (*.pkl)
            documents_dir: 文档 JSON 文件目录 (*.json)
        """
        self.bm25_db_dir = bm25_db_dir
        self.documents_dir = documents_dir

    def retrieve_by_company_name(self, company_name: str, query: str, top_n: int = 3, return_parent_pages: bool = False) -> List[Dict]:
        """
        使用 BM25 算法检索与查询最相关的文档片段

        检索流程：
            1. 在 documents_dir 中查找目标公司的 JSON 文档
            2. 加载对应的 BM25 索引文件（.pkl）
            3. 对查询进行分词（简单按空格分割）
            4. 计算 BM25 分数并排序
            5. 返回 top_n 个结果（chunks 或 parent pages）

        Args:
            company_name: 公司名称，用于定位特定文档
            query: 查询字符串
            top_n: 返回结果数量（默认 3）
            return_parent_pages: 是否返回完整父页面而非片段

        Returns:
            检索结果列表，每个结果包含：
                - distance: BM25 分数（越大越相关，与向量距离相反）
                - page: 页码
                - text: 文本内容（片段或完整页面）

        Raises:
            ValueError: 当找不到指定公司名称的文档时

        数据结构示例：
            输入文档 (documents/*.json):
            {
                "metainfo": {"company_name": "ABC Corp", "sha1_name": "abc123"},
                "content": {
                    "pages": [{"page": 1, "text": "完整页面文本..."}],
                    "chunks": [{"page": 1, "text": "文本片段1..."}]
                }
            }

            输出结果:
            [
                {"distance": 15.234, "page": 15, "text": "匹配的文本..."},
                {"distance": 12.567, "page": 8, "text": "另一个匹配文本..."}
            ]
        """
        # 步骤 1: 查找目标公司的文档
        document_path = None
        for path in self.documents_dir.glob("*.json"):
            with open(path, 'r', encoding='utf-8') as f:
                doc = json.load(f)
                if doc["metainfo"]["company_name"] == company_name:
                    document_path = path
                    document = doc
                    break

        if document_path is None:
            raise ValueError(f"No report found with '{company_name}' company name.")

        # 步骤 2: 加载对应的 BM25 索引
        # BM25 索引文件名格式: {sha1_name}.pkl
        bm25_path = self.bm25_db_dir / f"{document['metainfo']['sha1_name']}.pkl"
        with open(bm25_path, 'rb') as f:
            bm25_index = pickle.load(f)

        # 步骤 3: 获取文档内容
        chunks = document["content"]["chunks"]  # 文本片段列表
        pages = document["content"]["pages"]    # 完整页面列表

        # 步骤 4: 计算查询的 BM25 分数
        # BM25 分数计算：score(q,d) = Σ IDF(qi) × (f(qi,d) × (k1+1)) / (f(qi,d) + k1 × (1-b+b×|d|/avgdl))
        # 其中：f(qi,d) 是词项频率，|d| 是文档长度，avgdl 是平均文档长度
        tokenized_query = query.split()  # 简单分词（按空格）
        scores = bm25_index.get_scores(tokenized_query)  # 返回每个 chunk 的分数

        # 步骤 5: 获取 top_n 个结果
        actual_top_n = min(top_n, len(scores))  # 防止请求超过文档数量
        # 按分数降序排序，取前 N 个索引
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:actual_top_n]

        # 步骤 6: 构建返回结果
        retrieval_results = []
        seen_pages = set()  # 用于去重（当返回父页面时）

        for index in top_indices:
            score = round(float(scores[index]), 4)  # BM25 分数（越大越好）
            chunk = chunks[index]
            # 查找该 chunk 所属的完整页面
            parent_page = next(page for page in pages if page["page"] == chunk["page"])

            if return_parent_pages:
                # 父文档检索模式：返回完整的父页面文本
                # 使用 seen_pages 去重，避免同一页面返回多次
                if parent_page["page"] not in seen_pages:
                    seen_pages.add(parent_page["page"])
                    result = {
                        "distance": score,  # BM25 分数
                        "page": parent_page["page"],
                        "text": parent_page["text"]  # 完整页面文本
                    }
                    retrieval_results.append(result)
            else:
                # 标准模式：返回检索到的文本片段
                result = {
                    "distance": score,
                    "page": chunk["page"],
                    "text": chunk["text"]  # 文本片段
                }
                retrieval_results.append(result)

        return retrieval_results



class VectorRetriever:
    """
    FAISS 向量检索器

    使用 FAISS (Facebook AI Similarity Search) 进行高效的向量相似度搜索。
    将查询转换为嵌入向量，然后在预构建的向量数据库中搜索最相似的文档片段。

    向量搜索原理：
        1. 使用 OpenAI 的 text-embedding-3-large 模型将文本转换为 3072 维向量
        2. FAISS 使用近似最近邻 (ANN) 算法快速搜索
        3. 返回 L2 距离最小的 k 个向量（距离越小越相似）

    适用场景：
        - 语义查询：理解查询意图而非关键词匹配
        - 概念理解：能识别同义词和相关概念
        - 这是最常用的检索方式，也是比赛获胜方案的基础

    使用示例：
        >>> retriever = VectorRetriever(vector_db_dir, documents_dir)
        >>> results = retriever.retrieve_by_company_name(
        ...     company_name="ABC Corp",
        ...     query="What were the main revenue drivers in 2023?",
        ...     top_n=10
        ... )
    """

    def __init__(self, vector_db_dir: Path, documents_dir: Path):
        """
        初始化向量检索器

        加载所有 FAISS 索引和对应的 JSON 文档到内存。

        Args:
            vector_db_dir: FAISS 索引文件目录 (*.faiss)
            documents_dir: 文档 JSON 文件目录 (*.json)
        """
        self.vector_db_dir = vector_db_dir
        self.documents_dir = documents_dir
        self.all_dbs = self._load_dbs()  # 加载所有数据库
        self.llm = self._set_up_llm()    # 设置 OpenAI 客户端（用于生成嵌入）

    def _set_up_llm(self):
        """
        设置 OpenAI 客户端，用于生成文本嵌入向量

        从 .env 文件中读取 OPENAI_API_KEY

        Returns:
            OpenAI 客户端实例
        """
        load_dotenv()  # 从 .env 文件加载环境变量
        llm = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            timeout=None,      # 无超时限制（适用于长文档嵌入）
            max_retries=2      # 失败时最多重试 2 次
            )
        return llm

    @staticmethod
    def set_up_llm():
        """
        静态方法：设置 OpenAI 客户端

        这是一个静态方法，可以在不实例化 VectorRetriever 的情况下调用。
        主要用于 get_strings_cosine_similarity() 静态方法中。

        Returns:
            OpenAI 客户端实例
        """
        load_dotenv()
        llm = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            timeout=None,
            max_retries=2
            )
        return llm

    def _load_dbs(self):
        """
        加载所有 FAISS 向量索引和对应的 JSON 文档

        处理流程：
            1. 扫描 documents_dir 中的所有 JSON 文件
            2. 为每个 JSON 文件查找对应的 FAISS 索引（文件名相同，扩展名为 .faiss）
            3. 验证 JSON 文档的 schema（必须包含 metainfo 和 content）
            4. 加载 FAISS 索引到内存
            5. 构建报告列表

        Returns:
            报告列表，每个报告是一个字典：
                {
                    "name": 文件名（不含扩展名）,
                    "vector_db": FAISS 索引对象,
                    "document": JSON 文档内容
                }

        数据结构：
            JSON 文档格式:
            {
                "metainfo": {
                    "company_name": "ABC Corp",
                    "sha1_name": "abc123..."  # 用于匹配 FAISS 索引文件名
                },
                "content": {
                    "pages": [{"page": 1, "text": "..."}],
                    "chunks": [{"page": 1, "text": "..."}]
                }
            }
        """
        all_dbs = []
        # 获取所有 JSON 文档路径
        all_documents_paths = list(self.documents_dir.glob('*.json'))
        # 构建 FAISS 索引文件映射：{文件名: 文件路径}
        vector_db_files = {db_path.stem: db_path for db_path in self.vector_db_dir.glob('*.faiss')}

        for document_path in all_documents_paths:
            stem = document_path.stem  # 文件名（不含扩展名）

            # 检查是否存在对应的 FAISS 索引
            if stem not in vector_db_files:
                _log.warning(f"No matching vector DB found for document {document_path.name}")
                continue

            # 加载 JSON 文档
            try:
                with open(document_path, 'r', encoding='utf-8') as f:
                    document = json.load(f)
            except Exception as e:
                _log.error(f"Error loading JSON from {document_path.name}: {e}")
                continue

            # 验证文档 schema
            if not (isinstance(document, dict) and "metainfo" in document and "content" in document):
                _log.warning(f"Skipping {document_path.name}: does not match the expected schema.")
                continue

            # 加载 FAISS 索引
            try:
                vector_db = faiss.read_index(str(vector_db_files[stem]))
            except Exception as e:
                _log.error(f"Error reading vector DB for {document_path.name}: {e}")
                continue

            # 构建报告对象
            report = {
                "name": stem,
                "vector_db": vector_db,      # FAISS 索引对象
                "document": document         # 完整 JSON 文档
            }
            all_dbs.append(report)

        return all_dbs

    @staticmethod
    def get_strings_cosine_similarity(str1, str2):
        """
        计算两个字符串之间的余弦相似度

        余弦相似度衡量两个向量在方向上的相似程度，范围 [-1, 1]。
        对于文本嵌入，通常范围是 [0, 1]，值越大表示越相似。

        计算公式：
            similarity = (A · B) / (||A|| × ||B||)
            其中：· 是点积，||A|| 是向量 A 的 L2 范数

        Args:
            str1: 第一个字符串
            str2: 第二个字符串

        Returns:
            余弦相似度（0-1 之间，四舍五入到 4 位小数）

        使用示例：
            >>> similarity = VectorRetriever.get_strings_cosine_similarity(
            ...     "The company reported strong revenue growth",
            ...     "Revenue increased significantly"
            ... )
            >>> print(similarity)  # 可能输出 0.8234
        """
        # 获取 OpenAI 客户端
        llm = VectorRetriever.set_up_llm()

        # 生成两个字符串的嵌入向量
        # model="text-embedding-3-large": 3072 维向量，语义表示能力强
        embeddings = llm.embeddings.create(input=[str1, str2], model="text-embedding-3-large")
        embedding1 = embeddings.data[0].embedding
        embedding2 = embeddings.data[1].embedding

        # 计算余弦相似度
        # np.dot(): 点积（对应元素相乘后求和）
        # np.linalg.norm(): L2 范数（向量长度）
        similarity_score = np.dot(embedding1, embedding2) / (np.linalg.norm(embedding1) * np.linalg.norm(embedding2))
        similarity_score = round(similarity_score, 4)

        return similarity_score

    def retrieve_by_company_name(self, company_name: str, query: str, llm_reranking_sample_size: int = None, top_n: int = 3, return_parent_pages: bool = False) -> List[Tuple[str, float]]:
        """
        使用 FAISS 向量搜索检索与查询最相关的文档片段

        检索流程：
            1. 查找目标公司的报告
            2. 将查询转换为嵌入向量（3072 维，使用 text-embedding-3-large）
            3. 使用 FAISS 进行向量相似度搜索（返回 L2 距离最小的 k 个向量）
            4. 返回 top_n 个结果（chunks 或 parent pages）

        Args:
            company_name: 公司名称
            query: 查询字符串
            llm_reranking_sample_size: 预留参数，当前未使用（用于混合检索）
            top_n: 返回结果数量（默认 3）
            return_parent_pages: 是否返回完整父页面而非片段

        Returns:
            检索结果列表，每个结果包含：
                - distance: L2 距离（越小越相似，与 BM25 分数相反）
                - page: 页码
                - text: 文本内容

        Raises:
            ValueError: 当找不到指定公司名称的文档时

        FAISS 搜索说明：
            - L2 距离：欧几里得距离，衡量两个向量在空间中的距离
            - 距离越小越相似（与 BM25 分数相反）
            - FAISS 使用近似算法，速度快但可能略有误差
        """
        # 步骤 1: 查找目标公司的报告
        target_report = None
        for report in self.all_dbs:
            document = report.get("document", {})
            metainfo = document.get("metainfo")
            if not metainfo:
                _log.error(f"Report '{report.get('name')}' is missing 'metainfo'!")
                raise ValueError(f"Report '{report.get('name')}' is missing 'metainfo'!")
            if metainfo.get("company_name") == company_name:
                target_report = report
                break

        if target_report is None:
            _log.error(f"No report found with '{company_name}' company name.")
            raise ValueError(f"No report found with '{company_name}' company name.")

        # 步骤 2: 获取文档内容和向量索引
        document = target_report["document"]
        vector_db = target_report["vector_db"]
        chunks = document["content"]["chunks"]  # 文本片段
        pages = document["content"]["pages"]    # 完整页面

        actual_top_n = min(top_n, len(chunks))  # 防止请求超过文档数量

        # 步骤 3: 将查询转换为嵌入向量
        # text-embedding-3-large: OpenAI 的最新嵌入模型，3072 维
        embedding = self.llm.embeddings.create(
            input=query,
            model="text-embedding-3-large"
        )
        embedding = embedding.data[0].embedding  # 提取向量数据
        # 转换为 FAISS 需要的格式（float32 numpy 数组）
        embedding_array = np.array(embedding, dtype=np.float32).reshape(1, -1)

        # 步骤 4: FAISS 向量搜索
        # distances: L2 距离数组（越小越相似）
        # indices: 对应的文档索引数组
        distances, indices = vector_db.search(x=embedding_array, k=actual_top_n)

        # 步骤 5: 构建返回结果
        retrieval_results = []
        seen_pages = set()  # 用于去重（当返回父页面时）

        for distance, index in zip(distances[0], indices[0]):
            distance = round(float(distance), 4)  # L2 距离（越小越好）
            chunk = chunks[index]
            parent_page = next(page for page in pages if page["page"] == chunk["page"])

            if return_parent_pages:
                # 父文档检索模式：返回完整的父页面文本
                if parent_page["page"] not in seen_pages:
                    seen_pages.add(parent_page["page"])
                    result = {
                        "distance": distance,
                        "page": parent_page["page"],
                        "text": parent_page["text"]  # 完整页面文本
                    }
                    retrieval_results.append(result)
            else:
                # 标准模式：返回检索到的文本片段
                result = {
                    "distance": distance,
                    "page": chunk["page"],
                    "text": chunk["text"]  # 文本片段
                }
                retrieval_results.append(result)

        return retrieval_results

    def retrieve_all(self, company_name: str) -> List[Dict]:
        """
        返回文档的所有页面（完整上下文模式）

        此方法用于 "full_context" 模式，跳过检索步骤，直接返回整个文档。
        这种方式适用于需要对整个文档进行分析的场景，但不适合大规模文档。

        注意：
            - 返回结果的 distance 字段固定为 0.5（无实际意义）
            - 页面按页码排序
            - 可能会消耗大量 token（取决于文档大小）

        Args:
            company_name: 公司名称

        Returns:
            所有页面的列表，每个页面包含：
                - distance: 固定为 0.5（占位值）
                - page: 页码
                - text: 页面完整文本

        Raises:
            ValueError: 当找不到指定公司名称的文档时

        使用场景：
            - 短文档（不需要检索）
            - 需要全局上下文的复杂问题
            - Gemini "thinking" 模式（直接处理长上下文）
        """
        # 查找目标公司的报告
        target_report = None
        for report in self.all_dbs:
            document = report.get("document", {})
            metainfo = document.get("metainfo")
            if not metainfo:
                continue
            if metainfo.get("company_name") == company_name:
                target_report = report
                break

        if target_report is None:
            _log.error(f"No report found with '{company_name}' company name.")
            raise ValueError(f"No report found with '{company_name}' company name.")

        # 获取所有页面
        document = target_report["document"]
        pages = document["content"]["pages"]

        # 构建返回结果（按页码排序）
        all_pages = []
        for page in sorted(pages, key=lambda p: p["page"]):
            result = {
                "distance": 0.5,  # 占位值（无实际意义）
                "page": page["page"],
                "text": page["text"]
            }
            all_pages.append(result)

        return all_pages


class HybridRetriever:
    """
    混合检索器（向量搜索 + LLM 重排序）

    结合向量检索和 LLM 重排序的两阶段检索策略，旨在提供最佳的检索质量。

    两阶段检索流程：
        阶段 1 - 向量检索：
            使用 VectorRetriever 获取大量候选文档（sample_size 个）

        阶段 2 - LLM 重排序：
            使用 LLMReranker 对候选文档进行语义相关性评分
            结合向量分数和 LLM 分数，返回最终排序结果

    适用场景：
        - 需要最高检索质量的关键问题
        - 复杂语义查询（需要深度理解）
        - 竞赛和性能敏感的应用

    性能特点：
        - 速度：慢（需要额外的 LLM API 调用）
        - 成本：高（需要消耗更多 API token）
        - 质量：最佳（结合了向量搜索和语义理解）

    使用示例：
        >>> retriever = HybridRetriever(vector_db_dir, documents_dir)
        >>> results = retriever.retrieve_by_company_name(
        ...     company_name="ABC Corp",
        ...     query="What were the main risk factors affecting profitability in 2023?",
        ...     llm_reranking_sample_size=30,
        ...     top_n=10,
        ...     llm_weight=0.7
        ... )
    """

    def __init__(self, vector_db_dir: Path, documents_dir: Path):
        """
        初始化混合检索器

        Args:
            vector_db_dir: FAISS 索引文件目录
            documents_dir: 文档 JSON 文件目录
        """
        self.vector_retriever = VectorRetriever(vector_db_dir, documents_dir)
        self.reranker = LLMReranker()  # 从 reranking.py 导入

    def retrieve_by_company_name(
        self,
        company_name: str,
        query: str,
        llm_reranking_sample_size: int = 28,
        documents_batch_size: int = 2,
        top_n: int = 6,
        llm_weight: float = 0.7,
        return_parent_pages: bool = False
    ) -> List[Dict]:
        """
        使用混合方法检索并重排序文档

        检索流程：
            1. 使用 VectorRetriever 获取初始结果（llm_reranking_sample_size 个）
            2. 使用 LLMReranker 对结果进行语义相关性评分
            3. 合并向量分数和 LLM 分数（使用 llm_weight 加权）
            4. 返回 top_n 个重排序后的结果

        分数合并公式：
            final_score = (1 - llm_weight) × normalized_vector_score + llm_weight × llm_score

        Args:
            company_name: 公司名称
            query: 查询字符串
            llm_reranking_sample_size: 初始向量检索的文档数量（默认 28）
                - 值越大，找到相关文档的概率越高，但成本也越高
            documents_batch_size: 每次 LLM 调用分析的文档数量（默认 2）
                - 影响 prompt 的构建方式
            top_n: 最终返回的结果数量（默认 6）
            llm_weight: LLM 分数的权重（0-1，默认 0.7）
                - 0.7 表示 LLM 分数占 70%，向量分数占 30%
                - 值越大，越依赖 LLM 的语义理解
            return_parent_pages: 是否返回完整父页面而非片段

        Returns:
            重排序后的检索结果列表，按最终相关性分数降序排列

        参数调优建议：
            - llm_reranking_sample_size:
                * 小值（10-20）：速度快，适合简单查询
                * 中值（20-40）：平衡性能和质量（推荐）
                * 大值（40+）：最佳质量，但成本高

            - llm_weight:
                * 0.5-0.6：向量搜索和 LLM 并重
                * 0.7-0.8：重视 LLM 语义理解（推荐）
                * 0.9+：几乎完全依赖 LLM（可能过拟合）

        示例：
            获取 30 个候选文档，使用 LLM 重排序，返回 10 个最佳结果：
            >>> results = retriever.retrieve_by_company_name(
            ...     company_name="ABC Corp",
            ...     query="main revenue drivers",
            ...     llm_reranking_sample_size=30,
            ...     top_n=10,
            ...     llm_weight=0.7
            ... )
        """
        # 阶段 1: 使用向量检索器获取初始候选文档
        # 获取比最终返回更多的文档（sample_size > top_n），以便有足够的选择空间
        vector_results = self.vector_retriever.retrieve_by_company_name(
            company_name=company_name,
            query=query,
            top_n=llm_reranking_sample_size,
            return_parent_pages=return_parent_pages
        )

        # 阶段 2: 使用 LLM 对候选文档进行重排序
        # LLMReranker 会分析每个文档与查询的语义相关性
        # 并结合向量分数计算最终的相关性分数
        reranked_results = self.reranker.rerank_documents(
            query=query,
            documents=vector_results,
            documents_batch_size=documents_batch_size,
            llm_weight=llm_weight
        )

        # 返回 top_n 个最佳结果
        return reranked_results[:top_n]
