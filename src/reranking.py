"""
文档重排序模块（Document Reranking Module）

本模块是 RAG（检索增强生成）流水线中的关键组件，用于提升检索质量。
它提供了两种重排序方法来重新排列检索到的文档，使最相关的文档排在前面。

两种重排序方法：
1. JinaReranker：基于 Jina API 的外部重排序服务，使用预训练模型直接返回重排序结果
2. LLMReranker：基于 LLM 的重排序，使用 OpenAI 的结构化输出 API 来评估文档相关性

评分策略（Score Combination）：
- LLMReranker 采用加权组合策略，结合 LLM 相关性评分和向量相似度距离
- 公式：combined_score = llm_weight * relevance_score + (1 - llm_weight) * distance
- 默认 llm_weight=0.7，更信任 LLM 的判断
- 最终按 combined_score 降序排序（分数越高越相关）

依赖模块：
- openai.OpenAI: OpenAI API 客户端，用于 LLM 重排序
- requests: HTTP 请求库，用于调用 Jina API
- concurrent.futures: ThreadPoolExecutor，实现并行处理
- src.prompts: 包含重排序提示词和 Pydantic Schema
"""

import os
from dotenv import load_dotenv
from openai import OpenAI
import requests
import src.prompts as prompts
from concurrent.futures import ThreadPoolExecutor


class JinaReranker:
    """
    Jina API 重排序器

    使用 Jina AI 的外部 API 服务进行文档重排序。
    模型：jina-reranker-v2-base-multilingual（支持多语言）
    优点：无需 LLM 调用，速度快，适合大规模处理
    缺点：依赖外部服务，需要 API 密钥

    使用示例：
        reranker = JinaReranker()
        results = reranker.rerank(query="问题", documents=["文档1", "文档2"], top_n=5)
    """

    def __init__(self):
        """
        初始化 Jina 重排序器

        设置：
        - API 端点 URL（Jina Reranker v2 API）
        - HTTP 请求头（包含认证信息）
        """
        self.url = 'https://api.jina.ai/v1/rerank'
        self.headers = self.get_headers()

    def get_headers(self):
        """
        构建 Jina API 的 HTTP 请求头

        流程：
        1. 从 .env 文件加载环境变量
        2. 读取 JINA_API_KEY
        3. 构建包含 Bearer Token 的请求头

        Returns:
            dict: HTTP 请求头，包含 Content-Type 和 Authorization
        """
        load_dotenv()
        jina_api_key = os.getenv("JINA_API_KEY")
        headers = {'Content-Type': 'application/json',
                   'Authorization': f'Bearer {jina_api_key}'}
        return headers

    def rerank(self, query, documents, top_n = 10):
        """
        调用 Jina API 对文档进行重排序

        Args:
            query (str): 用户查询问题
            documents (list): 待重排序的文档列表
            top_n (int): 返回前 N 个最相关的文档，默认 10

        Returns:
            dict: API 响应结果，包含重排序后的文档及其相关性分数

        API 响应格式：
            {
                "model": "jina-reranker-v2-base-multilingual",
                "results": [
                    {
                        "index": 2,           # 原文档在输入列表中的索引
                        "document": {...},    # 文档内容
                        "relevance_score": 0.95,  # 相关性分数
                        "text": "..."         # 文档文本
                    },
                    ...
                ]
            }
        """
        # 构建请求数据
        data = {
            "model": "jina-reranker-v2-base-multilingual",
            "query": query,
            "top_n": top_n,
            "documents": documents
        }

        # 发送 POST 请求到 Jina API
        response = requests.post(url=self.url, headers=self.headers, json=data)

        return response.json()


class LLMReranker:
    """
    基于大语言模型的重排序器

    使用 OpenAI GPT-4o-mini 模型评估文档与查询的相关性。
    通过结构化输出 API 获取精确的相关性评分和推理过程。

    核心特点：
    1. 两种处理模式：
       - 单块模式（documents_batch_size=1）：每个文档单独评分
       - 多块模式（documents_batch_size>1）：多个文档一起评分
    2. 加权评分组合：LLM 相关性 + 向量相似度
    3. 并行处理：使用 ThreadPoolExecutor 加速 API 调用
    4. 容错处理：LLM 返回不完整时使用默认分数

    使用示例：
        reranker = LLMReranker()
        results = reranker.rerank_documents(
            query="问题",
            documents=[{"text": "...", "distance": 0.1}, ...],
            documents_batch_size=4,
            llm_weight=0.7
        )
    """

    def __init__(self):
        """
        初始化 LLM 重排序器

        加载以下组件：
        - OpenAI 客户端实例
        - 单块重排序的系统提示词
        - 多块重排序的系统提示词
        - 单块评分的 Pydantic Schema（RetrievalRankingSingleBlock）
        - 多块评分的 Pydantic Schema（RetrievalRankingMultipleBlocks）

        Schema 来源：src/prompts.py
        """
        self.llm = self.set_up_llm()
        self.system_prompt_rerank_single_block = prompts.RerankingPrompt.system_prompt_rerank_single_block
        self.system_prompt_rerank_multiple_blocks = prompts.RerankingPrompt.system_prompt_rerank_multiple_blocks
        self.schema_for_single_block = prompts.RetrievalRankingSingleBlock
        self.schema_for_multiple_blocks = prompts.RetrievalRankingMultipleBlocks

    def set_up_llm(self):
        """
        设置 OpenAI 客户端

        流程：
        1. 从 .env 文件加载环境变量
        2. 读取 OPENAI_API_KEY
        3. 创建并返回 OpenAI 客户端实例

        Returns:
            OpenAI: 配置好的 OpenAI API 客户端
        """
        load_dotenv()
        llm = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        return llm

    def get_rank_for_single_block(self, query, retrieved_document):
        """
        对单个文档进行相关性评分

        使用 OpenAI 的结构化输出 API，让 LLM 评估文档与查询的相关性。

        Args:
            query (str): 用户查询问题
            retrieved_document (str): 检索到的文档文本

        Returns:
            dict: 包含以下字段的字典
                - relevance_score (float): 相关性评分（0-10）
                - reasoning (str): LLM 给出的评分理由

        API 调用详情：
        - 模型：gpt-4o-mini-2024-07-18
        - Temperature：0（确定性输出）
        - Schema：RetrievalRankingSingleBlock（强制输出结构）
        """
        # 构建用户提示词，包含查询和文档内容
        user_prompt = f'/nHere is the query:/n"{query}"/n/nHere is the retrieved text block:/n"""/n{retrieved_document}/n"""/n'

        # 调用 OpenAI 结构化输出 API
        completion = self.llm.beta.chat.completions.parse(
            model="gpt-4o-mini-2024-07-18",
            temperature=0,
            messages=[
                {"role": "system", "content": self.system_prompt_rerank_single_block},
                {"role": "user", "content": user_prompt},
            ],
            response_format=self.schema_for_single_block  # 使用 Pydantic Schema 强制结构化输出
        )

        # 解析响应
        response = completion.choices[0].message.parsed
        response_dict = response.model_dump()

        return response_dict

    def get_rank_for_multiple_blocks(self, query, retrieved_documents):
        """
        对多个文档同时进行相关性评分

        将多个文档放在一个 prompt 中，让 LLM 一次性对它们进行评分和排序。
        这可以减少 API 调用次数，但可能降低每个文档的评分质量。

        Args:
            query (str): 用户查询问题
            retrieved_documents (list[str]): 检索到的多个文档文本列表

        Returns:
            dict: 包含以下字段的字典
                - block_rankings (list): 每个文档的评分信息列表
                    - relevance_score (float): 相关性评分
                    - reasoning (str): 评分理由

        Prompt 格式说明：
        - 查询问题
        - 多个文档块（每个块标记为 Block N）
        - 使用 "---" 分隔不同块
        - 要求 LLM 返回指定数量的排名
        """
        # 格式化多个文档为 prompt
        # 每个文档标记为 "Block N:"，用 "---" 分隔
        formatted_blocks = "\n\n---\n\n".join([
            f'Block {i+1}:\n\n"""\n{text}\n"""'
            for i, text in enumerate(retrieved_documents)
        ])
        user_prompt = (
            f"Here is the query: \"{query}\"\n\n"
            "Here are the retrieved text blocks:\n"
            f"{formatted_blocks}\n\n"
            f"You should provide exactly {len(retrieved_documents)} rankings, in order."
        )

        # 调用 OpenAI 结构化输出 API
        completion = self.llm.beta.chat.completions.parse(
            model="gpt-4o-mini-2024-07-18",
            temperature=0,
            messages=[
                {"role": "system", "content": self.system_prompt_rerank_multiple_blocks},
                {"role": "user", "content": user_prompt},
            ],
            response_format=self.schema_for_multiple_blocks  # 使用多块 Schema
        )

        # 解析响应
        response = completion.choices[0].message.parsed
        response_dict = response.model_dump()

        return response_dict

    def rerank_documents(self, query: str, documents: list, documents_batch_size: int = 4, llm_weight: float = 0.7):
        """
        主方法：使用并行处理对多个文档进行重排序

        这是 LLMReranker 的核心方法，整合了完整的重排序流程：
        1. 将文档分批
        2. 并行调用 LLM API 进行相关性评分
        3. 计算 LLM 评分与向量距离的加权组合分数
        4. 按组合分数降序排序

        评分公式（Score Combination）：
            combined_score = llm_weight * relevance_score + (1 - llm_weight) * distance

        参数说明：
        - llm_weight: LLM 评分权重，默认 0.7
          - 越高越信任 LLM 判断，越低越信任向量检索
        - vector_weight: 向量相似度权重 = 1 - llm_weight
        - distance: 向量检索的 L2 距离（越小越相似）

        Args:
            query (str): 用户查询问题
            documents (list[dict]): 检索到的文档列表，每个文档包含：
                - text (str): 文档文本内容
                - distance (float): 向量检索的距离分数
                - page (int, optional): 文档所在页码
            documents_batch_size (int): 每批处理的文档数量，默认 4
                - 1: 使用单块模式（get_rank_for_single_block）
                - >1: 使用多块模式（get_rank_for_multiple_blocks）
            llm_weight (float): LLM 评分权重，范围 [0, 1]，默认 0.7

        Returns:
            list[dict]: 重排序后的文档列表，按 combined_score 降序排列
                每个文档新增字段：
                - relevance_score (float): LLM 相关性评分
                - combined_score (float): 组合分数

        流程图：
        ┌─────────────────────────────────────────────────────────────┐
        │ 输入：query, documents, batch_size, llm_weight              │
        └─────────────────────────────────────────────────────────────┘
                              │
                              ▼
        ┌─────────────────────────────────────────────────────────────┐
        │ 创建文档批次                                                  │
        │ doc_batches = [documents[i:i+batch_size] for i in range(...)]│
        └─────────────────────────────────────────────────────────────┘
                              │
                ┌─────────────┴─────────────┐
                │                           │
                ▼                           ▼
        ┌───────────────┐           ┌───────────────┐
        │ batch_size=1  │           │ batch_size>1  │
        │ 单块模式       │           │ 多块模式       │
        └───────────────┘           └───────────────┘
                │                           │
                ▼                           ▼
        ┌─────────────────────────────┐ ┌─────────────────────────────┐
        │ ThreadPoolExecutor          │ │ ThreadPoolExecutor          │
        │   ├─ get_rank_for_single    │ │   ├─ get_rank_for_multiple  │
        │   └─ 并行处理每个文档        │ │   └─ 并行处理每个批次        │
        └─────────────────────────────┘ └─────────────────────────────┘
                │                           │
                └─────────────┬─────────────┘
                              ▼
        ┌─────────────────────────────────────────────────────────────┐
        │ 对每个文档：                                                  │
        │   1. 获取 LLM 相关性评分 (relevance_score)                   │
        │   2. 计算组合分数：                                          │
        │      combined_score = llm_weight * relevance +              │
        │                       (1-llm_weight) * distance            │
        └─────────────────────────────────────────────────────────────┘
                              │
                              ▼
        ┌─────────────────────────────────────────────────────────────┐
        │ 按 combined_score 降序排序                                    │
        └─────────────────────────────────────────────────────────────┘
                              │
                              ▼
        ┌─────────────────────────────────────────────────────────────┐
        │ 输出：重排序后的文档列表                                      │
        └─────────────────────────────────────────────────────────────┘
        """
        # 计算向量权重（与 LLM 权重互补）
        vector_weight = 1 - llm_weight

        # 创建文档批次（用于多块模式）
        doc_batches = [documents[i:i + documents_batch_size] for i in range(0, len(documents), documents_batch_size)]

        # ==================== 单块模式 ====================
        # 每个文档单独调用 LLM API，评分更精确但 API 调用次数更多
        if documents_batch_size == 1:
            def process_single_doc(doc):
                """
                处理单个文档：获取 LLM 评分并计算组合分数

                Args:
                    doc (dict): 包含 text 和 distance 的文档字典

                Returns:
                    dict: 添加了 relevance_score 和 combined_score 的文档
                """
                # 获取 LLM 相关性评分
                ranking = self.get_rank_for_single_block(query, doc['text'])

                # 创建结果副本，避免修改原始数据
                doc_with_score = doc.copy()
                doc_with_score["relevance_score"] = ranking["relevance_score"]

                # 计算组合分数
                # 注意：distance 是 L2 距离（越小越好），这里直接使用
                # LLM 评分是 0-10（越大越好）
                # 加权后按降序排序（分数越大越好）
                doc_with_score["combined_score"] = round(
                    llm_weight * ranking["relevance_score"] +
                    vector_weight * doc['distance'],
                    4  # 保留 4 位小数
                )
                return doc_with_score

            # 使用线程池并行处理所有文档
            # ThreadPoolExecutor 自动管理线程，executor.map 并行执行 process_single_doc
            with ThreadPoolExecutor() as executor:
                all_results = list(executor.map(process_single_doc, documents))

        # ==================== 多块模式 ====================
        # 多个文档一起调用 LLM API，减少 API 调用次数
        else:
            def process_batch(batch):
                """
                处理一个文档批次：批量获取 LLM 评分并计算组合分数

                Args:
                    batch (list[dict]): 文档批次列表

                Returns:
                    list[dict]: 添加了评分的文档列表
                """
                # 提取批次中所有文档的文本
                texts = [doc['text'] for doc in batch]

                # 批量获取 LLM 评分
                rankings = self.get_rank_for_multiple_blocks(query, texts)
                results = []
                block_rankings = rankings.get('block_rankings', [])

                # ==================== 容错处理 ====================
                # LLM 可能返回的评分数量少于预期（如输出截断）
                if len(block_rankings) < len(batch):
                    print(f"\nWarning: Expected {len(batch)} rankings but got {len(block_rankings)}")

                    # 打印缺失评分的文档信息，便于调试
                    for i in range(len(block_rankings), len(batch)):
                        doc = batch[i]
                        print(f"Missing ranking for document on page {doc.get('page', 'unknown')}:")
                        print(f"Text preview: {doc['text'][:100]}...\n")

                    # 为缺失的评分填充默认值
                    for _ in range(len(batch) - len(block_rankings)):
                        block_rankings.append({
                            "relevance_score": 0.0,
                            "reasoning": "Default ranking due to missing LLM response"
                        })

                # 为每个文档添加评分信息
                for doc, rank in zip(batch, block_rankings):
                    doc_with_score = doc.copy()
                    doc_with_score["relevance_score"] = rank["relevance_score"]
                    doc_with_score["combined_score"] = round(
                        llm_weight * rank["relevance_score"] +
                        vector_weight * doc['distance'],
                        4
                    )
                    results.append(doc_with_score)
                return results

            # 使用线程池并行处理所有批次
            with ThreadPoolExecutor() as executor:
                batch_results = list(executor.map(process_batch, doc_batches))

            # 展平批次结果（二维列表转一维）
            all_results = []
            for batch in batch_results:
                all_results.extend(batch)

        # ==================== 最终排序 ====================
        # 按组合分数降序排序（分数越大越相关）
        all_results.sort(key=lambda x: x["combined_score"], reverse=True)
        return all_results
