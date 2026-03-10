"""
问题处理模块 (Question Processing Module)

该模块是 RAG（检索增强生成）Pipeline 的最终阶段，负责协调文档检索、答案生成和引用验证。

模块职责：
1. 从 JSON 文件加载问题
2. 从问题中提取公司名称
3. 协调文档检索（向量搜索 ± LLM 重排序）
4. 将检索到的上下文格式化为 LLM 可消费的形式
5. 使用多个 LLM 提供商生成结构化答案
6. 验证页面引用以防止幻觉（Hallucination）
7. 处理跨多个公司的比较问题
8. 输出调试文件和竞赛就绪的提交文件

输入：
- questions.json: 包含要回答的问题列表
- vector_dbs/: FAISS 向量数据库
- documents/: 解析后的报告文档
- subset.csv: 公司元数据（公司名称、SHA1 哈希等）

输出：
- answers_debug.json: 包含详细调试信息的答案（用于开发）
- answers.json: 竞赛提交格式的答案

与其他模块的交互：
- retrieval.py: VectorRetriever/HybridRetriever 用于文档检索
- api_requests.py: APIProcessor 用于 LLM API 调用
- prompts.py: 各种提示模板
"""

import json
from typing import Union, Dict, List, Optional
import re
from pathlib import Path
from src.retrieval import VectorRetriever, HybridRetriever
from src.api_requests import APIProcessor
from tqdm import tqdm
import pandas as pd
import threading
import concurrent.futures


class QuestionsProcessor:
    """
    问题处理器类

    这是 RAG Pipeline 中核心的问答协调器，负责：
    1. 加载和管理问题
    2. 选择合适的检索策略（向量检索 vs 混合检索）
    3. 协调 LLM 生成答案
    4. 验证引用和页码
    5. 处理多公司比较问题
    6. 并行处理多个问题

    Attributes:
        questions (List[Dict]): 加载的问题列表
        documents_dir (Path): 解析后报告文档的目录
        vector_db_dir (Path): 向量数据库目录
        subset_path (Path): 公司元数据文件路径
        new_challenge_pipeline (bool): 是否使用新竞赛管道格式
        return_parent_pages (bool): 是否返回父文档页面（父文档检索）
        llm_reranking (bool): 是否启用 LLM 重排序
        llm_reranking_sample_size (int): LLM 重排序时考虑的文档数量
        top_n_retrieval (int): 最终传递给 LLM 的文档数量
        answering_model (str): 用于生成答案的 LLM 模型
        parallel_requests (int): 并行请求的最大线程数
        api_provider (str): API 提供商（"openai", "ibm", "gemini"）
        openai_processor (APIProcessor): API 请求处理器
        full_context (bool): 是否使用完整上下文（跳过检索）
        answer_details (List): 答案详情列表
        detail_counter (int): 详情计数器
        _lock (threading.Lock): 线程锁，用于保护共享数据
    """

    def __init__(
        self,
        vector_db_dir: Union[str, Path] = './vector_dbs',
        documents_dir: Union[str, Path] = './documents',
        questions_file_path: Optional[Union[str, Path]] = None,
        new_challenge_pipeline: bool = False,
        subset_path: Optional[Union[str, Path]] = None,
        parent_document_retrieval: bool = False,
        llm_reranking: bool = False,
        llm_reranking_sample_size: int = 20,
        top_n_retrieval: int = 10,
        parallel_requests: int = 10,
        api_provider: str = "openai",
        answering_model: str = "gpt-4o-2024-08-06",
        full_context: bool = False
    ):
        """
        初始化问题处理器

        Args:
            vector_db_dir: 向量数据库目录路径
            documents_dir: 解析后的报告文档目录
            questions_file_path: 问题 JSON 文件路径
            new_challenge_pipeline: 是否使用新竞赛管道格式（影响输入输出格式）
            subset_path: 公司元数据文件路径（subset.csv 或 subset.json）
            parent_document_retrieval: 是否启用父文档检索
                - True: 返回整个父页面，提供更完整的上下文
                - False: 返回检索到的文本片段
            llm_reranking: 是否启用 LLM 重排序
                - True: 使用 HybridRetriever（FAISS + LLM 重排序）
                - False: 使用 VectorRetriever（仅 FAISS）
            llm_reranking_sample_size: LLM 重排序时考虑的文档数量
                - 从向量检索中取前 N 个结果，然后用 LLM 重排序
            top_n_retrieval: 最终传递给 LLM 的文档数量
            parallel_requests: 并行处理的最大线程数
            api_provider: API 提供商（"openai", "ibm", "gemini"）
            answering_model: 用于生成答案的 LLM 模型标识符
            full_context: 是否使用完整上下文模式
                - True: 跳过检索，使用整个文档
                - False: 使用 RAG 检索相关片段
        """
        # 加载问题列表
        self.questions = self._load_questions(questions_file_path)

        # 设置目录路径
        self.documents_dir = Path(documents_dir)
        self.vector_db_dir = Path(vector_db_dir)
        self.subset_path = Path(subset_path) if subset_path else None

        # 配置检索策略
        self.new_challenge_pipeline = new_challenge_pipeline
        self.return_parent_pages = parent_document_retrieval
        self.llm_reranking = llm_reranking
        self.llm_reranking_sample_size = llm_reranking_sample_size
        self.top_n_retrieval = top_n_retrieval

        # 配置 LLM 设置
        self.answering_model = answering_model
        self.parallel_requests = parallel_requests
        self.api_provider = api_provider
        self.openai_processor = APIProcessor(provider=api_provider)
        self.full_context = full_context

        # 初始化答案详情存储和线程锁
        self.answer_details = []
        self.detail_counter = 0
        self._lock = threading.Lock()

    def _load_questions(self, questions_file_path: Optional[Union[str, Path]]) -> List[Dict[str, str]]:
        """
        从 JSON 文件加载问题

        Args:
            questions_file_path: 问题文件路径

        Returns:
            问题字典列表

        输入格式示例：
        [
            {
                "text": "What is the revenue of \"Company A\"?",
                "kind": "number"  # name, number, boolean, names
            }
        ]
        """
        if questions_file_path is None:
            return []
        with open(questions_file_path, 'r', encoding='utf-8') as file:
            return json.load(file)

    def _format_retrieval_results(self, retrieval_results) -> str:
        """
        将向量检索结果格式化为 RAG 上下文字符串

        将检索到的文档片段转换为 LLM 可理解的格式，每个片段包含：
        - 页码信息
        - 原始文本内容（用三引号包裹）

        Args:
            retrieval_results: 检索结果列表，每个结果包含 'page' 和 'text' 字段

        Returns:
            格式化后的 RAG 上下文字符串

        输出格式示例：
        Text retrieved from page 15:
        [The company's revenue was $1.2 billion...]

        ---

        Text retrieved from page 23:
        [In the fiscal year 2023, we achieved...]
        """
        if not retrieval_results:
            return ""

        context_parts = []
        for result in retrieval_results:
            page_number = result['page']
            text = result['text']
            context_parts.append(f'Text retrieved from page {page_number}: \n"""\n{text}\n"""')

        return "\n\n---\n\n".join(context_parts)

    def _extract_references(self, pages_list: list, company_name: str) -> list:
        """
        创建竞赛提交格式的引用列表

        将页码列表转换为竞赛要求的引用格式，包含：
        - pdf_sha1: 公司 PDF 文件的 SHA1 哈希值
        - page_index: 页码索引

        Args:
            pages_list: 页码列表
            company_name: 公司名称

        Returns:
            竞赛格式的引用列表

        输出格式：
        [
            {"pdf_sha1": "abc123...", "page_index": 1},
            {"pdf_sha1": "abc123...", "page_index": 5}
        ]
        """
        # 从 subset CSV 加载公司数据
        if self.subset_path is None:
            raise ValueError("subset_path is required for new challenge pipeline when processing references.")
        self.companies_df = pd.read_csv(self.subset_path)

        # 在 subset CSV 中查找公司的 SHA1 哈希值
        matching_rows = self.companies_df[self.companies_df['company_name'] == company_name]
        if matching_rows.empty:
            company_sha1 = ""
        else:
            company_sha1 = matching_rows.iloc[0]['sha1']

        # 为每个页码创建引用条目
        refs = []
        for page in pages_list:
            refs.append({"pdf_sha1": company_sha1, "page_index": page})
        return refs

    def _validate_page_references(self, claimed_pages: list, retrieval_results: list, min_pages: int = 2, max_pages: int = 8) -> list:
        """
        验证 LLM 声称的页码是否实际来自检索结果

        LLM 可能会产生幻觉，生成不存在的页码引用。此方法：
        1. 过滤掉不在检索结果中的页码
        2. 如果有效页码少于 min_pages，从检索结果顶部添加页码
        3. 限制最大页码数为 max_pages（竞赛要求）

        Args:
            claimed_pages: LLM 声称的页码列表
            retrieval_results: 实际的检索结果列表
            min_pages: 最少有效页码数
            max_pages: 最大页码数

        Returns:
            验证后的页码列表

        验证逻辑：
        - claimed_pages = [1, 5, 10]  # LLM 声称的页码
        - retrieval_results = [page=1, page=5, page=15]  # 实际检索到的
        - validated_pages = [1, 5]  # 移除页码 10（不在检索结果中）
        - 如果 len(validated_pages) < 2，添加页码 15
        """
        if claimed_pages is None:
            claimed_pages = []

        # 提取检索结果中的所有页码
        retrieved_pages = [result['page'] for result in retrieval_results]

        # 过滤出有效的页码（在检索结果中存在的）
        validated_pages = [page for page in claimed_pages if page in retrieved_pages]

        # 检测并警告被移除的幻觉页码
        if len(validated_pages) < len(claimed_pages):
            removed_pages = set(claimed_pages) - set(validated_pages)
            print(f"Warning: Removed {len(removed_pages)} hallucinated page references: {removed_pages}")

        # 如果有效页码不足，从检索结果顶部补充
        if len(validated_pages) < min_pages and retrieval_results:
            existing_pages = set(validated_pages)

            for result in retrieval_results:
                page = result['page']
                if page not in existing_pages:
                    validated_pages.append(page)
                    existing_pages.add(page)

                    if len(validated_pages) >= min_pages:
                        break

        # 限制最大页码数
        if len(validated_pages) > max_pages:
            print(f"Trimming references from {len(validated_pages)} to {max_pages} pages")
            validated_pages = validated_pages[:max_pages]

        return validated_pages

    def get_answer_for_company(self, company_name: str, question: str, schema: str) -> dict:
        """
        获取单个公司的完整问答流程

        这是一个核心方法，执行完整的单公司 RAG 问答流程：
        1. 选择检索器（VectorRetriever 或 HybridRetriever）
        2. 检索相关文档
        3. 格式化为 RAG context
        4. 调用 LLM 生成答案
        5. 验证和添加引用

        Args:
            company_name: 公司名称
            question: 问题文本
            schema: 答案类型/模式（number, name, boolean, names 等）

        Returns:
            包含答案和元数据的字典：
            {
                "final_answer": "答案文本",
                "step_by_step_analysis": "逐步分析",
                "reasoning_summary": "推理摘要",
                "relevant_pages": [1, 5, 10],
                "references": [{"pdf_sha1": "...", "page_index": 1}]
            }

        Raises:
            ValueError: 如果未找到相关上下文
        """
        # 步骤 1: 根据配置选择检索器
        # 如果启用 LLM 重排序，使用 HybridRetriever（FAISS + LLM 重排序）
        # 否则使用 VectorRetriever（仅 FAISS 向量搜索）
        if self.llm_reranking:
            retriever = HybridRetriever(
                vector_db_dir=self.vector_db_dir,
                documents_dir=self.documents_dir
            )
        else:
            retriever = VectorRetriever(
                vector_db_dir=self.vector_db_dir,
                documents_dir=self.documents_dir
            )

        # 步骤 2: 检索相关文档
        # 完整上下文模式：使用整个文档，跳过检索
        # RAG 模式：基于查询检索相关片段
        if self.full_context:
            retrieval_results = retriever.retrieve_all(company_name)
        else:
            retrieval_results = retriever.retrieve_by_company_name(
                company_name=company_name,
                query=question,
                llm_reranking_sample_size=self.llm_reranking_sample_size,
                top_n=self.top_n_retrieval,
                return_parent_pages=self.return_parent_pages
            )

        # 检查是否找到相关上下文
        if not retrieval_results:
            raise ValueError("No relevant context found")

        # 步骤 3: 将检索结果格式化为 RAG 上下文
        rag_context = self._format_retrieval_results(retrieval_results)

        # 步骤 4: 调用 LLM 生成结构化答案
        answer_dict = self.openai_processor.get_answer_from_rag_context(
            question=question,
            rag_context=rag_context,
            schema=schema,
            model=self.answering_model
        )
        self.response_data = self.openai_processor.response_data

        # 步骤 5: 如果是新竞赛管道，验证页码并创建引用
        if self.new_challenge_pipeline:
            pages = answer_dict.get("relevant_pages", [])
            validated_pages = self._validate_page_references(pages, retrieval_results)
            answer_dict["relevant_pages"] = validated_pages
            answer_dict["references"] = self._extract_references(validated_pages, company_name)
        return answer_dict

    def _extract_companies_from_subset(self, question_text: str) -> list[str]:
        """
        从问题中提取公司名称

        通过在问题文本中搜索与 subset 文件中的公司名称匹配来提取公司。
        使用正则表达式匹配，优先匹配较长的公司名称（避免部分匹配）。

        Args:
            question_text: 问题文本

        Returns:
            从问题中提取的公司名称列表

        匹配策略：
        1. 按长度降序排序公司名称（避免 "ABC Inc." 被 "ABC" 匹配）
        2. 使用正则表达式匹配整个公司名称（后面跟单词边界）
        3. 匹配后从问题文本中移除已匹配的公司名称

        示例：
        问题: "Compare revenue of \"ABC Inc.\" and \"XYZ Corp.\""
        返回: ["ABC Inc.", "XYZ Corp."]
        """
        # 加载公司数据（如果尚未加载）
        if not hasattr(self, 'companies_df'):
            if self.subset_path is None:
                raise ValueError("subset_path must be provided to use subset extraction")
            self.companies_df = pd.read_csv(self.subset_path)

        found_companies = []
        # 按长度降序排序公司名称，避免短名称覆盖长名称
        company_names = sorted(self.companies_df['company_name'].unique(), key=len, reverse=True)

        for company in company_names:
            # 转义公司名称中的特殊字符，用于正则表达式
            escaped_company = re.escape(company)

            # 匹配公司名称后跟单词边界或行尾
            pattern = rf'{escaped_company}(?:\W|$)'

            # 在问题文本中搜索公司名称
            if re.search(pattern, question_text, re.IGNORECASE):
                found_companies.append(company)
                # 从问题文本中移除已匹配的公司名称，避免重复匹配
                question_text = re.sub(pattern, '', question_text, flags=re.IGNORECASE)

        return found_companies

    def process_question(self, question: str, schema: str):
        """
        处理单个问题，根据问题类型分发到不同的处理逻辑

        判断问题是单公司问题还是多公司比较问题，并分发到相应的处理方法。

        Args:
            question: 问题文本
            schema: 答案类型/模式

        Returns:
            答案字典，包含答案和引用信息

        处理流程：
        1. 从问题中提取公司名称
        2. 如果没有找到公司，抛出错误
        3. 如果只有一个公司，调用 get_answer_for_company
        4. 如果有多个公司，调用 process_comparative_question
        """
        # 从问题中提取公司名称
        if self.new_challenge_pipeline:
            # 新格式：从 subset 文件中匹配公司名称
            extracted_companies = self._extract_companies_from_subset(question)
        else:
            # 旧格式：从问题中提取引号中的公司名称
            extracted_companies = re.findall(r'"([^"]*)"', question)

        # 验证至少找到一个公司
        if len(extracted_companies) == 0:
            raise ValueError("No company name found in the question.")

        # 根据公司数量分发处理
        if len(extracted_companies) == 1:
            # 单公司问题
            company_name = extracted_companies[0]
            answer_dict = self.get_answer_for_company(company_name=company_name, question=question, schema=schema)
            return answer_dict
        else:
            # 多公司比较问题
            return self.process_comparative_question(question, extracted_companies, schema)

    def _create_answer_detail_ref(self, answer_dict: dict, question_index: int) -> str:
        """
        创建答案详情的引用 ID 并存储详情数据

        将答案的详细信息（逐步分析、推理摘要、相关页码等）存储到 answer_details 列表中，
        并返回一个 JSON 引用指针。

        Args:
            answer_dict: 包含答案详细信息的字典
            question_index: 问题的索引

        Returns:
            JSON 引用字符串，格式为 "#/answer_details/{index}"

        使用线程锁确保并发安全。
        """
        ref_id = f"#/answer_details/{question_index}"
        with self._lock:
            self.answer_details[question_index] = {
                "step_by_step_analysis": answer_dict['step_by_step_analysis'],
                "reasoning_summary": answer_dict['reasoning_summary'],
                "relevant_pages": answer_dict['relevant_pages'],
                "response_data": self.response_data,
                "self": ref_id
            }
        return ref_id

    def _calculate_statistics(self, processed_questions: List[dict], print_stats: bool = False) -> dict:
        """
        计算已处理问题的统计信息

        Args:
            processed_questions: 已处理的问题列表
            print_stats: 是否打印统计信息到控制台

        Returns:
            包含统计信息的字典：
            {
                "total_questions": 总问题数,
                "error_count": 错误数,
                "na_count": N/A 答案数,
                "success_count": 成功回答数
            }
        """
        total_questions = len(processed_questions)
        error_count = sum(1 for q in processed_questions if "error" in q)
        na_count = sum(1 for q in processed_questions if (q.get("value") if "value" in q else q.get("answer")) == "N/A")
        success_count = total_questions - error_count - na_count
        if print_stats:
            print(f"\nFinal Processing Statistics:")
            print(f"Total questions: {total_questions}")
            print(f"Errors: {error_count} ({(error_count/total_questions)*100:.1f}%)")
            print(f"N/A answers: {na_count} ({(na_count/total_questions)*100:.1f}%)")
            print(f"Successfully answered: {success_count} ({(success_count/total_questions)*100:.1f}%)\n")

        return {
            "total_questions": total_questions,
            "error_count": error_count,
            "na_count": na_count,
            "success_count": success_count
        }

    def process_questions_list(self, questions_list: List[dict], output_path: str = None, submission_file: bool = False, team_email: str = "", submission_name: str = "", pipeline_details: str = "") -> dict:
        """
        处理问题列表（支持并行处理）

        这是批量处理问题的主要方法，支持：
        1. 顺序处理（parallel_requests <= 1）
        2. 并行处理（使用 ThreadPoolExecutor）
        3. 进度保存（每批处理后）
        4. 统计计算

        Args:
            questions_list: 要处理的问题列表
            output_path: 输出文件路径
            submission_file: 是否生成竞赛提交格式文件
            team_email: 团队邮箱（用于竞赛提交）
            submission_name: 提交名称
            pipeline_details: 管道详细信息

        Returns:
            包含处理结果的字典：
            {
                "questions": 已处理的问题列表,
                "answer_details": 答案详情列表,
                "statistics": 统计信息
            }
        """
        total_questions = len(questions_list)
        # 为每个问题添加索引，以便知道在哪里写入答案详情
        questions_with_index = [{**q, "_question_index": i} for i, q in enumerate(questions_list)]
        self.answer_details = [None] * total_questions  # 预分配答案详情列表
        processed_questions = []
        parallel_threads = self.parallel_requests

        # 顺序处理模式
        if parallel_threads <= 1:
            for question_data in tqdm(questions_with_index, desc="Processing questions"):
                processed_question = self._process_single_question(question_data)
                processed_questions.append(processed_question)
                if output_path:
                    self._save_progress(processed_questions, output_path, submission_file=submission_file, team_email=team_email, submission_name=submission_name, pipeline_details=pipeline_details)
        # 并行处理模式
        else:
            with tqdm(total=total_questions, desc="Processing questions") as pbar:
                # 分批处理问题
                for i in range(0, total_questions, parallel_threads):
                    batch = questions_with_index[i : i + parallel_threads]
                    # 使用线程池并行处理当前批次
                    with concurrent.futures.ThreadPoolExecutor(max_workers=parallel_threads) as executor:
                        # executor.map 会按输入列表的顺序返回结果
                        batch_results = list(executor.map(self._process_single_question, batch))
                    processed_questions.extend(batch_results)

                    # 保存进度
                    if output_path:
                        self._save_progress(processed_questions, output_path, submission_file=submission_file, team_email=team_email, submission_name=submission_name, pipeline_details=pipeline_details)
                    pbar.update(len(batch_results))

        # 计算并打印统计信息
        statistics = self._calculate_statistics(processed_questions, print_stats = True)

        return {
            "questions": processed_questions,
            "answer_details": self.answer_details,
            "statistics": statistics
        }

    def _process_single_question(self, question_data: dict) -> dict:
        """
        处理单个问题（线程安全）

        这是问题处理的基本单元，被 process_questions_list 调用。
        处理单个问题并返回格式化的结果。

        Args:
            question_data: 问题数据字典，包含：
                - _question_index: 问题索引
                - text/question: 问题文本
                - kind/schema: 答案类型

        Returns:
            格式化的答案字典，包含：
                - question_text/question: 问题文本
                - kind/schema: 答案类型
                - value/answer: 答案值
                - references: 引用列表（竞赛格式）
                - answer_details: 答案详情引用
                - error: 错误信息（如果有）
        """
        question_index = question_data.get("_question_index", 0)

        # 根据管道格式提取问题文本和模式
        if self.new_challenge_pipeline:
            question_text = question_data.get("text")
            schema = question_data.get("kind")
        else:
            question_text = question_data.get("question")
            schema = question_data.get("schema")

        try:
            # 处理问题
            answer_dict = self.process_question(question_text, schema)

            # 处理错误情况
            if "error" in answer_dict:
                detail_ref = self._create_answer_detail_ref({
                    "step_by_step_analysis": None,
                    "reasoning_summary": None,
                    "relevant_pages": None
                }, question_index)
                if self.new_challenge_pipeline:
                    return {
                        "question_text": question_text,
                        "kind": schema,
                        "value": None,
                        "references": [],
                        "error": answer_dict["error"],
                        "answer_details": {"$ref": detail_ref}
                    }
                else:
                    return {
                        "question": question_text,
                        "schema": schema,
                        "answer": None,
                        "error": answer_dict["error"],
                        "answer_details": {"$ref": detail_ref},
                    }

            # 处理成功情况
            detail_ref = self._create_answer_detail_ref(answer_dict, question_index)
            if self.new_challenge_pipeline:
                return {
                    "question_text": question_text,
                    "kind": schema,
                    "value": answer_dict.get("final_answer"),
                    "references": answer_dict.get("references", []),
                    "answer_details": {"$ref": detail_ref}
                }
            else:
                return {
                    "question": question_text,
                    "schema": schema,
                    "answer": answer_dict.get("final_answer"),
                    "answer_details": {"$ref": detail_ref},
                }
        except Exception as err:
            # 处理异常
            return self._handle_processing_error(question_text, schema, err, question_index)

    def _handle_processing_error(self, question_text: str, schema: str, err: Exception, question_index: int) -> dict:
        """
        处理问题处理过程中的错误

        捕获异常、记录错误详情，并返回包含错误信息的格式化字典。

        Args:
            question_text: 问题文本
            schema: 答案类型
            err: 异常对象
            question_index: 问题索引

        Returns:
            包含错误信息的格式化字典
        """
        import traceback
        error_message = str(err)
        tb = traceback.format_exc()
        error_ref = f"#/answer_details/{question_index}"
        error_detail = {
            "error_traceback": tb,
            "self": error_ref
        }

        # 使用线程锁安全地存储错误详情
        with self._lock:
            self.answer_details[question_index] = error_detail

        # 打印错误信息
        print(f"Error encountered processing question: {question_text}")
        print(f"Error type: {type(err).__name__}")
        print(f"Error message: {error_message}")
        print(f"Full traceback:\n{tb}\n")

        # 返回格式化的错误响应
        if self.new_challenge_pipeline:
            return {
                "question_text": question_text,
                "kind": schema,
                "value": None,
                "references": [],
                "error": f"{type(err).__name__}: {error_message}",
                "answer_details": {"$ref": error_ref}
            }
        else:
            return {
                "question": question_text,
                "schema": schema,
                "answer": None,
                "error": f"{type(err).__name__}: {error_message}",
                "answer_details": {"$ref": error_ref},
            }

    def _post_process_submission_answers(self, processed_questions: List[dict]) -> List[dict]:
        """
        将答案后处理为竞赛提交格式

        执行以下转换：
        1. 将页码索引从 1-based 转换为 0-based（竞赛要求）
        2. 清除 N/A 答案的引用
        3. 按照提交模式格式化答案
        4. 从答案详情中包含 step_by_step_analysis

        Args:
            processed_questions: 已处理的问题列表

        Returns:
            后处理的答案列表，符合竞赛提交格式

        注意：
        - 竞赛要求 0-based 页码索引（page_index: 0 表示第一页）
        - 调试时使用 1-based 页码索引更直观
        """
        submission_answers = []

        for q in processed_questions:
            question_text = q.get("question_text") or q.get("question")
            kind = q.get("kind") or q.get("schema")
            value = "N/A" if "error" in q else (q.get("value") if "value" in q else q.get("answer"))
            references = q.get("references", [])

            # 从答案详情中提取逐步分析
            answer_details_ref = q.get("answer_details", {}).get("$ref", "")
            step_by_step_analysis = None
            if answer_details_ref and answer_details_ref.startswith("#/answer_details/"):
                try:
                    index = int(answer_details_ref.split("/")[-1])
                    if 0 <= index < len(self.answer_details) and self.answer_details[index]:
                        step_by_step_analysis = self.answer_details[index].get("step_by_step_analysis")
                except (ValueError, IndexError):
                    pass

            # 如果答案是 N/A，清除引用
            if value == "N/A":
                references = []
            else:
                # 将页码索引从 1-based 转换为 0-based
                # 竞赛要求 0-based 页码索引，但调试时使用 1-based 更直观
                references = [
                    {
                        "pdf_sha1": ref["pdf_sha1"],
                        "page_index": ref["page_index"] - 1
                    }
                    for ref in references
                ]

            # 构建提交格式的答案
            submission_answer = {
                "question_text": question_text,
                "kind": kind,
                "value": value,
                "references": references,
            }

            # 如果有逐步分析，添加到提交中
            if step_by_step_analysis:
                submission_answer["reasoning_process"] = step_by_step_analysis

            submission_answers.append(submission_answer)

        return submission_answers

    def _save_progress(self, processed_questions: List[dict], output_path: Optional[str], submission_file: bool = False, team_email: str = "", submission_name: str = "", pipeline_details: str = ""):
        """
        保存处理进度和结果

        保存两种格式的文件：
        1. 调试文件（*_debug.json）：包含完整的答案详情和统计信息
        2. 提交文件（answers.json）：竞赛提交格式

        Args:
            processed_questions: 已处理的问题列表
            output_path: 输出文件路径
            submission_file: 是否生成提交格式文件
            team_email: 团队邮箱
            submission_name: 提交名称
            pipeline_details: 管道详细信息
        """
        if output_path:
            statistics = self._calculate_statistics(processed_questions)

            # 准备调试内容
            result = {
                "questions": processed_questions,
                "answer_details": self.answer_details,
                "statistics": statistics
            }
            output_file = Path(output_path)
            debug_file = output_file.with_name(output_file.stem + "_debug" + output_file.suffix)
            with open(debug_file, 'w', encoding='utf-8') as file:
                json.dump(result, file, ensure_ascii=False, indent=2)

            # 如果需要，生成提交格式文件
            if submission_file:
                # 后处理答案为提交格式
                submission_answers = self._post_process_submission_answers(processed_questions)
                submission = {
                    "answers": submission_answers,
                    "team_email": team_email,
                    "submission_name": submission_name,
                    "details": pipeline_details
                }
                with open(output_file, 'w', encoding='utf-8') as file:
                    json.dump(submission, file, ensure_ascii=False, indent=2)

    def process_all_questions(self, output_path: str = 'questions_with_answers.json', team_email: str = "79250515615@yandex.com", submission_name: str = "Ilia_Ris SO CoT + Parent Document Retrieval", submission_file: bool = False, pipeline_details: str = ""):
        """
        处理所有问题的入口方法

        这是公共 API，用于处理加载的所有问题。

        Args:
            output_path: 输出文件路径
            team_email: 团队邮箱（用于竞赛提交）
            submission_name: 提交名称
            submission_file: 是否生成竞赛提交格式文件
            pipeline_details: 管道详细信息

        Returns:
            处理结果字典，包含问题、答案详情和统计信息
        """
        result = self.process_questions_list(
            self.questions,
            output_path,
            submission_file=submission_file,
            team_email=team_email,
            submission_name=submission_name,
            pipeline_details=pipeline_details
        )
        return result

    def process_comparative_question(self, question: str, companies: List[str], schema: str) -> dict:
        """
        处理涉及多个公司的比较问题

        比较问题的处理流程：
        1. 使用 LLM 将比较问题重写为各公司的独立问题
        2. 并行处理每个公司的独立问题
        3. 汇总所有公司的答案，使用 LLM 生成最终比较答案
        4. 聚合所有公司的引用

        Args:
            question: 比较问题文本（例如："Compare the revenue of Company A and Company B"）
            companies: 涉及的公司列表
            schema: 答案类型/模式

        Returns:
            比较答案字典，包含：
                - final_answer: 比较答案
                - references: 聚合的引用列表
                - step_by_step_analysis: 逐步分析
                - reasoning_summary: 推理摘要

        处理示例：
        输入问题: "Compare the revenue of \"Company A\" and \"Company B\""

        步骤 1 - 重写问题:
        - Company A: "What is the revenue of Company A?"
        - Company B: "What is the revenue of Company B?"

        步骤 2 - 并行处理:
        - Company A 答案: "$1.2 billion" (refs: [page 10])
        - Company B 答案: "$800 million" (refs: [page 15])

        步骤 3 - 汇总比较:
        - 最终答案: "Company A's revenue ($1.2B) is 50% higher than Company B's ($800M)"
        - 聚合引用: [page 10, page 15]
        """
        # 步骤 1: 使用 LLM 将比较问题重写为各公司的独立问题
        rephrased_questions = self.openai_processor.get_rephrased_questions(
            original_question=question,
            companies=companies
        )

        individual_answers = {}
        aggregated_references = []

        # 步骤 2: 并行处理每个公司的独立问题
        def process_company_question(company: str) -> tuple[str, dict]:
            """
            辅助函数：处理一个公司的问题并返回 (company, answer) 元组
            """
            sub_question = rephrased_questions.get(company)
            if not sub_question:
                raise ValueError(f"Could not generate sub-question for company: {company}")

            answer_dict = self.get_answer_for_company(
                company_name=company,
                question=sub_question,
                schema="number"
            )
            return company, answer_dict

        # 使用线程池并行处理所有公司
        with concurrent.futures.ThreadPoolExecutor() as executor:
            # 提交所有任务
            future_to_company = {
                executor.submit(process_company_question, company): company
                for company in companies
            }

            # 收集结果
            for future in concurrent.futures.as_completed(future_to_company):
                try:
                    company, answer_dict = future.result()
                    individual_answers[company] = answer_dict

                    # 聚合引用
                    company_references = answer_dict.get("references", [])
                    aggregated_references.extend(company_references)
                except Exception as e:
                    company = future_to_company[future]
                    print(f"Error processing company {company}: {str(e)}")
                    raise

        # 步骤 3: 移除重复的引用（同一个公司的同一页码只保留一次）
        unique_refs = {}
        for ref in aggregated_references:
            key = (ref.get("pdf_sha1"), ref.get("page_index"))
            unique_refs[key] = ref
        aggregated_references = list(unique_refs.values())

        # 步骤 4: 使用所有独立答案生成最终比较答案
        comparative_answer = self.openai_processor.get_answer_from_rag_context(
            question=question,
            rag_context=individual_answers,  # 传入各公司答案作为上下文
            schema="comparative",  # 使用比较模式
            model=self.answering_model
        )
        self.response_data = self.openai_processor.response_data

        # 添加聚合的引用到最终答案
        comparative_answer["references"] = aggregated_references
        return comparative_answer
