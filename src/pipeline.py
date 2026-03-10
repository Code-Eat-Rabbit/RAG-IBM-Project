"""
RAG 流水线编排模块

本模块是 RAG Challenge 获奖解决方案的核心编排层，负责协调整个文档处理和问答流程。

模块功能：
----------
1. 路径配置管理 - 根据数据集和运行配置自动生成所有必要的文件路径
2. 流水线阶段编排 - 协调 PDF 解析、表格序列化、文档分块、向量数据库创建等阶段
3. 运行配置管理 - 提供预定义配置和自定义配置选项
4. 问题处理编排 - 协调检索、重排序和答案生成流程

主要数据类：
-----------
- PipelineConfig: 文件系统路径配置（静态配置）
- RunConfig: 流水线运行时行为配置（动态配置）

核心编排类：
-----------
- Pipeline: 主流水线类，提供完整的多阶段文档处理和问答能力

流水线架构：
-----------
    PDF 报告
        ↓ (PDF 解析 - pdf_parsing.py)
    解析报告 (01_parsed_reports/)
        ↓ (表格序列化 - tables_serialization.py, 可选)
    解析报告 + 序列化表格
        ↓ (报告合并 - parsed_reports_merging.py)
    合并报告 (02_merged_reports/)
        ↓ (文本分块 - text_splitter.py)
    分块报告 (chunked_reports/)
        ↓ (向量数据库 - ingestion.py)
    向量数据库 (vector_dbs/)
        ↓ (问题处理 - questions_processing.py)
    答案 (answers.json)

使用方式：
-----------
    # 创建流水线实例
    pipeline = Pipeline(root_path, run_config=config)

    # 执行完整流程
    pipeline.parse_pdf_reports()          # 解析 PDF
    pipeline.serialize_tables()            # 序列化表格（可选）
    pipeline.process_parsed_reports()      # 处理解析报告
    pipeline.process_questions()           # 处理问题并生成答案
"""

from dataclasses import dataclass
from pathlib import Path
from pyprojroot import here
import logging
import os
import json
import pandas as pd

from src.pdf_parsing import PDFParser
from src.parsed_reports_merging import PageTextPreparation
from src.text_splitter import TextSplitter
from src.ingestion import VectorDBIngestor
from src.ingestion import BM25Ingestor
from src.questions_processing import QuestionsProcessor
from src.tables_serialization import TableSerializer


@dataclass
class PipelineConfig:
    """
    流水线路径配置类

    根据是否使用序列化表格，自动生成所有必要的文件系统路径。
    使用路径后缀系统（_ser_tab）来实现不同配置的并行存储。

    路径结构：
        {root_path}/
        ├── subset.csv / subset.json          # 报告元数据
        ├── questions.json                    # 待处理问题
        ├── pdf_reports/                      # 源 PDF 文件
        ├── answers{suffix}.json              # 生成的答案
        ├── debug_data/                       # 调试输出
        │   ├── 01_parsed_reports/            # Docling 解析结果
        │   ├── 01_parsed_reports_debug/      # Docling 原始输出（含元数据）
        │   ├── 02_merged_reports{suffix}/    # 简化的 JSON 结构
        │   └── 03_reports_markdown{suffix}/  # Markdown 导出
        └── databases{suffix}/                # 数据库输出
            ├── chunked_reports/              # 分块后的报告
            ├── vector_dbs/                   # FAISS 向量数据库
            └── bm25_dbs/                     # BM25 搜索索引

    属性说明：
        root_path (Path): 数据集根目录
        subset_path (Path): 报告元数据文件路径 (CSV/JSON)
        questions_file_path (Path): 问题文件路径
        pdf_reports_dir (Path): 源 PDF 文件目录
        answers_file_path (Path): 答案输出文件路径
        debug_data_path (Path): 调试数据目录
        databases_path (Path): 数据库目录（带后缀）
        vector_db_dir (Path): 向量数据库目录
        documents_dir (Path): 分块报告目录
        bm25_db_path (Path): BM25 数据库路径
        parsed_reports_path (Path): 解析报告输出目录
        parsed_reports_debug_path (Path): Docling 原始输出目录
        merged_reports_path (Path): 合并报告输出目录
        reports_markdown_path (Path): Markdown 导出目录
    """

    def __init__(
        self,
        root_path: Path,
        subset_name: str = "subset.csv",
        questions_file_name: str = "questions.json",
        pdf_reports_dir_name: str = "pdf_reports",
        serialized: bool = False,
        config_suffix: str = ""
    ):
        """
        初始化路径配置

        参数：
            root_path: 数据集根目录路径
            subset_name: 报告元数据文件名（默认 "subset.csv"）
            questions_file_name: 问题文件名（默认 "questions.json"）
            pdf_reports_dir_name: PDF 目录名（默认 "pdf_reports"）
            serialized: 是否使用序列化表格（为 True 时添加 _ser_tab 后缀）
            config_suffix: 配置后缀（用于输出文件命名，如 "_max_nst_o3m"）
        """
        self.root_path = root_path
        # 路径后缀：使用序列化表格时添加 "_ser_tab"，实现并行存储
        suffix = "_ser_tab" if serialized else ""

        # 输入路径配置
        self.subset_path = root_path / subset_name
        self.questions_file_path = root_path / questions_file_name
        self.pdf_reports_dir = root_path / pdf_reports_dir_name

        # 输出路径配置
        self.answers_file_path = root_path / f"answers{config_suffix}.json"
        self.debug_data_path = root_path / "debug_data"
        self.databases_path = root_path / f"databases{suffix}"

        # 数据库子目录
        self.vector_db_dir = self.databases_path / "vector_dbs"
        self.documents_dir = self.databases_path / "chunked_reports"
        self.bm25_db_path = self.databases_path / "bm25_dbs"

        # 调试数据子目录名称
        self.parsed_reports_dirname = "01_parsed_reports"
        self.parsed_reports_debug_dirname = "01_parsed_reports_debug"
        # 合并报告和 markdown 导出都带后缀，支持不同配置的并行存储
        self.merged_reports_dirname = f"02_merged_reports{suffix}"
        self.reports_markdown_dirname = f"03_reports_markdown{suffix}"

        # 调试数据子目录完整路径
        self.parsed_reports_path = self.debug_data_path / self.parsed_reports_dirname
        self.parsed_reports_debug_path = self.debug_data_path / self.parsed_reports_debug_dirname
        self.merged_reports_path = self.debug_data_path / self.merged_reports_dirname
        self.reports_markdown_path = self.debug_data_path / self.reports_markdown_dirname


@dataclass
class RunConfig:
    """
    流水线运行配置类

    控制流水线各阶段的运行时行为，包括检索策略、重排序、并行度等。

    配置字段说明：
        use_serialized_tables (bool): 是否在报告中使用序列化表格
            - True: 使用 LLM 序列化的表格文本，提高表格信息提取准确率
            - False: 使用原始表格数据
            - 影响: 需要先运行 serialize_tables()，路径带 _ser_tab 后缀

        parent_document_retrieval (bool): 是否启用父文档检索
            - True: 检索时返回整个父文档而非单独的块，保持上下文完整性
            - False: 只返回检索到的文本块
            - 影响: 提高答案质量，但增加 token 消耗

        use_vector_dbs (bool): 是否使用向量数据库
            - True: 使用 FAISS 进行语义搜索
            - False: 仅使用 BM25（需设置 use_bm25_db=True）

        use_bm25_db (bool): 是否使用 BM25 数据库
            - True: 使用 BM25 进行关键词搜索
            - False: 仅使用向量数据库

        llm_reranking (bool): 是否启用 LLM 重排序
            - True: 使用 LLM 对初步检索结果进行重新排序，提高相关性
            - False: 直接使用向量相似度排序
            - 影响: 显著提高准确率，但增加 API 调用成本

        llm_reranking_sample_size (int): 重排序时考虑的文档数量
            - 从向量数据库中检索此数量文档，再由 LLM 重排序
            - 默认值: 30
            - 权衡: 数值越大越可能找到相关文档，但 API 成本越高

        top_n_retrieval (int): 最终传递给 LLM 的文档数量
            - 重排序后（或直接检索）选取的最相关文档数量
            - 默认值: 10
            - 影响: 影响答案质量和 token 消耗

        parallel_requests (int): 并行 API 请求数量
            - 同时发送的 API 请求最大数
            - 默认值: 10
            - 注意: 受 API 速率限制影响

        team_email (str): 团队联系邮箱（用于竞赛提交）
        submission_name (str): 提交名称（用于竞赛提交）
        pipeline_details (str): 流水线详细描述（用于竞赛提交）
        submission_file (bool): 是否格式化为竞赛提交格式
            - True: 使用竞赛要求的 JSON 格式
            - False: 使用详细调试格式

        full_context (bool): 是否使用全文本（跳过检索）
            - True: 将整个文档作为上下文，不进行检索
            - False: 使用 RAG 检索相关片段
            - 用途: 适用于短文档或需要全局信息的问题

        api_provider (str): API 提供商
            - "openai": OpenAI API (gpt-4o, gpt-4o-mini 等)
            - "ibm": IBM WatsonX API (竞赛专用，仅竞赛期间可用)
            - "gemini": Google Gemini API (gemini-2.0-flash-thinking 等)

        answering_model (str): 回答模型名称
            - OpenAI: "gpt-4o-2024-08-06", "gpt-4o-mini-2024-07-18"
            - IBM: "meta-llama/llama-3-3-70b-instruct" 等
            - Gemini: "gemini-2.0-flash-thinking-exp-01-21" 等

        config_suffix (str): 配置后缀
            - 用于输出文件命名，如 "_max_nst_o3m"
            - 避免: 不同配置的输出文件相互覆盖
    """

    use_serialized_tables: bool = False
    parent_document_retrieval: bool = False
    use_vector_dbs: bool = True
    use_bm25_db: bool = False
    llm_reranking: bool = False
    llm_reranking_sample_size: int = 30
    top_n_retrieval: int = 10
    parallel_requests: int = 10
    team_email: str = "79250515615@yandex.com"
    submission_name: str = "Ilia_Ris vDB + SO CoT"
    pipeline_details: str = ""
    submission_file: bool = True
    full_context: bool = False
    api_provider: str = "openai"
    answering_model: str = "gpt-4o-mini-2024-07-18"  # or "gpt-4o-2024-08-06"
    config_suffix: str = ""


class Pipeline:
    """
    RAG 流水线主编排类

    负责协调整个文档处理和问答流程，包括：
    1. PDF 解析（顺序或并行）
    2. 表格序列化（可选）
    3. 报告合并与简化
    4. Markdown 导出（可选）
    5. 文本分块
    6. 向量数据库创建
    7. BM25 数据库创建（可选）
    8. 问题处理与答案生成

    典型使用流程：
        # 初始化流水线
        pipeline = Pipeline(
            root_path=Path("data/test_set"),
            run_config=max_nst_o3m_config
        )

        # 阶段 1: 解析 PDF
        pipeline.parse_pdf_reports(parallel=True, max_workers=10)

        # 阶段 2: 序列化表格（如果配置需要）
        if run_config.use_serialized_tables:
            pipeline.serialize_tables(max_workers=10)

        # 阶段 3: 处理解析报告（合并、分块、向量化）
        pipeline.process_parsed_reports()

        # 阶段 4: 处理问题并生成答案
        pipeline.process_questions()
    """

    def __init__(
        self,
        root_path: Path,
        subset_name: str = "subset.csv",
        questions_file_name: str = "questions.json",
        pdf_reports_dir_name: str = "pdf_reports",
        run_config: RunConfig = RunConfig()
    ):
        """
        初始化流水线

        参数：
            root_path: 数据集根目录路径
            subset_name: 报告元数据文件名
            questions_file_name: 问题文件名
            pdf_reports_dir_name: PDF 目录名
            run_config: 流水线运行配置
        """
        self.run_config = run_config
        # 根据运行配置初始化所有路径
        self.paths = self._initialize_paths(root_path, subset_name, questions_file_name, pdf_reports_dir_name)
        # 如果需要，将 JSON 格式的元数据转换为 CSV
        self._convert_json_to_csv_if_needed()

    def _initialize_paths(
        self,
        root_path: Path,
        subset_name: str,
        questions_file_name: str,
        pdf_reports_dir_name: str
    ) -> PipelineConfig:
        """
        根据运行配置初始化路径

        根据是否使用序列化表格，生成带后缀的路径配置。
        这是实现不同配置并行存储的关键机制。

        返回：
            PipelineConfig: 配置好的路径对象
        """
        return PipelineConfig(
            root_path=root_path,
            subset_name=subset_name,
            questions_file_name=questions_file_name,
            pdf_reports_dir_name=pdf_reports_dir_name,
            serialized=self.run_config.use_serialized_tables,
            config_suffix=self.run_config.config_suffix
        )

    def _convert_json_to_csv_if_needed(self):
        """
        将 JSON 格式的元数据转换为 CSV（如果需要）

        检查根目录中是否存在 subset.json 且不存在 subset.csv，
        如果是，则将 JSON 转换为 CSV 格式以便后续处理。

        支持两种元数据格式：
        - subset.json: JSON 数组，每个元素代表一个报告
        - subset.csv: CSV 表格，包含报告元数据列
        """
        json_path = self.paths.root_path / "subset.json"
        csv_path = self.paths.root_path / "subset.csv"

        if json_path.exists() and not csv_path.exists():
            try:
                with open(json_path, 'r') as f:
                    data = json.load(f)

                df = pd.DataFrame(data)
                df.to_csv(csv_path, index=False)
                logging.info(f"Converted {json_path} to {csv_path}")

            except Exception as e:
                logging.error(f"Error converting JSON to CSV: {str(e)}")

    # Docling 会首次使用时自动从 HuggingFace 下载模型
    # 为了提前下载模型，创建了这个方法作为临时解决方案
    @staticmethod
    def download_docling_models():
        """
        预下载 Docling 模型

        Docling 首次使用时会自动从 HuggingFace 下载模型，
        此方法用于在运行流水线前预下载模型，避免首次解析时的等待。

        使用方式：
            Pipeline.download_docling_models()
        """
        logging.basicConfig(level=logging.DEBUG)
        parser = PDFParser(output_dir=here())
        parser.parse_and_export(input_doc_paths=[here() / "src/dummy_report.pdf"])

    def parse_pdf_reports_sequential(self):
        """
        顺序解析 PDF 报告

        使用 Docling 逐个解析 PDF 文档，输出为 JSON 格式。
        适用于调试或资源受限环境。

        输出：
            - {parsed_reports_path}/: 解析后的报告 JSON 文件
            - {parsed_reports_debug_path}/: Docling 原始输出（含大量元数据）

        注意：
            - 解析过程可能较慢，推荐使用并行版本
            - 输出文件名基于 subset.csv 中的 id 列
        """
        logging.basicConfig(level=logging.DEBUG)

        pdf_parser = PDFParser(
            output_dir=self.paths.parsed_reports_path,
            csv_metadata_path=self.paths.subset_path
        )
        pdf_parser.debug_data_path = self.paths.parsed_reports_debug_path

        pdf_parser.parse_and_export(doc_dir=self.paths.pdf_reports_dir)
        print(f"PDF reports parsed and saved to {self.paths.parsed_reports_path}")

    def parse_pdf_reports_parallel(self, chunk_size: int = 2, max_workers: int = 10):
        """
        并行解析 PDF 报告

        使用多进程并行解析多个 PDF 文档，显著提高解析速度。
        推荐用于生产环境。

        参数：
            chunk_size: 每个工作进程处理的 PDF 数量（默认 2）
            max_workers: 最大并行工作进程数（默认 10）

        工作原理：
            1. 将 PDF 文件列表分成多个块
            2. 每个工作进程处理一个块
            3. 每个进程独立运行 Docling 解析
            4. 结果汇总到输出目录

        输出：
            - {parsed_reports_path}/: 解析后的报告 JSON 文件
            - {parsed_reports_debug_path}/: Docling 原始输出

        性能建议：
            - GPU 环境: 可增加 max_workers 到 10+
            - CPU 环境: 建议 max_workers = CPU 核心数
            - chunk_size 通常设为 1-2 效果最佳
        """
        logging.basicConfig(level=logging.DEBUG)

        pdf_parser = PDFParser(
            output_dir=self.paths.parsed_reports_path,
            csv_metadata_path=self.paths.subset_path
        )
        pdf_parser.debug_data_path = self.paths.parsed_reports_debug_path

        input_doc_paths = list(self.paths.pdf_reports_dir.glob("*.pdf"))

        pdf_parser.parse_and_export_parallel(
            input_doc_paths=input_doc_paths,
            optimal_workers=max_workers,
            chunk_size=chunk_size
        )
        print(f"PDF reports parsed and saved to {self.paths.parsed_reports_path}")

    def serialize_tables(self, max_workers: int = 10):
        """
        序列化表格

        使用 LLM 将表格内容序列化为自然语言描述，
        提高表格信息的提取准确率。

        工作流程：
            1. 扫描 parsed_reports_path 中的所有 JSON 文件
            2. 找到每个表格元素
            3. 调用 LLM 生成表格的自然语言描述
            4. 将描述添加到 JSON 的 "serialized_table" 字段

        参数：
            max_workers: 并行线程数（默认 10）

        输出：
            修改 {parsed_reports_path}/ 中的 JSON 文件，
            为每个表格添加 "serialized_table" 字段

        注意：
            - 此步骤需要 API 调用，可能耗时较长
            - 使用前需确保 PDF 已解析完成
            - 必须在配置中设置 use_serialized_tables=True
        """
        serializer = TableSerializer()
        serializer.process_directory_parallel(
            self.paths.parsed_reports_path,
            max_workers=max_workers
        )

    def merge_reports(self):
        """
        合并报告

        将复杂的 Docling 解析结果简化为更易处理的结构。
        将所有文本块合并为单个字符串，生成页面列表。

        输入：{parsed_reports_path}/ 中的 JSON 文件
        输出：{merged_reports_path}/ 中的简化 JSON 文件

        简化结构：
            原始：复杂的嵌套结构（文本块、表格、图片等）
            简化：List[Page]，每个 Page 包含合并的 markdown 文本

        配置影响：
            - use_serialized_tables=True: 使用序列化表格文本
            - use_serialized_tables=False: 使用原始表格数据
        """
        ptp = PageTextPreparation(use_serialized_tables=self.run_config.use_serialized_tables)
        _ = ptp.process_reports(
            reports_dir=self.paths.parsed_reports_path,
            output_dir=self.paths.merged_reports_path
        )
        print(f"Reports saved to {self.paths.merged_reports_path}")

    def export_reports_to_markdown(self):
        """
        导出报告为 Markdown

        将处理后的报告导出为 Markdown 格式，便于人工审查。
        也用于全文本模式的 Gemini Thinking 配置。

        输出：{reports_markdown_path}/ 中的 .md 文件

        用途：
            - 调试时查看解析结果
            - 全文本模式（full_context=True）的输入
        """
        ptp = PageTextPreparation(use_serialized_tables=self.run_config.use_serialized_tables)
        ptp.export_to_markdown(
            reports_dir=self.paths.parsed_reports_path,
            output_dir=self.paths.reports_markdown_path
        )
        print(f"Reports saved to {self.paths.reports_markdown_path}")

    def chunk_reports(self, include_serialized_tables: bool = False):
        """
        分块报告

        将报告分割成较小的文本块，用于向量化。
        分块策略保持上下文完整性，同时优化检索效果。

        参数：
            include_serialized_tables: 是否包含序列化表格（通常由 run_config 控制）

        输出：{documents_dir}/ 中的分块 JSON 文件

        分块策略：
            - 按章节和页面边界分块
            - 保持块大小在合理范围（约 500-1000 tokens）
            - 保留父文档引用，用于父文档检索
        """
        text_splitter = TextSplitter()

        serialized_tables_dir = None
        if include_serialized_tables:
            serialized_tables_dir = self.paths.parsed_reports_path

        text_splitter.split_all_reports(
            self.paths.merged_reports_path,
            self.paths.documents_dir,
            serialized_tables_dir
        )
        print(f"Chunked reports saved to {self.paths.documents_dir}")

    def create_vector_dbs(self):
        """
        创建向量数据库

        使用 FAISS 从分块报告创建向量数据库，
        用于语义搜索和文档检索。

        输出：{vector_db_dir}/ 中的 FAISS 索引文件

        过程：
            1. 扫描 documents_dir 中的所有分块文件
            2. 使用 OpenAI embeddings 模型向量化文本
            3. 构建 FAISS 索引
            4. 保存索引和元数据
        """
        input_dir = self.paths.documents_dir
        output_dir = self.paths.vector_db_dir

        vdb_ingestor = VectorDBIngestor()
        vdb_ingestor.process_reports(input_dir, output_dir)
        print(f"Vector databases created in {output_dir}")

    def create_bm25_db(self):
        """
        创建 BM25 数据库

        使用 BM25 算法创建关键词搜索索引，
        可与向量数据库配合使用（混合检索）。

        输出：{bm25_db_path}/ 中的 BM25 索引文件

        用途：
            - 关键词精确匹配
            - 与语义搜索互补
            - 处理专业术语和实体名称
        """
        input_dir = self.paths.documents_dir
        output_file = self.paths.bm25_db_path

        bm25_ingestor = BM25Ingestor()
        bm25_ingestor.process_reports(input_dir, output_file)
        print(f"BM25 database created at {output_file}")

    def parse_pdf_reports(self, parallel: bool = True, chunk_size: int = 2, max_workers: int = 10):
        """
        解析 PDF 报告（路由方法）

        根据参数选择顺序或并行解析方式。

        参数：
            parallel: 是否使用并行解析（默认 True）
            chunk_size: 每个 worker 处理的 PDF 数量
            max_workers: 最大并行工作进程数
        """
        if parallel:
            self.parse_pdf_reports_parallel(chunk_size=chunk_size, max_workers=max_workers)
        else:
            self.parse_pdf_reports_sequential()

    def process_parsed_reports(self):
        """
        处理解析报告（完整流水线）

        执行报告处理的所有阶段：
        1. 合并报告 - 简化 JSON 结构
        2. 导出 Markdown - 生成可读版本
        3. 分块报告 - 为向量化做准备
        4. 创建向量数据库 - 构建 FAISS 索引

        此方法是处理已解析 PDF 的推荐方式，
        确保各阶段按正确顺序执行。
        """
        print("Starting reports processing pipeline...")

        print("Step 1: Merging reports...")
        self.merge_reports()

        print("Step 2: Exporting reports to markdown...")
        self.export_reports_to_markdown()

        print("Step 3: Chunking reports...")
        self.chunk_reports()

        print("Step 4: Creating vector databases...")
        self.create_vector_dbs()

        print("Reports processing pipeline completed successfully!")

    def _get_next_available_filename(self, base_path: Path) -> Path:
        """
        获取下一个可用的文件名

        如果文件已存在，自动添加数字后缀以避免覆盖。
        用于保存多次运行的答案结果。

        示例：
            answers.json → answers_01.json → answers_02.json

        参数：
            base_path: 基础文件路径

        返回：
            可用的文件路径（带数字后缀如果需要）
        """
        if not base_path.exists():
            return base_path

        stem = base_path.stem
        suffix = base_path.suffix
        parent = base_path.parent

        counter = 1
        while True:
            new_filename = f"{stem}_{counter:02d}{suffix}"
            new_path = parent / new_filename

            if not new_path.exists():
                return new_path
            counter += 1

    def process_questions(self):
        """
        处理问题并生成答案

        根据运行配置执行完整的问答流程：
        1. 加载问题和元数据
        2. 对每个问题：
           - 构建检索查询
           - 从向量数据库检索相关文档
           - （可选）使用 LLM 重排序
           - （可选）应用父文档检索
           - 使用 LLM 生成答案
        3. 保存答案到文件

        使用 run_config 控制的行为：
            - parent_document_retrieval: 返回整个父文档还是单独块
            - llm_reranking: 是否使用 LLM 重排序
            - llm_reranking_sample_size: 重排序时考虑的文档数
            - top_n_retrieval: 最终传递给 LLM 的文档数
            - parallel_requests: 并行 API 请求数
            - api_provider: 使用的 API 提供商
            - answering_model: 生成答案的模型
            - full_context: 是否使用全文本而非检索

        输出：answers{suffix}.json 或 answers{suffix}_01.json 等
        """
        processor = QuestionsProcessor(
            vector_db_dir=self.paths.vector_db_dir,
            documents_dir=self.paths.documents_dir,
            questions_file_path=self.paths.questions_file_path,
            new_challenge_pipeline=True,
            subset_path=self.paths.subset_path,
            parent_document_retrieval=self.run_config.parent_document_retrieval,
            llm_reranking=self.run_config.llm_reranking,
            llm_reranking_sample_size=self.run_config.llm_reranking_sample_size,
            top_n_retrieval=self.run_config.top_n_retrieval,
            parallel_requests=self.run_config.parallel_requests,
            api_provider=self.run_config.api_provider,
            answering_model=self.run_config.answering_model,
            full_context=self.run_config.full_context
        )

        output_path = self._get_next_available_filename(self.paths.answers_file_path)

        _ = processor.process_all_questions(
            output_path=output_path,
            submission_file=self.run_config.submission_file,
            team_email=self.run_config.team_email,
            submission_name=self.run_config.submission_name,
            pipeline_details=self.run_config.pipeline_details
        )
        print(f"Answers saved to {output_path}")


# ============================================================================
# 预定义配置
# ============================================================================

"""
预定义配置说明

本模块提供了一系列预定义的 RunConfig 配置，适用于不同场景和需求。

配置命名约定：
- base: 基础配置，功能最少
- pdr (Parent Document Retrieval): 启用父文档检索
- max: 完整功能配置
- max_nst (No Serialized Tables): 完整功能但不使用序列化表格
- max_st (Serialized Tables): 完整功能且使用序列化表格
- ibm: 使用 IBM API（仅竞赛期间可用）
- gemini: 使用 Google Gemini API
- fc (Full Context): 使用全文本而非检索
- bc (Big Context): 增加上下文窗口大小

性能特点：
- 最佳性能: max_nst_o3m（o3-mini + 父文档检索 + 重排序）
- 快速测试: base
- 免费替代: gemini_flash
- 竞赛专用: ibm_llama70b, ibm_llama8b
"""

# 预处理配置（用于 process-reports 命令）
preprocess_configs = {
    "ser_tab": RunConfig(use_serialized_tables=True),      # 使用序列化表格
    "no_ser_tab": RunConfig(use_serialized_tables=False)   # 不使用序列化表格
}

# 基础配置 - 功能最少，适用于快速测试
base_config = RunConfig(
    parallel_requests=10,
    submission_name="Ilia Ris v.0",
    pipeline_details="Custom pdf parsing + vDB + Router + SO CoT; llm = GPT-4o-mini",
    config_suffix="_base"
)

# 父文档检索配置 - 启用父文档检索，提高上下文完整性
parent_document_retrieval_config = RunConfig(
    parent_document_retrieval=True,
    parallel_requests=20,
    submission_name="Ilia Ris v.1",
    pipeline_details="Custom pdf parsing + vDB + Router + Parent Document Retrieval + SO CoT; llm = GPT-4o",
    answering_model="gpt-4o-2024-08-06",
    config_suffix="_pdr"
)

# 最大配置 - 完整功能（序列化表格 + 父文档检索 + 重排序）
max_config = RunConfig(
    use_serialized_tables=True,
    parent_document_retrieval=True,
    llm_reranking=True,
    parallel_requests=20,
    submission_name="Ilia Ris v.2",
    pipeline_details="Custom pdf parsing + table serialization + vDB + Router + Parent Document Retrieval + reranking + SO CoT; llm = GPT-4o",
    answering_model="gpt-4o-2024-08-06",
    config_suffix="_max"
)

# 最大配置（无序列化表格）- 完整功能但不使用序列化表格
max_no_ser_tab_config = RunConfig(
    use_serialized_tables=False,
    parent_document_retrieval=True,
    llm_reranking=True,
    parallel_requests=20,
    submission_name="Ilia Ris v.3",
    pipeline_details="Custom pdf parsing + vDB + Router + Parent Document Retrieval + reranking + SO CoT; llm = GPT-4o",
    answering_model="gpt-4o-2024-08-06",
    config_suffix="_max_no_ser_tab"
)

# 最佳配置 - 使用 o3-mini，性能最佳
# 此配置在竞赛中取得了最好成绩
max_nst_o3m_config = RunConfig(
    use_serialized_tables=False,
    parent_document_retrieval=True,
    llm_reranking=True,
    parallel_requests=25,
    submission_name="Ilia Ris v.4",
    pipeline_details="Custom pdf parsing + vDB + Router + Parent Document Retrieval + reranking + SO CoT; llm = o3-mini",
    answering_model="o3-mini-2025-01-31",
    config_suffix="_max_nst_o3m"
)

# 最佳配置（含序列化表格）- 使用 o3-mini + 序列化表格
max_st_o3m_config = RunConfig(
    use_serialized_tables=True,
    parent_document_retrieval=True,
    llm_reranking=True,
    parallel_requests=25,
    submission_name="Ilia Ris v.5",
    pipeline_details="Custom pdf parsing + tables serialization + Router + vDB + Parent Document Retrieval + reranking + SO CoT; llm = o3-mini",
    answering_model="o3-mini-2025-01-31",
    config_suffix="_max_st_o3m"
)

# IBM LLaMA 70B 配置 - 使用 IBM WatsonX API（仅竞赛期间可用）
ibm_llama70b_config = RunConfig(
    use_serialized_tables=False,
    parent_document_retrieval=True,
    llm_reranking=False,
    parallel_requests=10,
    submission_name="Ilia Ris v.6",
    pipeline_details="Custom pdf parsing + vDB + Router + Parent Document Retrieval + SO CoT + SO reparser; IBM WatsonX llm = llama-3.3-70b-instruct",
    api_provider="ibm",
    answering_model="meta-llama/llama-3-3-70b-instruct",
    config_suffix="_ibm_llama70b"
)

# IBM LLaMA 8B 配置 - 使用 IBM WatsonX API（仅竞赛期间可用）
ibm_llama8b_config = RunConfig(
    use_serialized_tables=False,
    parent_document_retrieval=True,
    llm_reranking=False,
    parallel_requests=10,
    submission_name="Ilia Ris v.7",
    pipeline_details="Custom pdf parsing + vDB + Router + Parent Document Retrieval + SO CoT + SO reparser; IBM WatsonX llm = llama-3.1-8b-instruct",
    api_provider="ibm",
    answering_model="meta-llama/llama-3-1-8b-instruct",
    config_suffix="_ibm_llama8b"
)

# Gemini Thinking 配置 - 使用全文本 + Gemini Thinking 模型
gemini_thinking_config = RunConfig(
    use_serialized_tables=False,
    parent_document_retrieval=True,
    llm_reranking=False,
    parallel_requests=1,
    full_context=True,
    submission_name="Ilia Ris v.8",
    pipeline_details="Custom pdf parsing + Full Context + Router + SO CoT + SO reparser; llm = gemini-2.0-flash-thinking-exp-01-21",
    api_provider="gemini",
    answering_model="gemini-2.0-flash-thinking-exp-01-21",
    config_suffix="_gemini_thinking_fc"
)

# Gemini Flash 配置 - 使用全文本 + Gemini Flash 模型
gemini_flash_config = RunConfig(
    use_serialized_tables=False,
    parent_document_retrieval=True,
    llm_reranking=False,
    parallel_requests=1,
    full_context=True,
    submission_name="Ilia Ris v.9",
    pipeline_details="Custom pdf parsing + Full Context + Router + SO CoT + SO reparser; llm = gemini-2.0-flash",
    api_provider="gemini",
    answering_model="gemini-2.0-flash",
    config_suffix="_gemini_flash_fc"
)

# 大上下文配置 - 使用 o3-mini，增加上下文窗口
max_nst_o3m_config_big_context = RunConfig(
    use_serialized_tables=False,
    parent_document_retrieval=True,
    llm_reranking=True,
    parallel_requests=5,
    llm_reranking_sample_size=36,
    top_n_retrieval=14,
    submission_name="Ilia Ris v.10",
    pipeline_details="Custom pdf parsing + vDB + Router + Parent Document Retrieval + reranking + SO CoT; llm = o3-mini; top_n = 14; topn for rerank = 36",
    answering_model="o3-mini-2025-01-31",
    config_suffix="_max_nst_o3m_bc"
)

# IBM 大上下文配置 - 使用 IBM API，增加上下文窗口
ibm_llama70b_config_big_context = RunConfig(
    use_serialized_tables=False,
    parent_document_retrieval=True,
    llm_reranking=True,
    parallel_requests=5,
    llm_reranking_sample_size=36,
    top_n_retrieval=14,
    submission_name="Ilia Ris v.11",
    pipeline_details="Custom pdf parsing + vDB + Router + Parent Document Retrieval + reranking + SO CoT; llm = llama-3.3-70b-instruct; top_n = 14; topn for rerank = 36",
    api_provider="ibm",
    answering_model="meta-llama/llama-3-3-70b-instruct",
    config_suffix="_ibm_llama70b_bc"
)

# Gemini 大上下文配置 - 使用 Gemini API，增加上下文窗口
gemini_thinking_config_big_context = RunConfig(
    use_serialized_tables=False,
    parent_document_retrieval=True,
    parallel_requests=1,
    top_n_retrieval=30,
    submission_name="Ilia Ris v.12",
    pipeline_details="Custom pdf parsing + vDB + Router + Parent Document Retrieval + SO CoT; llm = gemini-2.0-flash-thinking-exp-01-21; top_n = 30;",
    api_provider="gemini",
    answering_model="gemini-2.0-flash-thinking-exp-01-21",
    config_suffix="_gemini_thinking_bc"
)

# 配置字典 - 所有可用配置的集合
configs = {
    "base": base_config,
    "pdr": parent_document_retrieval_config,
    "max": max_config,
    "max_no_ser_tab": max_no_ser_tab_config,
    "max_nst_o3m": max_nst_o3m_config,  # 最佳配置
    "max_st_o3m": max_st_o3m_config,
    "ibm_llama70b": ibm_llama70b_config,  # 仅竞赛期间可用
    "ibm_llama8b": ibm_llama8b_config,  # 仅竞赛期间可用
    "gemini_thinking": gemini_thinking_config
}


# ============================================================================
# 主程序入口
# ============================================================================

"""
直接运行此文件的方式

使用方法：
    python src/pipeline.py

在下方取消注释要执行的方法即可。

注意：
- 需要从数据集目录运行 main.py，或在此处设置正确的 root_path
- 方法执行顺序很重要：先解析，再序列化（如需要），再处理，最后问答
- 可以修改 run_config 来尝试不同配置
"""

if __name__ == "__main__":
    root_path = here() / "data" / "test_set"
    pipeline = Pipeline(root_path, run_config=max_nst_o3m_config)

    # 方法 1: 顺序解析 PDF 报告
    # 将 PDF 解析为 JSON 格式，保存在 debug_data/01_parsed_reports/
    # 同时保存 Docling 原始输出（含大量元数据）在 debug_data/01_parsed_reports_debug/
    # pipeline.parse_pdf_reports_sequential()

    # 方法 2: 并行解析 PDF 报告（推荐）
    # 使用多进程并行解析，显著提高速度
    # pipeline.parse_pdf_reports_parallel(chunk_size=2, max_workers=10)

    # 方法 3: 序列化表格（仅在配置需要时使用）
    # 使用 LLM 为表格生成自然语言描述
    # 修改 debug_data/01_parsed_reports/ 中的 JSON，添加 "serialized_table" 字段
    # pipeline.serialize_tables(max_workers=5)

    # 方法 4: 合并报告
    # 将 debug_data/01_parsed_reports/ 中的复杂 JSON 转换为简单的页面列表
    # 输出到 debug_data/02_merged_reports/
    # pipeline.merge_reports()

    # 方法 5: 导出 Markdown
    # 将报告导出为纯 Markdown 格式，仅用于审查或全文本搜索配置
    # 输出到 debug_data/03_reports_markdown/
    # pipeline.export_reports_to_markdown()

    # 方法 6: 分块报告
    # 将报告分割为小块，用于向量化
    # 输出到 databases/chunked_reports/
    # pipeline.chunk_reports()

    # 方法 7: 创建向量数据库
    # 从分块报告创建 FAISS 向量数据库
    # 输出到 databases/vector_dbs/
    # pipeline.create_vector_dbs()

    # 方法 8: 处理问题并生成答案
    # 根据运行配置执行完整的问答流程
    # 输出到 answers.json（或 answers_01.json 等避免覆盖）
    # pipeline.process_questions()
