"""
文本分割模块 (Text Splitter Module)

本模块在 RAG (检索增强生成) 管道中负责将解析后的报告分割成较小的文本块 (chunks)，
以便于向量数据库的存储和检索。

为什么需要文本分割？
-------------------
1. 向量数据库的效率：将长文档分割成小块可以提高检索速度和准确性
2. 上下文窗口限制：LLM 的上下文窗口有限，需要控制传入的文本长度
3. 精确匹配：小块文本可以更精确地匹配用户查询

两种类型的文本块：
-----------------
1. content (内容块)：使用 RecursiveCharacterTextSplitter 分割的页面文本
2. serialized_table (序列化表格块)：预序列化的表格信息块（可选）

调用关系：
- 被 src/pipeline.py 中的 create_vector_dbs() 调用
- 输出到 databases/chunked_reports/ 目录
- 后续被 src/ingestion.py 用于创建向量数据库
"""

import json
import tiktoken
from pathlib import Path
from typing import List, Dict, Optional
from langchain.text_splitter import RecursiveCharacterTextSplitter


class TextSplitter:
    """
    文本分割器类 (Text Splitter Class)

    负责将解析后的年度报告分割成适合向量化和检索的文本块。

    分割策略：
    ---------
    1. 使用基于 Token 的分割（而非字符）确保更准确的语言模型处理
    2. 默认块大小：300 tokens
    3. 默认重叠：50 tokens（确保检索时有足够的上下文）

    输出格式：
    ---------
    每个 chunk 包含以下元数据：
    - id: 块的唯一标识符
    - type: 'content' 或 'serialized_table'
    - page: 来源页码
    - text: 块的文本内容
    - length_tokens: Token 数量
    """

    def _get_serialized_tables_by_page(self, tables: List[Dict]) -> Dict[int, List[Dict]]:
        """
        按页码分组序列化表格 (Group serialized tables by page number)

        从表格列表中提取已序列化的表格，并按页码进行分组。

        处理逻辑：
        ---------
        1. 遍历所有表格，跳过未序列化的表格
        2. 提取序列化表格的 information_blocks 并拼接成文本
        3. 按 page 字段分组到字典中

        Args:
            tables: 表格列表，每个表格包含 'page', 'serialized', 'table_id' 等字段

        Returns:
            Dict[int, List[Dict]]: 键为页码，值为该页的序列化表格列表
                每个表格包含：
                - page: 页码
                - text: 拼接后的序列化文本
                - table_id: 表格标识符
                - length_tokens: 文本的 Token 数量

        Example:
            >>> tables = [
            ...     {'page': 1, 'table_id': 't1', 'serialized': {'information_blocks': [...]}}
            ... ]
            >>> result = self._get_serialized_tables_by_page(tables)
            >>> # result = {1: [{'page': 1, 'text': '...', 'table_id': 't1', 'length_tokens': 100}]}
        """
        tables_by_page = {}

        # 遍历所有表格
        for table in tables:
            # 跳过未序列化的表格
            if 'serialized' not in table:
                continue

            # 获取表格所在页码
            page = table['page']

            # 初始化该页的表格列表
            if page not in tables_by_page:
                tables_by_page[page] = []

            # 提取序列化表格的信息块并拼接成文本
            # information_blocks 包含多个独立的信息单元
            table_text = "\n".join(
                block["information_block"]
                for block in table["serialized"]["information_blocks"]
            )

            # 构建序列化表格的字典结构
            tables_by_page[page].append({
                "page": page,                    # 来源页码
                "text": table_text,              # 拼接后的文本
                "table_id": table["table_id"],   # 表格唯一标识
                "length_tokens": self.count_tokens(table_text)  # Token 计数
            })

        return tables_by_page

    def _split_report(self, file_content: Dict[str, any], serialized_tables_report_path: Optional[Path] = None) -> Dict[str, any]:
        """
        分割整个报告 (Split entire report into chunks)

        这是报告分割的主要编排方法，负责处理单个报告文件的所有内容。

        处理流程：
        ---------
        1. [可选] 加载序列化表格（如果提供了 serialized_tables_report_path）
        2. 遍历报告的每一页
        3. 对每页调用 _split_page() 获取内容块
        4. [可选] 如果该页有序列化表格，添加表格块
        5. 将所有块统一编号后添加到 chunks 列表

        Args:
            file_content: 解析后的报告内容，包含 'content' -> 'pages'
            serialized_tables_report_path: 可选，序列化表格文件路径

        Returns:
            更新后的 file_content，在 'content' 下添加 'chunks' 字段

        Note:
            - content 块来自页面文本分割
            - serialized_table 块来自 LLM 序列化的表格
            - 两者使用统一的 chunk_id 进行编号
        """
        chunks = []
        chunk_id = 0

        # 步骤 1: [可选] 加载序列化表格
        tables_by_page = {}
        if serialized_tables_report_path is not None:
            with open(serialized_tables_report_path, 'r', encoding='utf-8') as f:
                parsed_report = json.load(f)
            # 按页码分组表格，方便后续快速查找
            tables_by_page = self._get_serialized_tables_by_page(parsed_report.get('tables', []))

        # 步骤 2: 遍历报告的所有页面
        for page in file_content['content']['pages']:
            # 步骤 3: 分割页面文本为内容块
            page_chunks = self._split_page(page)

            # 为每个内容块添加元数据并添加到结果列表
            for chunk in page_chunks:
                chunk['id'] = chunk_id          # 分配唯一 ID
                chunk['type'] = 'content'       # 标记为内容块
                chunk_id += 1
                chunks.append(chunk)

            # 步骤 4: [可选] 如果该页有序列化表格，添加表格块
            if tables_by_page and page['page'] in tables_by_page:
                for table in tables_by_page[page['page']]:
                    table['id'] = chunk_id               # 分配唯一 ID
                    table['type'] = 'serialized_table'   # 标记为序列化表格块
                    chunk_id += 1
                    chunks.append(table)

        # 步骤 5: 将所有块添加到报告内容中
        file_content['content']['chunks'] = chunks
        return file_content

    def count_tokens(self, string: str, encoding_name="o200k_base"):
        """
        统计文本的 Token 数量 (Count tokens in a string)

        使用 tiktoken 库统计文本的 Token 数量。
        Token 是 LLM 处理文本的基本单位，比字符更准确地反映实际处理成本。

        Args:
            string: 要统计的文本
            encoding_name: Token 编码器名称，默认 "o200k_base" (GPT-4o/GPT-4 的编码)

        Returns:
            int: 文本的 Token 数量

        Note:
            o200k_base 是 OpenAI 最新的编码器，支持多语言文本
        """
        # 获取指定的编码器
        encoding = tiktoken.get_encoding(encoding_name)

        # 将文本编码为 Token 列表
        tokens = encoding.encode(string)
        token_count = len(tokens)

        return token_count

    def _split_page(self, page: Dict[str, any], chunk_size: int = 300, chunk_overlap: int = 50) -> List[Dict[str, any]]:
        """
        分割单页文本 (Split page text into chunks)

        使用 LangChain 的 RecursiveCharacterTextSplitter 将页面文本分割成重叠的块。

        为什么使用递归分割器？
        --------------------
        1. 尝试按段落分割 → 保留语义完整性
        2. 如果段落太长，按句子分割 → 保留句子完整性
        3. 如果句子太长，按字符分割 → 确保不超过 chunk_size

        Args:
            page: 页面字典，包含 'page' (页码) 和 'text' (页面 Markdown 文本)
            chunk_size: 目标块大小（tokens），默认 300
            chunk_overlap: 块之间的重叠大小（tokens），默认 50

        Returns:
            包含元数据的文本块列表，每个块包含：
            - page: 来源页码
            - text: 块的文本内容
            - length_tokens: Token 数量

        Note:
            - 页面文本包含 Markdown 格式的表格
            - 重叠确保检索时有足够的上下文信息
        """
        # 创建基于 TikToken 的递归文本分割器
        # from_tiktoken_encoder 使用 Token 计数而非字符计数
        text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            model_name="gpt-4o",      # 指定模型以确定编码方式
            chunk_size=chunk_size,    # 目标块大小：300 tokens
            chunk_overlap=chunk_overlap  # 重叠大小：50 tokens
        )

        # 执行文本分割
        # split_text 返回字符串列表，每个字符串是一个文本块
        chunks = text_splitter.split_text(page['text'])

        # 为每个文本块添加元数据
        chunks_with_meta = []
        for chunk in chunks:
            chunks_with_meta.append({
                "page": page['page'],              # 记录来源页码
                "length_tokens": self.count_tokens(chunk),  # 计算 Token 数量
                "text": chunk                       # 文本块内容
            })

        return chunks_with_meta

    def split_all_reports(self, all_report_dir: Path, output_dir: Path, serialized_tables_dir: Optional[Path] = None):
        """
        批量分割所有报告 (Process all reports in a directory)

        这是模块的入口方法，负责批量处理目录中的所有报告文件。

        处理流程：
        ---------
        1. 扫描输入目录中的所有 JSON 文件
        2. 对每个文件：
           a. [可选] 查找对应的序列化表格文件
           b. 加载报告内容
           c. 调用 _split_report() 进行分割
           d. 保存分割后的报告到输出目录

        Args:
            all_report_dir: 输入目录，包含解析后的报告 JSON 文件
            output_dir: 输出目录，保存分割后的报告
            serialized_tables_dir: 可选，序列化表格目录（与 all_report_dir 结构相同）

        Note:
            - 如果启用序列化表格但找不到对应文件，会打印警告但不中断处理
            - 输出文件名与输入文件名相同
            - 输出文件的 'content' 下包含 'chunks' 字段

        Example:
            >>> splitter = TextSplitter()
            >>> splitter.split_all_reports(
            ...     Path("debug_data/02_merged_reports"),
            ...     Path("databases/chunked_reports"),
            ...     Path("debug_data/02_merged_reports_ser_tab")
            ... )
        """
        # 获取所有报告文件的路径
        all_report_paths = list(all_report_dir.glob("*.json"))

        # 遍历每个报告文件
        for report_path in all_report_paths:
            # 查找对应的序列化表格文件（如果启用）
            serialized_tables_path = None
            if serialized_tables_dir is not None:
                serialized_tables_path = serialized_tables_dir / report_path.name
                if not serialized_tables_path.exists():
                    print(f"Warning: Could not find serialized tables report for {report_path.name}")

            # 加载原始报告内容
            with open(report_path, 'r', encoding='utf-8') as file:
                report_data = json.load(file)

            # 执行报告分割
            updated_report = self._split_report(report_data, serialized_tables_path)

            # 确保输出目录存在
            output_dir.mkdir(parents=True, exist_ok=True)

            # 保存分割后的报告
            with open(output_dir / report_path.name, 'w', encoding='utf-8') as file:
                json.dump(updated_report, file, indent=2, ensure_ascii=False)

        print(f"Split {len(all_report_paths)} files")
