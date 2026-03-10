"""
PDF 解析模块

本模块负责使用 Docling 库解析公司年度报告 PDF 文件，是 RAG 管道的第一步。

主要功能：
1. 从 PDF 文件中提取文本、表格和图片内容
2. 支持并行处理多个 PDF 文件以提高效率
3. 将解析结果组织为结构化 JSON 格式

主要类：
- PDFParser: 执行 PDF 文档的解析和转换
- JsonReportProcessor: 将解析结果组装为结构化的 JSON 报告

依赖：
- Docling: IBM 开源的 PDF 解析库
- EasyOCR: 用于光学字符识别
- TableFormer: 用于表格结构识别
"""

import os
import time
import logging
import re
import json
from tabulate import tabulate
from pathlib import Path
from typing import Iterable, List

# Docling 后端选择：使用 Docling Parse V2 后端进行 PDF 解析
# from docling.backend.docling_parse_backend import DoclingParseDocumentBackend
from docling.backend.docling_parse_v2_backend import DoclingParseV2DocumentBackend
# from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
from docling.datamodel.base_models import ConversionStatus
from docling.datamodel.document import ConversionResult

# 获取模块日志记录器
_log = logging.getLogger(__name__)


def _process_chunk(pdf_paths, pdf_backend, output_dir, num_threads, metadata_lookup, debug_data_path):
    """
    并行处理的辅助函数：在单独的进程中处理一批 PDF 文件

    此函数设计用于多进程环境，每个进程会创建自己的 PDFParser 实例，
    避免共享状态导致的线程安全问题。

    Args:
        pdf_paths: 需要处理的 PDF 文件路径列表
        pdf_backend: Docling PDF 解析后端类型
        output_dir: 输出目录路径
        num_threads: 每个进程使用的线程数
        metadata_lookup: CSV 元数据查找字典（sha1 -> 公司信息）
        debug_data_path: 调试数据输出路径

    Returns:
        str: 处理结果消息
    """
    # 为当前进程创建新的解析器实例（避免多进程共享状态问题）
    parser = PDFParser(
        pdf_backend=pdf_backend,
        output_dir=output_dir,
        num_threads=num_threads,
        csv_metadata_path=None  # 元数据通过参数直接传入
    )
    parser.metadata_lookup = metadata_lookup
    parser.debug_data_path = debug_data_path
    parser.parse_and_export(pdf_paths)
    return f"Processed {len(pdf_paths)} PDFs."


class PDFParser:
    """
    PDF 解析器类

    负责将 PDF 文档转换为结构化的 JSON 格式，支持：
    - OCR 光学字符识别（处理扫描版 PDF）
    - 表格结构提取
    - 并行批处理
    """

    def __init__(
        self,
        pdf_backend=DoclingParseV2DocumentBackend,
        output_dir: Path = Path("./parsed_pdfs"),
        num_threads: int = None,
        csv_metadata_path: Path = None,
    ):
        """
        初始化 PDF 解析器

        Args:
            pdf_backend: Docling PDF 解析后端（默认使用 DoclingParseV2DocumentBackend）
            output_dir: 解析结果输出目录
            num_threads: OCR 并行线程数（None 表示使用默认值）
            csv_metadata_path: CSV 元数据文件路径（包含 sha1 和公司名称的映射）
        """
        self.pdf_backend = pdf_backend
        self.output_dir = output_dir
        # 创建 Docling 文档转换器
        self.doc_converter = self._create_document_converter()
        self.num_threads = num_threads
        # 元数据查找表：sha1 -> {company_name: ...}
        self.metadata_lookup = {}
        self.debug_data_path = None

        # 如果提供了 CSV 元数据文件，解析并加载元数据
        if csv_metadata_path is not None:
            self.metadata_lookup = self._parse_csv_metadata(csv_metadata_path)

        # 设置 OpenMP 线程数（用于优化 OCR 性能）
        if self.num_threads is not None:
            os.environ["OMP_NUM_THREADS"] = str(self.num_threads)

    @staticmethod
    def _parse_csv_metadata(csv_path: Path) -> dict:
        """
        解析 CSV 元数据文件，创建 sha1 到公司信息的查找字典

        CSV 文件格式：
        - sha1,name（或 company_name）
        - 每行代表一个 PDF 文件的元数据

        Args:
            csv_path: CSV 文件路径

        Returns:
            dict: 以 sha1 为键，公司信息为值的字典
        """
        import csv
        metadata_lookup = {}

        with open(csv_path, 'r', encoding='utf-8') as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                # 兼容旧格式（name）和新格式（company_name）的列名
                company_name = row.get('company_name', row.get('name', '')).strip('"')
                metadata_lookup[row['sha1']] = {
                    'company_name': company_name
                }
        return metadata_lookup

    def _create_document_converter(self) -> "DocumentConverter": # type: ignore
        """
        创建并配置 Docling DocumentConverter

        配置包括：
        - OCR 选项：使用 EasyOCR 进行英文识别
        - 表格结构选项：使用 TableFormer 进行高精度表格提取
        - 单元格匹配：启用表格单元格对齐

        Returns:
            DocumentConverter: 配置好的文档转换器
        """
        from docling.document_converter import DocumentConverter, FormatOption
        from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode, EasyOcrOptions
        from docling.datamodel.base_models import InputFormat
        from docling.pipeline.standard_pdf_pipeline import StandardPdfPipeline

        # 配置 PDF 解析管道选项
        pipeline_options = PdfPipelineOptions()
        # 启用 OCR（光学字符识别），用于处理扫描版 PDF
        pipeline_options.do_ocr = True
        # EasyOCR 配置：英文识别，非全页 OCR（只识别需要的区域）
        ocr_options = EasyOcrOptions(lang=['en'], force_full_page_ocr=False)
        pipeline_options.ocr_options = ocr_options
        # 启用表格结构识别
        pipeline_options.do_table_structure = True
        # 启用单元格匹配（对齐表格单元格边界）
        pipeline_options.table_structure_options.do_cell_matching = True
        # 使用 ACCURATE 模式（高精度模式，速度较慢但更准确）
        pipeline_options.table_structure_options.mode = TableFormerMode.ACCURATE

        # 配置 PDF 格式选项
        format_options = {
            InputFormat.PDF: FormatOption(
                pipeline_cls=StandardPdfPipeline,
                pipeline_options=pipeline_options,
                backend=self.pdf_backend
            )
        }

        return DocumentConverter(format_options=format_options)

    def convert_documents(self, input_doc_paths: List[Path]) -> Iterable[ConversionResult]:
        """
        将 PDF 文档转换为 Docling 内部格式

        Args:
            input_doc_paths: PDF 文件路径列表

        Returns:
            Iterable[ConversionResult]: 转换结果的可迭代对象
        """
        conv_results = self.doc_converter.convert_all(source=input_doc_paths)
        return conv_results

    def process_documents(self, conv_results: Iterable[ConversionResult]):
        """
        处理文档转换结果，保存为 JSON 文件

        Args:
            conv_results: 文档转换结果的可迭代对象

        Returns:
            tuple: (成功数量, 失败数量)
        """
        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        success_count = 0
        failure_count = 0

        for conv_res in conv_results:
            if conv_res.status == ConversionStatus.SUCCESS:
                success_count += 1
                # 创建报告处理器
                processor = JsonReportProcessor(metadata_lookup=self.metadata_lookup, debug_data_path=self.debug_data_path)

                # 导出文档数据并进行页面序列归一化
                data = conv_res.document.export_to_dict()
                normalized_data = self._normalize_page_sequence(data)

                # 组装结构化报告
                processed_report = processor.assemble_report(conv_res, normalized_data)
                doc_filename = conv_res.input.file.stem
                if self.output_dir is not None:
                    # 保存解析结果为 JSON 文件
                    with (self.output_dir / f"{doc_filename}.json").open("w", encoding="utf-8") as fp:
                        json.dump(processed_report, fp, indent=2, ensure_ascii=False)
            else:
                failure_count += 1
                _log.info(f"Document {conv_res.input.file} failed to convert.")

        _log.info(f"Processed {success_count + failure_count} docs, of which {failure_count} failed")
        return success_count, failure_count

    def _normalize_page_sequence(self, data: dict) -> dict:
        """
        归一化页面序列，确保页码是连续的

        Docling 解析结果可能存在页码不连续的情况（例如缺少某些页），
        此方法在缺失位置插入空白页，确保页码从 1 到最大页连续。

        Args:
            data: 原始文档数据字典

        Returns:
            dict: 页码归一化后的文档数据
        """
        if 'content' not in data:
            return data

        # 创建数据副本进行修改
        normalized_data = data.copy()

        # 获取现有页码和最大页数
        existing_pages = {page['page'] for page in data['content']}
        max_page = max(existing_pages)

        # 创建空白页模板
        empty_page_template = {
            "content": [],
            "page_dimensions": {}  # 或其他默认尺寸
        }

        # 创建包含所有页的新内容数组
        new_content = []
        for page_num in range(1, max_page + 1):
            # 查找现有页面或创建空白页
            page_content = next(
                (page for page in data['content'] if page['page'] == page_num),
                {"page": page_num, **empty_page_template}
            )
            new_content.append(page_content)

        normalized_data['content'] = new_content
        return normalized_data

    def parse_and_export(self, input_doc_paths: List[Path] = None, doc_dir: Path = None):
        """
        顺序解析并导出 PDF 文件（单进程模式）

        Args:
            input_doc_paths: PDF 文件路径列表
            doc_dir: PDF 文件所在目录（当 input_doc_paths 为 None 时使用）

        Raises:
            RuntimeError: 当有文档转换失败时抛出异常
        """
        start_time = time.time()
        if input_doc_paths is None and doc_dir is not None:
            input_doc_paths = list(doc_dir.glob("*.pdf"))

        total_docs = len(input_doc_paths)
        _log.info(f"Starting to process {total_docs} documents")

        conv_results = self.convert_documents(input_doc_paths)
        success_count, failure_count = self.process_documents(conv_results=conv_results)
        elapsed_time = time.time() - start_time

        # 如果有失败的文档，抛出异常
        if failure_count > 0:
            error_message = f"Failed converting {failure_count} out of {total_docs} documents."
            failed_docs = "Paths of failed docs:\n" + '\n'.join(str(path) for path in input_doc_paths)
            _log.error(error_message)
            _log.error(failed_docs)
            raise RuntimeError(error_message)

        _log.info(f"{'#'*50}\nCompleted in {elapsed_time:.2f} seconds. Successfully converted {success_count}/{total_docs} documents.\n{'#'*50}")

    def parse_and_export_parallel(
        self,
        input_doc_paths: List[Path] = None,
        doc_dir: Path = None,
        optimal_workers: int = 10,
        chunk_size: int = None
    ):
        """
        使用多进程并行解析 PDF 文件

        并行处理策略：
        1. 将 PDF 文件列表分块（chunks）
        2. 每个工作进程处理一个 chunk
        3. 每个进程创建独立的解析器实例

        Args:
            input_doc_paths: PDF 文件路径列表
            doc_dir: PDF 文件所在目录（当 input_doc_paths 为 None 时使用）
            optimal_workers: 工作进程数量（None 表示使用 CPU 核心数）
            chunk_size: 每个 chunk 包含的文件数量（None 表示自动计算）
        """
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor, as_completed

        # 获取输入文件路径
        if input_doc_paths is None and doc_dir is not None:
            input_doc_paths = list(doc_dir.glob("*.pdf"))

        total_pdfs = len(input_doc_paths)
        _log.info(f"Starting parallel processing of {total_pdfs} documents")

        cpu_count = multiprocessing.cpu_count()

        # 计算最佳工作进程数
        if optimal_workers is None:
            optimal_workers = min(cpu_count, total_pdfs)

        # 计算每个 chunk 的大小（确保至少为 1）
        if chunk_size is None:
            chunk_size = max(1, total_pdfs // optimal_workers)

        # 将文档列表分块
        chunks = [
            input_doc_paths[i : i + chunk_size]
            for i in range(0, total_pdfs, chunk_size)
        ]

        start_time = time.time()
        processed_count = 0

        # 使用 ProcessPoolExecutor 进行并行处理
        with ProcessPoolExecutor(max_workers=optimal_workers) as executor:
            # 提交所有任务
            futures = [
                executor.submit(
                    _process_chunk,
                    chunk,
                    self.pdf_backend,
                    self.output_dir,
                    self.num_threads,
                    self.metadata_lookup,
                    self.debug_data_path
                )
                for chunk in chunks
            ]

            # 等待任务完成并记录结果
            for future in as_completed(futures):
                try:
                    result = future.result()
                    processed_count += int(result.split()[1])  # 从 "Processed X PDFs" 提取数字
                    _log.info(f"{'#'*50}\n{result} ({processed_count}/{total_pdfs} total)\n{'#'*50}")
                except Exception as e:
                    _log.error(f"Error processing chunk: {str(e)}")
                    raise

        elapsed_time = time.time() - start_time
        _log.info(f"Parallel processing completed in {elapsed_time:.2f} seconds.")


class JsonReportProcessor:
    """
    JSON 报告组装器

    负责将 Docling 解析结果组装为结构化的 JSON 格式报告。
    处理包括：
    - 元数据提取（页数、公司名等）
    - 页面内容组装（文本、表格、图片引用）
    - 表格数据转换（markdown、HTML、JSON）
    - 图片数据提取（边界框、嵌入文本）
    """

    def __init__(self, metadata_lookup: dict = None, debug_data_path: Path = None):
        """
        初始化报告处理器

        Args:
            metadata_lookup: CSV 元数据查找字典
            debug_data_path: 调试数据输出路径（用于保存原始解析数据）
        """
        self.metadata_lookup = metadata_lookup or {}
        self.debug_data_path = debug_data_path

    def assemble_report(self, conv_result, normalized_data=None):
        """
        组装完整的 JSON 报告

        Args:
            conv_result: Docling 转换结果对象
            normalized_data: 归一化后的文档数据（可选）

        Returns:
            dict: 包含 metainfo、content、tables、pictures 的完整报告
        """
        # 使用归一化数据或原始转换结果
        data = normalized_data if normalized_data is not None else conv_result.document.export_to_dict()
        assembled_report = {}
        # 组装元数据信息
        assembled_report['metainfo'] = self.assemble_metainfo(data)
        # 组装页面内容
        assembled_report['content'] = self.assemble_content(data)
        # 组装表格数据
        assembled_report['tables'] = self.assemble_tables(conv_result.document.tables, data)
        # 组装图片数据
        assembled_report['pictures'] = self.assemble_pictures(data)
        # 保存调试数据（如果指定了路径）
        self.debug_data(data)
        return assembled_report

    def assemble_metainfo(self, data):
        """
        提取并组装文档元数据

        元数据包括：
        - sha1_name: 文件 SHA1 哈希值（无扩展名）
        - pages_amount: 总页数
        - text_blocks_amount: 文本块数量
        - tables_amount: 表格数量
        - pictures_amount: 图片数量
        - equations_amount: 公式数量
        - footnotes_amount: 脚注数量
        - company_name: 公司名称（来自 CSV 元数据）

        Args:
            data: 文档数据字典

        Returns:
            dict: 元数据字典
        """
        metainfo = {}
        # 从文件名提取 SHA1（去除扩展名）
        sha1_name = data['origin']['filename'].rsplit('.', 1)[0]
        metainfo['sha1_name'] = sha1_name
        metainfo['pages_amount'] = len(data.get('pages', []))
        metainfo['text_blocks_amount'] = len(data.get('texts', []))
        metainfo['tables_amount'] = len(data.get('tables', []))
        metainfo['pictures_amount'] = len(data.get('pictures', []))
        metainfo['equations_amount'] = len(data.get('equations', []))
        # 统计脚注数量（label 为 'footnote' 的文本块）
        metainfo['footnotes_amount'] = len([t for t in data.get('texts', []) if t.get('label') == 'footnote'])

        # 添加 CSV 元数据中的公司名称
        if self.metadata_lookup and sha1_name in self.metadata_lookup:
            csv_meta = self.metadata_lookup[sha1_name]
            metainfo['company_name'] = csv_meta['company_name']

        return metainfo

    def process_table(self, table_data):
        """
        表格处理占位函数（当前未使用）

        Args:
            table_data: 表格数据

        Returns:
            str: 处理后的表格内容
        """
        # 在此处实现表格处理逻辑
        return 'processed_table_content'

    def debug_data(self, data):
        """
        保存原始解析数据用于调试

        Args:
            data: 文档数据字典
        """
        if self.debug_data_path is None:
            return
        doc_name = data['name']
        path = self.debug_data_path / f"{doc_name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def expand_groups(self, body_children, groups):
        """
        展开组引用，将组内子项直接插入到内容列表中

        Docling 数据结构中，body 的 children 可能包含对 groups 的引用（$ref）。
        此方法将这些引用展开为实际的子项，并附加组信息。

        Args:
            body_children: body 内容的子项列表
            groups: 组数据数组

        Returns:
            list: 展开后的子项列表
        """
        expanded_children = []

        for item in body_children:
            if isinstance(item, dict) and '$ref' in item:
                ref = item['$ref']
                ref_type, ref_num = ref.split('/')[-2:]
                ref_num = int(ref_num)

                if ref_type == 'groups':
                    # 处理组引用：展开组的子项
                    group = groups[ref_num]
                    group_id = ref_num
                    group_name = group.get('name', '')
                    group_label = group.get('label', '')

                    # 将组内每个子项复制并附加组信息
                    for child in group['children']:
                        child_copy = child.copy()
                        child_copy['group_id'] = group_id
                        child_copy['group_name'] = group_name
                        child_copy['group_label'] = group_label
                        expanded_children.append(child_copy)
                else:
                    # 非组引用，直接添加
                    expanded_children.append(item)
            else:
                # 非引用项，直接添加
                expanded_children.append(item)

        return expanded_children

    def _process_text_reference(self, ref_num, data):
        """
        处理文本引用，创建内容项

        Args:
            ref_num (int): 文本项的引用编号
            data (dict): 文档数据字典

        Returns:
            dict: 包含文本信息的处理后的内容项
        """
        text_item = data['texts'][ref_num]
        item_type = text_item['label']
        content_item = {
            'text': text_item.get('text', ''),
            'type': item_type,
            'text_id': ref_num
        }

        # 仅当 orig 与 text 不同时添加 orig 字段
        orig_content = text_item.get('orig', '')
        if orig_content != text_item.get('text', ''):
            content_item['orig'] = orig_content

        # 添加额外字段（如果存在）
        if 'enumerated' in text_item:
            content_item['enumerated'] = text_item['enumerated']
        if 'marker' in text_item:
            content_item['marker'] = text_item['marker']

        return content_item

    def assemble_content(self, data):
        """
        组装页面内容

        将 Docling 的引用式数据结构转换为按页码组织的直观结构。

        数据结构转换示意：
            输入：body.children 包含引用（$ref），如 {"$ref": "#/texts/0"}
            输出：按页码组织的内容列表，每页包含该页的所有文本、表格、图片

            引用格式说明：
            - "#/texts/0" → 引用 data['texts'][0]
            - "#/tables/1" → 引用 data['tables'][1]
            - "#/pictures/2" → 引用 data['pictures'][2]

            可参考: https://docling-project.github.io/docling/concepts/docling_document/

        处理流程：
        1. 展开 body 的 children 中的组引用（将组内子项展开到内容列表）
        2. 遍历所有内容项，解析 $ref 引用
        3. 从 prov（provenance）字段获取页码，将内容分配到对应页面
        4. 按页码排序返回列表

        Args:
            data: Docling 导出的文档数据字典，包含以下结构：
                - texts: 文本块数组
                - tables: 表格数组
                - pictures: 图片数组
                - groups: 组数组（可选）
                - body: {children: [引用列表]}

        Returns:
            list: 按页码排序的页面内容列表，每个元素结构为：
                [
                    {
                        'page': 1,
                        'page_dimensions': {'l': x, 't': y, 'r': z, 'b': w},
                        'content': [
                            {'text': '...', 'type': 'title', 'text_id': 0},
                            {'type': 'table', 'table_id': 0},
                            ...
                        ]
                    },
                    ...
                ]
        """
        # 使用字典存储页面，键为页码，值为页面数据
        # 便于快速查找和更新指定页面
        pages = {}

        # ========== 步骤1：获取并展开 body 的 children ==========
        # body.children 包含文档内容的顺序引用列表
        body_children = data['body']['children']

        # 获取组数据（某些内容可能被组织在组中，如章节）
        groups = data.get('groups', [])

        # 展开组引用：将组内的子项提取出来，插入到内容列表中
        # 这样可以统一处理所有内容项，无需单独处理组结构
        expanded_body_children = self.expand_groups(body_children, groups)

        # ========== 步骤2：遍历所有内容项，按类型处理 ==========
        for item in expanded_body_children:
            # 只处理包含 $ref 引用的字典项
            # 引用格式：{"$ref": "#/texts/0"} 或 {"$ref": "#/tables/1"} 等
            if isinstance(item, dict) and '$ref' in item:
                ref = item['$ref']

                # 解析引用：从 "#/texts/0" 提取类型和索引
                # split('/') 结果：['', '#', 'texts', '0']
                # 取倒数第2个元素得到类型（texts/tables/pictures）
                # 取倒数第1个元素得到索引（转换为整数）
                ref_type, ref_num = ref.split('/')[-2:]
                ref_num = int(ref_num)

                # ========== 处理文本引用 ==========
                if ref_type == 'texts':
                    # 从 texts 数组中获取实际的文本数据
                    text_item = data['texts'][ref_num]

                    # 调用辅助方法处理文本引用，提取文本内容和元数据
                    content_item = self._process_text_reference(ref_num, data)

                    # 如果该文本属于某个组（expand_groups 时添加的），附加组信息
                    # 组信息可以用于识别文本所属的章节或结构
                    if 'group_id' in item:
                        content_item['group_id'] = item['group_id']
                        content_item['group_name'] = item['group_name']
                        content_item['group_label'] = item['group_label']

                    # 从 prov（provenance，出处）字段获取页码
                    # prov 数组记录了该内容在文档中的位置信息
                    # prov[0]['page_no'] 是该内容所在的页码
                    if 'prov' in text_item and text_item['prov']:
                        page_num = text_item['prov'][0]['page_no']

                        # 初始化页面（如果该页还未创建）
                        if page_num not in pages:
                            pages[page_num] = {
                                'page': page_num,
                                'content': [],  # 该页的内容项列表
                                # 从第一个内容项获取页面尺寸（边界框）
                                'page_dimensions': text_item['prov'][0].get('bbox', {})
                            }

                        # 将内容项添加到对应页面的 content 列表中
                        pages[page_num]['content'].append(content_item)

                # ========== 处理表格引用 ==========
                elif ref_type == 'tables':
                    # 从 tables 数组中获取实际的表格数据
                    table_item = data['tables'][ref_num]

                    # 表格在页面内容中只存储引用，具体数据在 assemble_tables 中处理
                    content_item = {
                        'type': 'table',
                        'table_id': ref_num
                    }

                    # 同样从 prov 获取页码
                    if 'prov' in table_item and table_item['prov']:
                        page_num = table_item['prov'][0]['page_no']

                        # 初始化页面（如果不存在）
                        if page_num not in pages:
                            pages[page_num] = {
                                'page': page_num,
                                'content': [],
                                'page_dimensions': table_item['prov'][0].get('bbox', {})
                            }

                        # 将表格引用添加到页面内容
                        pages[page_num]['content'].append(content_item)

                # ========== 处理图片引用 ==========
                elif ref_type == 'pictures':
                    # 从 pictures 数组中获取实际的图片数据
                    picture_item = data['pictures'][ref_num]

                    # 图片在页面内容中只存储引用，具体数据在 assemble_pictures 中处理
                    content_item = {
                        'type': 'picture',
                        'picture_id': ref_num
                    }

                    # 从 prov 获取页码
                    if 'prov' in picture_item and picture_item['prov']:
                        page_num = picture_item['prov'][0]['page_no']

                        # 初始化页面（如果不存在）
                        if page_num not in pages:
                            pages[page_num] = {
                                'page': page_num,
                                'content': [],
                                'page_dimensions': picture_item['prov'][0].get('bbox', {})
                            }

                        # 将图片引用添加到页面内容
                        pages[page_num]['content'].append(content_item)

        # ========== 步骤3：按页码排序，转换为列表 ==========
        # pages 字典的键是无序的，需要按页码排序后转换为列表
        # sorted(pages.keys()) 返回排序后的页码列表，如 [1, 2, 3, 5]
        # 然后按页码顺序构建最终的页面列表
        sorted_pages = [pages[page_num] for page_num in sorted(pages.keys())]
        return sorted_pages

    def assemble_tables(self, tables, data):
        """
        组装表格数据

        为每个表格提取：
        - 表格 ID、页码、边界框
        - 行数、列数
        - Markdown 格式
        - HTML 格式
        - 原始 JSON 数据

        Args:
            tables: Docling 表格对象列表
            data: 文档数据字典

        Returns:
            list: 表格数据对象列表
        """
        assembled_tables = []
        for i, table in enumerate(tables):
            # 获取表格的 JSON 表示
            table_json_obj = table.model_dump()
            # 转换为 Markdown 格式
            table_md = self._table_to_md(table_json_obj)
            # 转换为 HTML 格式
            table_html = table.export_to_html()

            table_data = data['tables'][i]
            table_page_num = table_data['prov'][0]['page_no']
            # 提取边界框坐标（左、上、右、下）
            table_bbox = table_data['prov'][0]['bbox']
            table_bbox = [
                table_bbox['l'],
                table_bbox['t'],
                table_bbox['r'],
                table_bbox['b']
            ]

            # 获取行数和列数
            nrows = table_data['data']['num_rows']
            ncols = table_data['data']['num_cols']

            # 从 self_ref 提取表格 ID
            ref_num = table_data['self_ref'].split('/')[-1]
            ref_num = int(ref_num)

            table_obj = {
                'table_id': ref_num,
                'page': table_page_num,
                'bbox': table_bbox,
                '#-rows': nrows,
                '#-cols': ncols,
                'markdown': table_md,
                'html': table_html,
                'json': table_json_obj
            }
            assembled_tables.append(table_obj)
        return assembled_tables

    def _table_to_md(self, table):
        """
        将表格网格数据转换为 Markdown 格式

        Args:
            table: 包含表格数据的字典（data.grid 数组）

        Returns:
            str: Markdown 格式的表格字符串
        """
        # 从网格单元格提取文本
        table_data = []
        for row in table['data']['grid']:
            table_row = [cell['text'] for cell in row]
            table_data.append(table_row)

        # 检查是否有表头（第一行作为表头）
        if len(table_data) > 1 and len(table_data[0]) > 0:
            try:
                md_table = tabulate(
                    table_data[1:], headers=table_data[0], tablefmt="github"
                )
            except ValueError:
                # 禁用数字解析以处理混合内容
                md_table = tabulate(
                    table_data[1:],
                    headers=table_data[0],
                    tablefmt="github",
                    disable_numparse=True,
                )
        else:
            # 无表头，直接格式化
            md_table = tabulate(table_data, tablefmt="github")

        return md_table

    def assemble_pictures(self, data):
        """
        组装图片数据

        为每个图片提取：
        - 图片 ID、页码、边界框
        - 子内容（如标题、说明等嵌入文本）

        Args:
            data: 文档数据字典

        Returns:
            list: 图片数据对象列表
        """
        assembled_pictures = []
        for i, picture in enumerate(data['pictures']):
            # 处理图片块的子内容（标题等）
            children_list = self._process_picture_block(picture, data)

            # 从 self_ref 提取图片 ID
            ref_num = picture['self_ref'].split('/')[-1]
            ref_num = int(ref_num)

            picture_page_num = picture['prov'][0]['page_no']
            # 提取边界框坐标（左、上、右、下）
            picture_bbox = picture['prov'][0]['bbox']
            picture_bbox = [
                picture_bbox['l'],
                picture_bbox['t'],
                picture_bbox['r'],
                picture_bbox['b']
            ]

            picture_obj = {
                'picture_id': ref_num,
                'page': picture_page_num,
                'bbox': picture_bbox,
                'children': children_list,
            }
            assembled_pictures.append(picture_obj)
        return assembled_pictures

    def _process_picture_block(self, picture, data):
        """
        处理图片块的子内容

        图片块可能包含嵌入的文本（如图片标题、说明等），
        这些文本作为 texts 类型的引用存储在 children 中。

        Args:
            picture: 图片数据对象
            data: 文档数据字典

        Returns:
            list: 图片块内的文本内容列表
        """
        children_list = []

        for item in picture['children']:
            if isinstance(item, dict) and '$ref' in item:
                ref = item['$ref']
                ref_type, ref_num = ref.split('/')[-2:]
                ref_num = int(ref_num)

                if ref_type == 'texts':
                    # 处理图片内的文本引用（标题、说明等）
                    content_item = self._process_text_reference(ref_num, data)

                    children_list.append(content_item)

        return children_list
