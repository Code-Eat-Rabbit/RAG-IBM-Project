"""
解析报告合并模块

该模块是 RAG Pipeline 的一部分，负责处理来自 pdf_parsing.py 的 Docling 解析结果，
将其转换为简化的基于页面的结构，并清理文本格式。

输入数据结构 (Docling 解析结果):
{
    "metainfo": {"sha1_name": "...", ...},
    "content": [
        {
            "page": 1,
            "content": [
                {"type": "page_header", "text": "..."},
                {"type": "table", "table_id": "t1", ...},
                ...
            ]
        },
        ...
    ],
    "tables": [
        {"table_id": "t1", "markdown": "...", "serialized": {...}},
        ...
    ]
}

输出数据结构 (简化后):
{
    "metainfo": {...},
    "content": {
        "chunks": None,
        "pages": [
            {"page": 1, "text": "# Header\\n\\nTable content..."},
            {"page": 2, "text": "## Section\\n\\nMore content..."},
            ...
        ]
    }
}

主要功能:
1. 将复杂的 Docling JSON 结构简化为页面列表
2. 清理 Docling 解析产生的文本伪影 (artifacts)
3. 为标题、表格和列表应用格式化规则
4. 可选使用序列化表格 (LLM 生成的表格描述)
5. 导出为 markdown 格式供人工审阅

调用关系:
pipeline.py
    │
    └── PageTextPreparation
            ├── process_reports()      # 合并报告为简化 JSON
            └── export_to_markdown()   # 导出为 markdown 文件

输入: 01_parsed_reports/*.json (来自 pdf_parsing.py)
输出: 02_merged_reports{suffix}/*.json (简化结构)
      03_reports_markdown{suffix}/*.md (人工可读)
"""

import re
from typing import List, Tuple
from pathlib import Path
import json


class PageTextPreparation:
    """
    页面文本准备类

    该类负责清理和格式化来自 Docling PDF 解析的页面块，处理表格、列表和脚注的连续分组。

    主要职责:
    1. 过滤不需要的块类型 (如页脚、图片)
    2. 应用格式化规则 (标题层级、表格/列表分组)
    3. 清理 Docling 解析产生的文本伪影
    4. 可选集成序列化表格 (LLM 生成的表格描述)

    标题层级检测逻辑:
    - 文档前 3 个块中的第一个 page_header → # (H1)
    - 其他 page_header → ## (H2)
    - 如果前 3 个块中没有 page_header，第一个 section_header → # (H1)
    - 其他 section_header → ## (H2)
    - 段落 (paragraph) → ### (H3)

    块分组逻辑:
    - 以冒号结尾的块会与下一个块 (表格/列表) 分组
    - 表格/列表可以带有标题、说明文本和脚注
    """

    def __init__(self, use_serialized_tables: bool = False, serialized_tables_instead_of_markdown: bool = False):
        """
        初始化页面文本准备器

        参数:
            use_serialized_tables: 是否在输出中包含序列化表格 (LLM 生成的表格描述)
            serialized_tables_instead_of_markdown: 是否用序列化文本替换 markdown 表格
                                               (True=仅使用序列化文本, False=组合使用)
        """
        self.use_serialized_tables = use_serialized_tables
        self.serialized_tables_instead_of_markdown = serialized_tables_instead_of_markdown

    def process_reports(
        self,
        reports_dir: Path = None,
        reports_paths: List[Path] = None,
        output_dir: Path = None
    ):
        """
        处理报告目录或指定的报告文件列表

        该方法扫描指定目录或处理给定的文件列表，对每个报告调用 process_report()
        进行处理，并可选择将结果保存到输出目录。

        参数:
            reports_dir: 包含 JSON 报告文件的目录 (与 reports_paths 二选一)
            reports_paths: 要处理的报告文件路径列表 (与 reports_dir 二选一)
            output_dir: 可选的输出目录，如果指定则保存处理后的报告

        返回:
            List[dict]: 处理后的报告列表，每个报告包含 metainfo 和简化的 content

        处理流程:
            1. 如果指定了 reports_dir，扫描目录中所有 .json 文件
            2. 对每个报告文件:
               a. 读取 JSON 数据
               b. 调用 process_report() 处理报告
               c. 构建新的报告结构 (metainfo + 简化的 content)
               d. 如果指定了 output_dir，保存处理后的报告
            3. 返回所有处理后的报告列表
        """
        all_reports = []

        if reports_dir:
            reports_paths = list(reports_dir.glob('*.json'))

        for report_path in reports_paths:
            with open(report_path, 'r', encoding='utf-8') as file:
                report_data = json.load(file)

            full_report_text = self.process_report(report_data)
            report = {"metainfo": report_data['metainfo'], "content": full_report_text}
            all_reports.append(report)

            if output_dir:
                output_dir.mkdir(parents=True, exist_ok=True)
                with open(output_dir / report_path.name, 'w', encoding='utf-8') as file:
                    json.dump(report, file, indent=2, ensure_ascii=False)

        return all_reports

    def process_report(self, report_data):
        """
        处理单个报告，返回处理后的页面列表

        该方法遍历报告的每一页，调用 prepare_page_text() 和 _clean_text()
        来准备和清理页面文本。

        参数:
            report_data: Docling 解析的报告数据，包含 metainfo 和 content

        返回:
            dict: 处理后的报告结构:
                {
                    "chunks": None,  # 保留字段，用于后续 chunking
                    "pages": [     # 简化的页面列表
                        {"page": 1, "text": "清理和格式化后的文本"},
                        ...
                    ]
                }

        副作用:
            如果清理过程中进行了修正，会打印修正信息
        """
        self.report_data = report_data
        processed_pages = []
        total_corrections = 0
        corrections_list = []

        for page_content in self.report_data["content"]:
            page_number = page_content["page"]
            page_text = self.prepare_page_text(page_number)
            cleaned_text, corrections_count, corrections = self._clean_text(page_text)
            total_corrections += corrections_count
            corrections_list.extend(corrections)
            page_data = {
                "page": page_number,
                "text": cleaned_text
            }
            processed_pages.append(page_data)

        if total_corrections > 0:
            print(
                f"Fixed {total_corrections} occurrences in the file "
                f"{self.report_data['metainfo']['sha1_name']}"
            )
            print(corrections_list[:30])

        processed_report = {
            "chunks": None,
            "pages": processed_pages
        }

        return processed_report

    def prepare_page_text(self, page_number):
        """
        准备页面文本的主方法

        该方法是单页文本处理的核心入口，执行以下步骤:
        1. 获取指定页码的页面数据
        2. 过滤掉不需要的块类型 (页脚、图片)
        3. 应用格式化规则 (标题层级、块分组)
        4. 清理首尾空白

        参数:
            page_number: 要处理的页码

        返回:
            str: 格式化后的页面文本，各块用换行符连接

        处理流程:
            页面数据 → 过滤块 → 应用格式化规则 → 清理空白 → 合并文本
        """
        page_data = self._get_page_data(page_number)
        if not page_data or "content" not in page_data:
            return ""

        blocks = page_data["content"]

        filtered_blocks = self._filter_blocks(blocks)
        final_blocks = self._apply_formatting_rules(filtered_blocks)

        if final_blocks:
            final_blocks[0] = final_blocks[0].lstrip()
            final_blocks[-1] = final_blocks[-1].rstrip()

        return "\n".join(final_blocks)

    def _get_page_data(self, page_number):
        """
        根据页码获取页面数据

        遍历报告的所有页面，查找与指定页码匹配的页面数据。

        参数:
            page_number: 要查找的页码

        返回:
            dict: 包含 "page" 和 "content" 的页面字典，如果未找到则返回 None
        """
        all_pages = self.report_data.get("content", [])
        for page in all_pages:
            if page.get("page") == page_number:
                return page
        return None

    def _filter_blocks(self, blocks):
        """
        过滤掉不需要的块类型

        某些 Docling 解析的块类型在后续处理中不需要，会被过滤掉。

        参数:
            blocks: Docling 解析的块列表

        返回:
            list: 过滤后的块列表

        过滤规则:
            - page_footer: 页脚 (通常是页码等重复信息)
            - picture: 图片 (当前不处理图片内容)
        """
        ignored_types = {"page_footer", "picture"}
        filtered_blocks = []
        for block in blocks:
            block_type = block.get("type")
            if block_type in ignored_types:
                continue
            filtered_blocks.append(block)
        return filtered_blocks

    def _clean_text(self, text):
        """
        清理 Docling 解析产生的文本伪影

        Docling PDF 解析器会在文本中插入各种命令标记和特殊格式，
        这些需要被清理以获得干净的文本。

        清理的内容:
        1. 数字/符号命令: /one.pl.tnum → 1, /period.tnum → .
        2. Glyph 标记: glyph<...> → (删除)
        3. 大写命令: /A.cap → A

        参数:
            text: 待清理的文本

        返回:
            tuple: (清理后的文本, 修正数量, 修正详情列表)

        命令映射表:
            zero/one/two... → 0/1/2...
            period/comma/colon → ./,/: (标点符号)
            hyphen/percent/dollar → -/%/$ (符号)
            space/plus/minus/slash → / /+/-// (运算符和空格)
            lparen/rparen → () (括号)
            wedge.1_E → (删除)
        """
        command_mapping = {
            'zero': '0',
            'one': '1',
            'two': '2',
            'three': '3',
            'four': '4',
            'five': '5',
            'six': '6',
            'seven': '7',
            'eight': '8',
            'nine': '9',
            'period': '.',
            'comma': ',',
            'colon': ":",
            'hyphen': "-",
            'percent': '%',
            'dollar': '$',
            'space': ' ',
            'plus': '+',
            'minus': '-',
            'slash': '/',
            'asterisk': '*',
            'lparen': '(',
            'rparen': ')',
            'parenright': ')',
            'parenleft': '(',
            'wedge.1_E': '',
        }

        # 构建正则表达式模式，匹配所有命令
        # 例如: /(one|two|...)(.pl.tnum|.tnum.pl|.pl|.tnum|.case|.sups)
        recognized_commands = "|".join(command_mapping.keys())
        slash_command_pattern = rf"/({recognized_commands})(\.pl\.tnum|\.tnum\.pl|\.pl|\.tnum|\.case|\.sups)"

        # 统计需要修正的伪影数量
        occurrences_amount = len(re.findall(slash_command_pattern, text))
        occurrences_amount += len(re.findall(r'glyph<[^>]*>', text))
        occurrences_amount += len(re.findall(r'/([A-Z])\.cap', text))

        corrections = []

        def replace_command(match):
            """替换命令标记为对应的字符"""
            base_command = match.group(1)
            replacement = command_mapping.get(base_command)
            if replacement is not None:
                corrections.append((match.group(0), replacement))
            return replacement if replacement is not None else match.group(0)

        def replace_glyph(match):
            """删除 glyph 标记"""
            corrections.append((match.group(0), ''))
            return ''

        def replace_cap(match):
            """处理大写命令 /X.cap → X"""
            original = match.group(0)
            replacement = match.group(1)
            corrections.append((original, replacement))
            return replacement

        # 应用所有清理规则
        text = re.sub(slash_command_pattern, replace_command, text)
        text = re.sub(r'glyph<[^>]*>', replace_glyph, text)
        text = re.sub(r'/([A-Z])\.cap', replace_cap, text)

        return text, occurrences_amount, corrections

    def _block_ends_with_colon(self, block):
        """
        检查块文本是否以冒号结尾

        冒号结尾的文本块通常表示后面紧跟表格或列表，需要特殊处理。

        参数:
            block: Docling 解析的块对象

        返回:
            bool: 如果块是以冒号结尾的相关类型则返回 True

        相关块类型:
            - text: 普通文本
            - caption: 标题/说明
            - section_header: 章节标题
            - paragraph: 段落

        示例:
            {"type": "text", "text": "The following table shows:"} → True
            {"type": "text", "text": "Regular text."} → False
        """
        block_type = block.get("type")
        text = block.get("text", "").rstrip()
        if block_type in {"text", "caption", "section_header", "paragraph"}:
            return text.endswith(":")
        return False

    def _apply_formatting_rules(self, blocks):
        """
        应用格式化规则转换块

        这是整个模块最复杂的方法，负责:
        1. 检测标题层级并添加 markdown 标题标记 (#, ##, ###)
        2. 将相关块分组 (表格+标题+脚注, 列表+标题+脚注)
        3. 处理普通文本块

        参数:
            blocks: 过滤后的块列表

        返回:
            list: 格式化后的文本块列表

        标题层级规则:
            - 文档前 3 个块中的第一个 page_header → # (H1)
            - 其他 page_header → ## (H2)
            - 如果前 3 个块中没有 page_header:
              * 第一个 section_header → # (H1)
              * 其他 section_header → ## (H2)
            - 段落 (paragraph) → ### (H3)

        块分组规则:
            - 以冒号结尾的块 + 表格 → 表格组
            - 以冒号结尾的块 + 列表项 → 列表组
            - 表格/列表可以带脚注
            - 表格/列表前可以有说明文本
        """
        # 检查前 3 个块中是否有页眉或章节标题
        page_header_in_first_3 = False
        section_header_in_first_3 = False
        for blk in blocks[:3]:
            if blk["type"] == "page_header":
                page_header_in_first_3 = True
            if blk["type"] == "section_header":
                section_header_in_first_3 = True

        final_blocks = []
        first_section_header_index = 0

        i = 0
        n = len(blocks)

        while i < n:
            block = blocks[i]
            block_type = block.get("type")
            text = block.get("text", "").strip()

            # 处理页眉 (page_header)
            if block_type == "page_header":
                # 前 3 个块中的页眉是 H1 (#)，其他是 H2 (##)
                prefix = "\n# " if i < 3 else "\n## "
                final_blocks.append(f"{prefix}{text}\n")
                i += 1
                continue

            # 处理章节标题 (section_header)
            if block_type == "section_header":
                first_section_header_index += 1
                # 如果是第一个章节标题且在前 3 个块中，且没有页眉，则是 H1
                if (
                    first_section_header_index == 1
                    and i < 3
                    and not page_header_in_first_3
                ):
                    prefix = "\n# "
                else:
                    prefix = "\n## "
                final_blocks.append(f"{prefix}{text}\n")
                i += 1
                continue

            # 处理段落 (paragraph)
            if block_type == "paragraph":
                # 如果段落以冒号结尾且下一个块不是表格或列表，作为 H3
                if self._block_ends_with_colon(block) and i + 1 < n:
                    next_block_type = blocks[i + 1].get("type")
                    if next_block_type not in ("table", "list_item"):
                        final_blocks.append(f"\n### {text}\n")
                        i += 1
                        continue
                else:
                    final_blocks.append(f"\n### {text}\n")
                    i += 1
                    continue

            # 处理表格组 (table + 可选标题 + 可选脚注)
            if block_type == "table" or (
                self._block_ends_with_colon(block)
                and i + 1 < n
                and blocks[i + 1].get("type") == "table"
            ):
                group_blocks = []
                header_for_table = None

                # 检查是否有以冒号结尾的标题块
                if self._block_ends_with_colon(block) and i + 1 < n:
                    header_for_table = block
                    table_block = blocks[i + 1]
                    i += 2
                else:
                    table_block = block
                    i += 1

                # 构建表格组
                if header_for_table:
                    group_blocks.append(header_for_table)
                group_blocks.append(table_block)

                # 检查是否有说明文本 (text + footnote 组合)
                footnote_candidates_start = i
                if i < n:
                    maybe_text_block = blocks[i]
                    if maybe_text_block.get("type") == "text":
                        if (i + 1 < n) and (blocks[i + 1].get("type") == "footnote"):
                            group_blocks.append(maybe_text_block)
                            i += 1

                # 添加所有脚注
                while i < n and blocks[i].get("type") == "footnote":
                    group_blocks.append(blocks[i])
                    i += 1

                # 渲染表格组
                group_text = self._render_table_group(group_blocks)
                final_blocks.append(group_text)
                continue

            # 处理列表组 (list_item + 可选标题 + 可选脚注)
            if block_type == "list_item" or (
                self._block_ends_with_colon(block)
                and i + 1 < n
                and blocks[i + 1].get("type") == "list_item"
            ):
                group_blocks = []

                # 检查是否有以冒号结尾的标题块
                if self._block_ends_with_colon(block) and i + 1 < n:
                    header_for_list = block
                    i += 1
                    group_blocks.append(header_for_list)

                # 添加所有列表项
                while i < n and blocks[i].get("type") == "list_item":
                    group_blocks.append(blocks[i])
                    i += 1

                # 检查是否有说明文本 (text + footnote 组合)
                if i < n and blocks[i].get("type") == "text":
                    if (i + 1 < n) and (blocks[i + 1].get("type") == "footnote"):
                        group_blocks.append(blocks[i])
                        i += 1

                # 添加所有脚注
                while i < n and blocks[i].get("type") == "footnote":
                    group_blocks.append(blocks[i])
                    i += 1

                # 渲染列表组
                group_text = self._render_list_group(group_blocks)
                final_blocks.append(group_text)
                continue

            # 处理普通块 (text, caption, footnote, checkbox, formula)
            if block_type in (
                "text",
                "caption",
                "footnote",
                "checkbox_selected",
                "checkbox_unselected",
                "formula",
            ):
                if not text.strip():
                    i += 1
                    continue
                else:
                    final_blocks.append(f"{text}\n")
                    i += 1
                continue

            # 如果遇到未知的块类型，抛出异常
            raise ValueError(f"Unknown block type: {block_type}")

        return final_blocks

    def _render_table_group(self, group_blocks):
        """
        渲染表格组为文本

        表格组包含:
        - 可选的标题/说明文本 (以冒号结尾)
        - 表格本身
        - 可选的说明文本和脚注

        参数:
            group_blocks: 组成一个表格组的块列表

        返回:
            str: 格式化后的表格组文本

        渲染规则:
            - text/caption/section_header/paragraph → 直接添加文本
            - table → 获取表格内容 (markdown 或序列化)
            - footnote → 添加脚注文本
        """
        chunk = []
        for blk in group_blocks:
            blk_type = blk.get("type")
            blk_text = blk.get("text", "").strip()
            if blk_type in {"text", "caption", "section_header", "paragraph"}:
                chunk.append(f"{blk_text}\n")

            elif blk_type == "table":
                table_id = blk.get("table_id")
                if table_id is None:
                    continue
                table_markdown = self._get_table_by_id(table_id)
                chunk.append(f"{table_markdown}\n")

            elif blk_type == "footnote":
                chunk.append(f"{blk_text}\n")

            elif blk_type == "text":
                chunk.append(f"{blk_text}\n")

            else:
                raise ValueError(f"Unexpected block type in table group: {blk_type}")

        return "\n" + "".join(chunk) + "\n"

    def _render_list_group(self, group_blocks):
        """
        渲染列表组为文本

        列表组包含:
        - 可选的标题/说明文本 (以冒号结尾)
        - 列表项 (一个或多个)
        - 可选的说明文本和脚注
        - 可选的复选框

        参数:
            group_blocks: 组成一个列表组的块列表

        返回:
            str: 格式化后的列表组文本

        渲染规则:
            - text/caption/section_header/paragraph → 直接添加文本
            - list_item → 添加为 "- item"
            - checkbox_selected → 添加为 "[x] item" (已选中)
            - checkbox_unselected → 添加为 "[ ] item" (未选中)
            - footnote → 添加脚注文本
        """
        chunk = []
        for blk in group_blocks:
            blk_type = blk.get("type")
            blk_text = blk.get("text", "").strip()
            if blk_type in {"text", "caption", "section_header", "paragraph"}:
                chunk.append(f"{blk_text}\n")

            elif blk_type == "list_item":
                chunk.append(f"- {blk_text}\n")

            elif blk_type == "footnote":
                chunk.append(f"{blk_text}\n")

            elif blk_type == "checkbox_selected":
                chunk.append(f"[x] {blk_text}\n")

            elif blk_type == "checkbox_unselected":
                chunk.append(f"[ ] {blk_text}\n")

            else:
                chunk.append(f"{blk_text}\n")

        return "\n" + "".join(chunk) + "\n"

    def _get_table_by_id(self, table_id):
        """
        根据表格 ID 获取表格的文本表示

        该方法根据配置返回表格的不同格式:
        - 如果 use_serialized_tables=True，返回序列化表格 (LLM 生成的描述)
        - 否则返回 markdown 格式的表格

        参数:
            table_id: 要查找的表格 ID

        返回:
            str: 表格的文本表示

        异常:
            ValueError: 如果找不到指定 ID 的表格

        序列化表格格式:
            information_blocks 数组，每个元素包含:
            - information_block: LLM 生成的表格实体描述
        """
        for t in self.report_data.get("tables", []):
            if t.get("table_id") == table_id:
                if self.use_serialized_tables:
                    return self._get_serialized_table_text(t, self.serialized_tables_instead_of_markdown)
                return t.get("markdown", "")
        raise ValueError(f"Table with ID={table_id} not found in report_data!")

    def _get_serialized_table_text(self, table, serialized_tables_instead_of_markdown):
        """
        获取序列化表格的文本表示

        序列化表格是由 LLM 生成的表格实体描述，通常比 markdown 表格
        更能准确传达表格的语义信息。

        参数:
            table: 表格对象，包含 markdown 和 serialized 字段
            serialized_tables_instead_of_markdown:
                - True: 仅返回序列化文本
                - False: 返回 markdown + 序列化文本的组合

        返回:
            str: 表格的文本表示

        序列化表格数据结构:
            {
                "table_id": "...",
                "markdown": "| Col1 | Col2 |...",
                "serialized": {
                    "information_blocks": [
                        {"information_block": "Row 1: ..."},
                        {"information_block": "Row 2: ..."}
                    ]
                }
            }
        """
        if not table.get("serialized"):
            return table.get("markdown", "")

        # 提取所有 information_blocks
        info_blocks = table["serialized"].get("information_blocks", [])
        text_blocks = [block["information_block"] for block in info_blocks]
        serialized_text = "\n".join(text_blocks)

        if serialized_tables_instead_of_markdown:
            # 仅使用序列化文本
            return serialized_text
        else:
            # 组合 markdown 和序列化文本
            markdown = table.get("markdown", "")
            combined_text = f"{markdown}\nDescription of the table entities:\n{serialized_text}"
            return combined_text

    def export_to_markdown(self, reports_dir: Path, output_dir: Path):
        """
        将处理后的报告导出为 markdown 文件

        该方法遍历指定目录中的所有 JSON 报告文件，处理每个报告并保存
        为 markdown 格式，方便人工审阅。

        参数:
            reports_dir: 包含 JSON 报告文件的目录
            output_dir: markdown 文件的输出目录

        输出格式:
            每个报告导出为一个 .md 文件，文件名为 {sha1_name}.md

            文件结构:
            ---
            # Page 1
            <页面 1 的内容>

            ---
            # Page 2
            <页面 2 的内容>

            ...

        用途:
            - 人工审阅解析结果
            - 调试 PDF 解析问题
            - 验证序列化表格的质量
        """
        output_dir.mkdir(parents=True, exist_ok=True)

        for report_path in reports_dir.glob("*.json"):
            with open(report_path, 'r', encoding='utf-8') as f:
                report_data = json.load(f)

            processed_report = self.process_report(report_data)

            # 构建文档文本，每页用分隔符分开
            document_text = ""
            for page in processed_report['pages']:
                document_text += f"\n\n---\n\n# Page {page['page']}\n\n"
                document_text += page['text']

            # 保存为 markdown 文件
            report_name = report_data['metainfo']['sha1_name']
            with open(output_dir / f"{report_name}.md", "w", encoding="utf-8") as f:
                f.write(document_text)
