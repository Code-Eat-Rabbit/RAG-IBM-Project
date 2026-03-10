# =============================================================================
# 表格序列化模块 (Table Serialization Module)
# =============================================================================
#
# 模块概述:
# -----------
# 本模块负责使用大语言模型(LLM)对PDF解析后提取的表格进行序列化处理。
# 序列化的核心目标是将表格转换为"上下文独立"的信息块，使其能够在RAG系统中
# 被更好地检索和理解。
#
# 为什么需要表格序列化:
# --------------------
# 1. 表格通常是高度依赖上下文的内容 - 单独的表格行/列缺少表头、单位、货币等重要信息
# 2. 直接检索表格HTML会导致信息不完整，影响RAG系统的回答质量
# 3. 通过LLM序列化，可以将表格拆分为多个自包含的信息块，每个块都包含完整上下文
#
# 处理流程:
# ---------
# 1. 上下文提取: 获取表格前后的文本内容（相邻表格之间的文本）
# 2. LLM序列化: 使用GPT-4o-mini将表格转换为结构化的信息块
# 3. 并行处理: 支持多线程并行处理多个JSON报告文件
#
# 调用关系图:
# -----------
# 外部依赖:
#   tables_serialization.py
#       │
#       ├─→ src/api_requests.py
#       │       ├─→ BaseOpenaiProcessor (父类)
#       │       │       └─→ send_message()       # LLM API 调用
#       │       │       └─→ count_tokens()       # Token 计数
#       │       │
#       │       └─→ AsyncOpenaiProcessor
#       │               └─→ process_structured_ouputs_requests()  # 异步批量处理
#       │
#       ├─→ pydantic.BaseModel          # 数据验证
#       ├─→ openai.OpenAI               # OpenAI API
#       ├─→ tiktoken                    # Token 编码
#       ├─→ tqdm                        # 进度条
#       └─→ concurrent.futures          # 并行处理
#
# 内部调用关系:
#   TableSerializer (继承 BaseOpenaiProcessor)
#   │
#   ├── __init__()
#   │       └─→ TqdmLoggingHandler (自定义日志处理器)
#   │
#   ├── _get_table_context(json_report, target_table_index)
#   │       ├── 查找表格所在页面
#   │       ├── 查找前一个表格位置
#   │       ├── 查找后一个表格位置
#   │       └─→ 返回 (context_before, context_after)
#   │
#   ├── _send_serialization_request(table, context_before, context_after)
#   │       ├── 构建 user_prompt (包含上下文)
#   │       ├── 使用 TableSerialization.system_prompt
#   │       ├── 继承自 BaseOpenaiProcessor:
#   │       │   ├── send_message()           # 同步 API 调用
#   │       │   └── count_tokens()           # Token 统计
#   │       └─→ 返回序列化结果
#   │
#   ├── _serialize_table(json_report, target_table_index)
#   │       ├── _get_table_context()
#   │       └─ _send_serialization_request()
#   │
#   ├── serialize_tables(json_report)
#   │       └─ [对每个表格] → _serialize_table()
#   │
#   ├── async_serialize_tables(json_report, requests_filepath, results_filepath)
#   │       ├── [对每个表格] → _get_table_context()
#   │       ├── 构建 queries 列表
#   │       └─→ AsyncOpenaiProcessor.process_structured_ouputs_requests()
#   │
#   ├── process_file(json_path)
#   │       ├── 加载 JSON 报告
#   │       ├── 创建新的事件循环
#   │       ├── async_serialize_tables()
#   │       └─ 保存更新后的报告
#   │
#   └─ process_directory_parallel(input_dir, max_workers)
#           └─ ThreadPoolExecutor → [对每个文件] → process_file()
#
# =============================================================================

import os
import json
import asyncio
from pathlib import Path
from dotenv import load_dotenv
from typing import Optional, List, Union, Literal
from pydantic import BaseModel, Field
from openai import OpenAI
from src.api_requests import BaseOpenaiProcessor, AsyncOpenaiProcessor
import tiktoken
from tqdm import tqdm
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
import time

# =============================================================================
# 全局消息队列 (Global Message Queue)
# =============================================================================
# 用途: 在多线程环境下，使用队列来收集日志消息，避免直接输出破坏tqdm进度条
# 原理:
#   1. 各线程将日志消息放入队列
#   2. 主线程定期从队列取出消息并通过tqdm.write()输出
#   3. 这样可以确保日志输出不会干扰进度条的显示
# =============================================================================
message_queue = Queue()


# =============================================================================
# Tqdm兼容的日志处理器 (Tqdm-Compatible Logging Handler)
# =============================================================================
class TqdmLoggingHandler(logging.Handler):
    """
    自定义日志处理器，兼容tqdm进度条显示

    为什么需要这个类:
    ----------------
    1. 标准的logging.Handler会直接输出到stdout/stderr
    2. 在使用tqdm进度条时，直接输出会破坏进度条的显示
    3. 通过将日志消息放入队列，再由tqdm.write()输出，可以避免这个问题

    工作原理:
    ---------
    1. emit()方法被logging框架调用，传入日志记录
    2. 格式化日志消息后放入message_queue
    3. 主线程定期调用process_messages()从队列取出并显示
    """

    def emit(self, record):
        """
        处理日志记录

        Args:
            record: logging.LogRecord，包含日志级别、消息等信息
        """
        try:
            msg = self.format(record)
            # 将格式化后的消息放入队列，包含日志级别
            message_queue.put((record.levelno, msg))
        except Exception:
            self.handleError(record)


# =============================================================================
# 消息处理函数 (Message Processing Function)
# =============================================================================
def process_messages():
    """
    处理队列中积压的日志消息

    功能:
    ----
    1. 从message_queue中取出所有待处理的消息
    2. 使用tqdm.write()输出消息（不破坏进度条显示）
    3. 应在主线程的循环中定期调用此函数

    调用位置:
    --------
    - process_directory_parallel()中的while循环
    - 所有文件处理完成后的最终清理
    """
    while not message_queue.empty():
        level, msg = message_queue.get_nowait()
        tqdm.write(msg)


# =============================================================================
# 表格序列化器主类 (Table Serializer Main Class)
# =============================================================================
class TableSerializer(BaseOpenaiProcessor):
    """
    表格序列化器 - 使用LLM将表格转换为上下文独立的信息块

    核心功能:
    ---------
    1. 上下文提取: 提取表格周围的文本作为上下文
    2. LLM处理: 使用GPT-4o-mini进行表格序列化
    3. 并行处理: 支持多线程批量处理多个文件

    继承关系:
    ---------
    BaseOpenaiProcessor → TableSerializer
        - 继承了send_message()和count_tokens()方法
        - 可直接调用OpenAI API进行结构化输出
    """

    def __init__(self, preserve_temp_files: bool = True):
        """
        初始化表格序列化器

        Args:
            preserve_temp_files: 是否保留临时文件（异步API请求/响应的JSONL文件）
        """
        # 调用父类初始化，设置OpenAI客户端
        super().__init__()
        self.preserve_temp_files = preserve_temp_files

        # 创建临时文件目录，用于存储异步请求的JSONL文件
        os.makedirs('./temp', exist_ok=True)

        # 配置日志记录器
        self.logger = logging.getLogger('TableSerializer')
        self.logger.setLevel(logging.INFO)

        # 清除现有的处理器（避免重复添加）
        self.logger.handlers.clear()

        # 添加自定义的TqdmLoggingHandler
        handler = TqdmLoggingHandler()
        handler.setFormatter(logging.Formatter('%(levelname)s: %(message)s'))
        self.logger.addHandler(handler)

        # 防止日志传播到根日志记录器
        self.logger.propagate = False

    def _get_table_context(self, json_report, target_table_index):
        """
        获取目标表格的上下文文本（表格前后的文本内容）

        上下文提取策略:
        --------------
        1. 找到目标表格所在的页面
        2. 在该页面中找到目标表格的位置
        3. 向前查找最近的表格，获取两个表格之间的文本作为"前文上下文"
        4. 向后查找最近的表格，获取两个表格之间的文本作为"后文上下文"
        5. 限制上下文长度（最多约3个文本块），避免上下文过长

        为什么要用相邻表格作为边界:
        ------------------------
        - 相邻表格之间的文本通常是针对当前表格的说明
        - 这样可以获取到表格相关的标题、注释、单位说明等信息

        Args:
            json_report: 解析后的JSON报告，包含tables和content字段
            target_table_index: 目标表格的ID（table_id）

        Returns:
            tuple: (context_before, context_after)
                - context_before: 表格前的文本内容
                - context_after: 表格后的文本内容
        """
        # 1. 从tables列表中找到目标表格的信息，获取其所在页码
        table_info = next(table for table in json_report["tables"] if table["table_id"] == target_table_index)
        page_num = table_info["page"]

        # 2. 获取该页面的所有内容块（文本、表格、图片等）
        page_content = next(
            (page["content"] for page in json_report["content"] if page["page"] == page_num),
            []
        )

        # 如果页面不存在，返回空上下文并记录警告
        if not page_content:
            self.logger.warning(f"Page {page_num} not found for table {target_table_index}")
            return "", ""

        # 3. 在页面内容中找到目标表格的位置（索引）
        current_table_position = -1
        for i, block in enumerate(page_content):
            if block["type"] == "table" and block.get("table_id") == target_table_index:
                current_table_position = i
                break

        # 4. 向前查找最近的表格位置
        # 从当前表格位置向前遍历，找到第一个类型为"table"的块
        previous_table_position = -1
        for i in range(current_table_position-1, -1, -1):
            if page_content[i]["type"] == "table":
                previous_table_position = i
                break

        # 5. 向后查找最近的表格位置
        # 从当前表格位置向后遍历，找到第一个类型为"table"的块
        next_table_position = -1
        for i in range(current_table_position + 1, len(page_content)):
            if page_content[i]["type"] == "table":
                next_table_position = i
                break

        # 6. 获取表格之前的文本块（前文上下文）
        # 起始位置 = 前一个表格的下一个位置（如果存在前一个表格）
        #        = 页面开头（如果不存在前一个表格）
        start_position = previous_table_position + 1 if previous_table_position != -1 else 0
        context_before = page_content[start_position:current_table_position]

        # 7. 获取表格之后的文本块（后文上下文）
        context_after = []
        if next_table_position == -1:
            # 如果后面没有表格，取最多3个块直到页面结尾
            context_after = page_content[current_table_position + 1:current_table_position + 4]
        else:
            # 如果后面有表格，取最多3个块或直到下一个表格之前
            blocks_between = next_table_position - (current_table_position + 1)
            if blocks_between > 3:
                # 块数超过3，只取前3个
                context_after = page_content[current_table_position + 1:current_table_position + 4]
            elif blocks_between > 1:
                # 块数在1-3之间，取全部
                context_after = page_content[current_table_position + 1:current_table_position + blocks_between]

        # 8. 将文本块合并为字符串（只保留有"text"字段的块）
        context_before = "\n".join(block.get("text", "") for block in context_before if "text" in block)
        context_after = "\n".join(block.get("text", "") for block in context_after if "text" in block)

        return context_before, context_after

    def _send_serialization_request(self, table, context_before, context_after):
        """
        向LLM发送表格序列化请求

        提示词构造策略:
        --------------
        1. 如果存在前文上下文，添加到提示词开头
        2. 添加表格HTML内容
        3. 如果存在后文上下文，添加到提示词结尾
        4. 使用预定义的系统提示词，要求生成上下文独立的信息块

        Args:
            table: 表格的HTML字符串
            context_before: 表格前的文本上下文
            context_after: 表格后的文本上下文

        Returns:
            dict: LLM返回的序列化结果，包含information_blocks等信息
        """
        # 构造用户提示词
        user_prompt = ""

        # 添加前文上下文（如果存在）
        if context_before:
            user_prompt += f'Here is additional text before the table that might be relevant (or not):\n"""{context_before}"""\n\n'

        # 添加表格HTML内容
        user_prompt += f'Here is a table in HTML format:\n"""{table}"""'

        # 添加后文上下文（如果存在）
        if context_after:
            user_prompt += f'\n\nHere is additional text after the table that might be relevant (or not):\n"""{context_after}"""'

        # 获取系统提示词和响应格式
        system_prompt = TableSerialization.system_prompt
        reponse_schema = TableSerialization.TableBlocksCollection

        # 调用LLM API进行结构化输出
        # 注意: send_message()继承自BaseOpenaiProcessor
        answer_dict = self.send_message(
            model='gpt-4o-mini-2024-07-18',  # 使用成本较低的mini模型
            temperature=0,                     # 温度为0确保输出确定性
            system_content=system_prompt,
            human_content=user_prompt,
            is_structured=True,                # 启用结构化输出
            response_format=reponse_schema     # 使用Pydantic schema定义输出格式
        )

        # 统计token使用量（用于成本分析）
        input_message = user_prompt + system_prompt + str(reponse_schema.schema())
        input_tokens = self.count_tokens(input_message)
        output_tokens = self.count_tokens(str(answer_dict))

        result = answer_dict
        return result

    def _serialize_table(self, json_report: dict, target_table_index: int) -> dict:
        """
        序列化单个表格

        这是序列化单个表格的编排方法，负责:
        1. 获取表格的上下文
        2. 获取表格的HTML内容
        3. 调用LLM进行序列化

        Args:
            json_report: 解析后的JSON报告
            target_table_index: 要序列化的表格ID

        Returns:
            dict: 序列化结果，包含information_blocks等信息
        """
        # 1. 获取表格周围的上下文文本
        context_before, context_after = self._get_table_context(json_report, target_table_index)

        # 2. 获取表格的HTML内容
        table_info = next(table for table in json_report["tables"] if table["table_id"] == target_table_index)
        table_content = table_info["html"]

        # 3. 发送序列化请求并获取结果
        result = self._send_serialization_request(
            table=table_content,
            context_before=context_before,
            context_after=context_after
        )

        return result

    def serialize_tables(self, json_report: dict) -> dict:
        """
        同步序列化报告中的所有表格

        注意: 这是同步版本，逐个处理表格。对于大量表格，建议使用async_serialize_tables()

        Args:
            json_report: 解析后的JSON报告

        Returns:
            dict: 更新后的报告，每个表格信息中添加了"serialized"字段
        """
        for table in json_report["tables"]:
            table_index = table["table_id"]

            # 获取当前表格的序列化结果
            serialization_result = self._serialize_table(
                json_report=json_report,
                target_table_index=table_index
            )

            # 将序列化结果添加到表格信息中
            table["serialized"] = serialization_result

        return json_report

    async def async_serialize_tables(
        self,
        json_report: dict,
        requests_filepath: str = './temp_async_llm_requests.jsonl',
        results_filepath: str = './temp_async_llm_results.jsonl'
    ) -> dict:
        """
        异步批量序列化报告中的所有表格

        批处理策略:
        ----------
        1. 首先收集所有表格的查询（不立即发送）
        2. 将所有查询一次性发送给AsyncOpenaiProcessor
        3. 利用OpenAI的批量API异步处理所有请求
        4. 将结果写回原始报告

        优势:
        ----
        - 比同步处理更快（并行发送请求）
        - 使用JSONL文件持久化请求/响应，便于调试和重试
        - 每个线程有独立的文件路径，避免并发冲突

        Args:
            json_report: 解析后的JSON报告
            requests_filepath: 存储请求的JSONL文件路径
            results_filepath: 存储结果的JSONL文件路径

        Returns:
            dict: 更新后的报告，每个表格信息中添加了"serialized"字段
        """
        queries = []          # 存储所有查询的列表
        table_indices = []    # 存储表格ID的列表（用于匹配结果）

        # 1. 收集所有表格的查询
        for table in json_report["tables"]:
            table_index = table["table_id"]
            table_indices.append(table_index)

            # 获取表格上下文和内容
            context_before, context_after = self._get_table_context(json_report, table_index)
            table_info = next(table for table in json_report["tables"] if table["table_id"] == table_index)
            table_content = table_info["html"]

            # 构造查询字符串（与_send_serialization_request中的逻辑相同）
            query = ""
            if context_before:
                query += f'Here is additional text before the table that might be relevant (or not):\n"""{context_before}"""\n\n'
            query += f'Here is a table in HTML format:\n"""{table_content}"""'
            if context_after:
                query += f'\n\nHere is additional text after the table that might be relevant (or not):\n"""{context_after}"""'

            queries.append(query)

        # 2. 批量发送异步请求
        # process_structured_ouputs_requests()是AsyncOpenaiProcessor的方法
        results = await AsyncOpenaiProcessor().process_structured_ouputs_requests(
            model='gpt-4o-mini-2024-07-18',
            temperature=0,
            system_content=TableSerialization.system_prompt,
            queries=queries,
            response_format=TableSerialization.TableBlocksCollection,
            preserve_requests=False,   # 不保留请求文件
            preserve_results=False,    # 不保留结果文件
            logging_level=20,
            requests_filepath=requests_filepath,
            save_filepath=results_filepath,
        )

        # 3. 将结果写回json_report
        for table_index, result in zip(table_indices, results):
            table_info = next(table for table in json_report["tables"] if table["table_id"] == table_index)

            # 创建新的表格字典，复制原有字段
            new_table = {}
            for key, value in table_info.items():
                new_table[key] = value
                if key == "html":
                    # 在html字段后添加serialized字段
                    new_table["serialized"] = result["answer"]

            # 替换原报告中的表格信息
            for i, table in enumerate(json_report["tables"]):
                if table["table_id"] == table_index:
                    json_report["tables"][i] = new_table

        return json_report

    def process_file(self, json_path: Path) -> None:
        """
        处理单个JSON文件 - 序列化其中的所有表格

        处理流程:
        ---------
        1. 读取JSON文件
        2. 创建新的事件循环（因为asyncio需要在事件循环中运行）
        3. 调用async_serialize_tables()处理所有表格
        4. 保存更新后的JSON文件
        5. 清理临时文件

        事件循环管理:
        ------------
        - 每个线程需要自己独立的事件循环
        - 使用asyncio.new_event_loop()创建新循环
        - 处理完成后关闭循环

        Args:
            json_path: JSON文件的路径
        """
        try:
            # 1. 读取JSON报告
            with open(json_path, 'r', encoding='utf-8') as f:
                json_report = json.load(f)

            # 2. 为当前线程生成唯一的临时文件路径
            thread_id = threading.get_ident()
            requests_filepath = f'./temp/async_llm_requests_{thread_id}.jsonl'
            results_filepath = f'./temp/async_llm_results_{thread_id}.jsonl'

            # 3. 创建新的事件循环并运行异步序列化
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                updated_report = loop.run_until_complete(self.async_serialize_tables(
                    json_report,
                    requests_filepath=requests_filepath,
                    results_filepath=results_filepath
                ))
            finally:
                loop.close()
                # 4. 清理临时文件
                try:
                    os.remove(requests_filepath)
                    os.remove(results_filepath)
                except FileNotFoundError:
                    pass

            # 5. 保存更新后的报告
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(updated_report, f, indent=2, ensure_ascii=False)

        except json.JSONDecodeError as e:
            self.logger.error("JSON Error in %s: %s", json_path.name, str(e))
            raise
        except Exception as e:
            self.logger.error("Error processing %s: %s", json_path.name, str(e))
            raise

    def process_directory_parallel(self, input_dir: Path, max_workers: int = 5):
        """
        并行处理目录中的所有JSON文件

        并行处理策略:
        ------------
        1. 使用ThreadPoolExecutor创建线程池
        2. 每个线程处理一个JSON文件（调用process_file()）
        3. 使用tqdm显示总体进度
        4. 定期处理日志消息队列

        Args:
            input_dir: 包含JSON文件的目录路径
            max_workers: 最大线程数（默认5）
        """
        self.logger.info("Starting parallel table serialization...")

        # 获取目录中所有JSON文件
        json_files = list(input_dir.glob("*.json"))

        if not json_files:
            self.logger.warning("No JSON files found in %s", input_dir)
            return

        # 使用线程池并行处理
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 初始化进度条
            with tqdm(
                total=len(json_files),
                desc="Processing files",
                mininterval=1.0,   # 最小更新间隔1秒
                maxinterval=5.0,   # 最大更新间隔5秒
                smoothing=0.3      # 平滑因子
            ) as pbar:
                futures = []
                # 提交所有任务到线程池
                for json_file in json_files:
                    future = executor.submit(self.process_file, json_file)
                    # 任务完成时更新进度条
                    future.add_done_callback(lambda p: pbar.update(1))
                    futures.append(future)

                # 等待所有任务完成
                while futures:
                    # 定期处理日志消息（避免进度条被破坏）
                    process_messages()

                    # 检查已完成的任务
                    done_futures = []
                    for future in futures:
                        if future.done():
                            done_futures.append(future)
                            try:
                                future.result()
                            except Exception as e:
                                self.logger.error(str(e))

                    # 从待处理列表中移除已完成的任务
                    for future in done_futures:
                        futures.remove(future)

                    # 短暂休眠避免CPU占用过高
                    time.sleep(0.1)

        # 处理剩余的日志消息
        process_messages()
        self.logger.info("Table serialization completed!")


# =============================================================================
# 表格序列化配置和Schema类 (Table Serialization Configuration and Schemas)
# =============================================================================
class TableSerialization:
    """
    表格序列化配置类 - 包含系统提示词和Pydantic数据模型

    用途:
    ----
    1. 定义LLM的系统提示词
    2. 定义结构化输出的Pydantic schema
    3. 确保输出的数据格式符合预期
    """

    # 系统提示词 - 指导LLM如何进行表格序列化
    system_prompt = (
        "You are a table serialization agent.\n"
        "Your task is to create a set of contextually independent blocks of information based on the provided table and surrounding text.\n"
        "These blocks must be totally context-independent because they will be used as separate chunk to populate database."
    )

    class SerializedInformationBlock(BaseModel):
        """
        单个自包含信息块的Schema

        设计理念:
        --------
        每个信息块必须是完全独立的，包含理解该块所需的所有上下文。
        这样在RAG系统中检索时，不需要依赖表格的其他部分。

        字段说明:
        --------
        - subject_core_entity: 该块的核心主题/实体（通常是行标题）
        - information_block: 完整的描述性文本，包含所有必要的上下文
        """
        "A single self-contained information block enriched with comprehensive context"

        subject_core_entity: str = Field(description="A primary focus of what this block is about. Usually located in a row header. If one row in the table doesn't make sense without neighboring rows, you can merge information from neighboring rows into one block")
        information_block: str = Field(description=(
    "Detailed information about the chosen core subject from tables and additional texts. Information SHOULD include:\n"
    "1. All related header information\n"
    "2. All related units and their descriptions\n"
    "    2.1. If header is Total, always write additional context about what this total represents in this block!\n"
    "3. All additional info for context enrichment to make ensure complete context-independency if it present in whole table. This can include:\n"
    "    - The name of the table\n"
    "    - Additional footnotes\n"
    "    - The currency used\n"
    "    - The way amounts are presented\n"
    "    - Anything else that can make context even slightly richer\n"
    "SKIPPING ANY VALUABLE INFORMATION WILL BE HEAVILY PENALIZED!"
    ))

    class TableBlocksCollection(BaseModel):
        """
        表格信息块集合的Schema

        这是LLM输出的顶层结构，包含:
        1. 所有核心实体的列表
        2. 所有相关表头的列表
        3. 所有信息块的完整列表
        """
        """Collection of serialized table blocks with their core entities and header relationships"""

        subject_core_entities_list: List[str] = Field(
            description="A complete list of core entities. Keep in mind, empty headers are possible - they should also be interpreted and listed (Usually it's a total or something similar). In most cases each row header represents a core entity"
        )
        relevant_headers_list: List[str] = Field(description="A list of ALL headers relevant to the subject. These headers will serve as keys in each information block. In most cases each column header represents a core entity")
        information_blocks: List["TableSerialization.SerializedInformationBlock"] = Field(description="Complete list of fully described context-independent information blocks")
