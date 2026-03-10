"""
RAG 流水线命令行接口 (CLI)

本模块提供了命令行界面来执行 RAG 流水线的各个阶段。
使用 Click 库实现，支持多种流水线操作命令。

重要使用说明：
----------------
必须在数据集目录中运行此脚本！

正确的使用方式：
    cd data/test_set/          # 或 data/erc2_set/
    python ../../main.py parse-pdfs --parallel --max-workers 10
    python ../../main.py serialize-tables --max-workers 10
    python ../../main.py process-reports --config ser_tab
    python ../../main.py process-questions --config max_nst_o3m

错误的用法（从项目根目录运行）：
    python main.py parse-pdfs  # 这样会找不到数据文件！

目录结构要求：
----------------
data/test_set/  或  data/erc2_set/
├── subset.csv / subset.json      # 报告元数据
├── questions.json                # 待处理问题
├── pdf_reports/                  # 源 PDF 文件
├── main.py                       # 从这里运行！
└── [生成的输出文件]

命令概览：
----------------
1. download-models     - 预下载 Docling 模型（可选）
2. parse-pdfs          - 解析 PDF 报告（第一必需步骤）
3. serialize-tables    - 序列化表格（可选，需要 LLM API）
4. process-reports     - 处理解析报告（第二必需步骤）
5. process-questions   - 处理问题并生成答案（最终步骤）

典型工作流程：
----------------
# 1. 进入数据集目录
cd data/test_set/

# 2. 解析 PDF（推荐并行模式）
python ../../main.py parse-pdfs --parallel --max-workers 10

# 3. （可选）序列化表格 - 仅在使用带序列化表格的配置时需要
python ../../main.py serialize-tables --max-workers 10

# 4. 处理报告（合并、分块、向量化）
python ../../main.py process-reports --config no_ser_tab

# 5. 处理问题并生成答案
python ../../main.py process-questions --config max_nst_o3m

配置说明：
----------------
process-reports 配置：
- ser_tab:    使用序列化表格（需要先运行 serialize-tables）
- no_ser_tab: 不使用序列化表格（推荐）

process-questions 配置：
- base:           基础配置，快速测试
- pdr:            父文档检索
- max:            完整功能（含序列化表格）
- max_no_ser_tab: 完整功能（无序列化表格）
- max_nst_o3m:    最佳配置（o3-mini，推荐）
- max_st_o3m:     最佳配置 + 序列化表格
- ibm_llama70b:   IBM API（竞赛专用）
- ibm_llama8b:    IBM API（竞赛专用）
- gemini_thinking: 全文本 + Gemini Thinking

与 pipeline.py 的关系：
----------------
main.py 是 pipeline.py 的命令行包装器。
每个 CLI 命令对应一个或多个 Pipeline 类的方法。

CLI 命令                  → Pipeline 方法
download-models           → Pipeline.download_docling_models()
parse-pdfs                → Pipeline.parse_pdf_reports()
serialize-tables          → Pipeline.serialize_tables()
process-reports           → Pipeline.process_parsed_reports()
process-questions         → Pipeline.process_questions()

"""

import click
from pathlib import Path
from src.pipeline import Pipeline, configs, preprocess_configs


@click.group()
def cli():
    """
    流水线命令行接口主组

    定义了所有流水线命令的根组。
    使用 Click 框架实现子命令结构。

    运行 'python main.py --help' 查看所有可用命令。
    """
    pass


@cli.command()
def download_models():
    """
    下载 Docling 模型

    预下载 Docling 所需的模型文件，避免首次解析时的等待。
    Docling 会在首次使用时自动下载模型，但此命令可以提前下载。

    使用方式：
        python main.py download-models

    说明：
        - 此步骤是可选的
        - 需要网络连接
        - 模型会缓存到本地，后续无需重复下载
        - 实际上会解析一个虚拟 PDF 来触发模型下载
    """
    click.echo("Downloading docling models...")
    Pipeline.download_docling_models()


@cli.command()
@click.option('--parallel/--sequential', default=True, help='Run parsing in parallel or sequential mode')
@click.option('--chunk-size', default=2, help='Number of PDFs to process in each worker')
@click.option('--max-workers', default=10, help='Number of parallel worker processes')
def parse_pdfs(parallel, chunk_size, max_workers):
    """
    解析 PDF 报告

    使用 Docling 将 PDF 文档解析为 JSON 格式。
    这是流水线的第一个必需步骤。

    使用方式：
        # 并行解析（推荐）
        python main.py parse-pdfs --parallel --max-workers 10

        # 顺序解析（调试用）
        python main.py parse-pdfs --sequential

        # 自定义参数
        python main.py parse-pdfs --parallel --chunk-size 2 --max-workers 20

    参数说明：
        --parallel:      使用并行解析（默认）
        --sequential:    使用顺序解析
        --chunk-size:    每个 worker 处理的 PDF 数量（默认 2）
        --max-workers:   最大并行工作进程数（默认 10）

    输出：
        - debug_data/01_parsed_reports/     - 解析后的 JSON 文件
        - debug_data/01_parsed_reports_debug/ - Docling 原始输出

    工作目录要求：
        必须从数据集目录运行此命令！
        例如：cd data/test_set/ && python ../../main.py parse-pdfs

    性能建议：
        - GPU 环境: max_workers 可设为 10+
        - CPU 环境: max_workers = CPU 核心数
        - chunk_size 通常设为 1-2 效果最佳
    """
    # 使用当前工作目录作为数据集根路径
    root_path = Path.cwd()
    pipeline = Pipeline(root_path)

    click.echo(f"Parsing PDFs (parallel={parallel}, chunk_size={chunk_size}, max_workers={max_workers})")
    pipeline.parse_pdf_reports(parallel=parallel, chunk_size=chunk_size, max_workers=max_workers)


@cli.command()
@click.option('--max-workers', default=10, help='Number of workers for table serialization')
def serialize_tables(max_workers):
    """
    序列化表格

    使用 LLM 将表格内容转换为自然语言描述。
    这可以提高表格信息的提取准确率。

    使用方式：
        python main.py serialize-tables --max-workers 10

    参数说明：
        --max-workers: 并行线程数（默认 10）

    前置条件：
        - 必须先运行 parse-pdfs 命令
        - 需要配置 LLM API 密钥（在 .env 文件中）
        - 确保有足够的 API 配额

    输出：
        修改 debug_data/01_parsed_reports/ 中的 JSON 文件，
        为每个表格添加 "serialized_table" 字段

    何时使用：
        - 仅在使用配置带 "serialized tables" 时需要
        - 例如：max_config, max_st_o3m_config
        - 对于 max_nst_o3m 等配置，不需要运行此命令

    工作目录要求：
        必须从数据集目录运行此命令！
    """
    root_path = Path.cwd()
    pipeline = Pipeline(root_path)

    click.echo(f"Serializing tables (max_workers={max_workers})...")
    pipeline.serialize_tables(max_workers=max_workers)


@cli.command()
@click.option('--config', type=click.Choice(['ser_tab', 'no_ser_tab']), default='no_ser_tab', help='Configuration preset to use')
def process_reports(config):
    """
    处理解析报告

    执行报告处理的所有阶段：
    1. 合并报告 - 简化 JSON 结构
    2. 导出 Markdown - 生成可读版本
    3. 分块报告 - 为向量化做准备
    4. 创建向量数据库 - 构建 FAISS 索引

    这是流水线的第二个必需步骤，在 parse-pdfs 之后运行。

    使用方式：
        # 不使用序列化表格（推荐）
        python main.py process-reports --config no_ser_tab

        # 使用序列化表格（需先运行 serialize-tables）
        python main.py process-reports --config ser_tab

    参数说明：
        --config: 配置预设
            - ser_tab:    使用序列化表格（路径带 _ser_tab 后缀）
            - no_ser_tab: 不使用序列化表格（默认）

    前置条件：
        - 必须先运行 parse-pdfs 命令
        - 如果使用 ser_tab，必须先运行 serialize-tables

    输出：
        - debug_data/02_merged_reports{suffix}/     - 简化的 JSON
        - debug_data/03_reports_markdown{suffix}/   - Markdown 导出
        - databases{suffix}/chunked_reports/        - 分块报告
        - databases{suffix}/vector_dbs/             - FAISS 索引

    配置选择建议：
        - 大多数情况：使用 no_ser_tab
        - 需要最佳表格提取：使用 ser_tab（但需要额外的 API 调用）

    工作目录要求：
        必须从数据集目录运行此命令！
    """
    root_path = Path.cwd()
    run_config = preprocess_configs[config]
    pipeline = Pipeline(root_path, run_config=run_config)

    click.echo(f"Processing parsed reports (config={config})...")
    pipeline.process_parsed_reports()


@cli.command()
@click.option(
    '--config',
    type=click.Choice([
        'base', 'pdr', 'max', 'max_no_ser_tab',
        'max_nst_o3m', 'max_st_o3m',
        'ibm_llama70b', 'ibm_llama8b',
        'gemini_thinking'
    ]),
    default='base',
    help='Configuration preset to use'
)
def process_questions(config):
    """
    处理问题并生成答案

    根据配置执行完整的问答流程，生成最终答案文件。
    这是流水线的最终步骤。

    使用方式：
        # 使用最佳配置（推荐）
        python main.py process-questions --config max_nst_o3m

        # 使用基础配置（快速测试）
        python main.py process-questions --config base

        # 使用 Gemini 全文本模式
        python main.py process-questions --config gemini_thinking

    参数说明：
        --config: 配置预设

    配置详解：

        基础配置：
        --------------------------------------------------
        base           - 基础向量搜索，快速测试
                        模型: gpt-4o-mini

        文档检索增强：
        --------------------------------------------------
        pdr            - 父文档检索，保持上下文完整性
                        模型: gpt-4o

        max            - 完整功能（序列化表格 + 重排序）
                        模型: gpt-4o
                        注意: 需要先运行 serialize-tables

        max_no_ser_tab - 完整功能（无序列化表格）
                        模型: gpt-4o

        最佳性能配置：
        --------------------------------------------------
        max_nst_o3m    - 最佳配置！o3-mini + 重排序
                        模型: o3-mini
                        推荐: 这是竞赛获胜配置

        max_st_o3m     - 最佳配置 + 序列化表格
                        模型: o3-mini
                        注意: 需要先运行 serialize-tables

        IBM API（仅竞赛期间可用）：
        --------------------------------------------------
        ibm_llama70b   - IBM WatsonX + LLaMA 70B
                        注意: 需要竞赛 API 密钥

        ibm_llama8b    - IBM WatsonX + LLaMA 8B
                        注意: 需要竞赛 API 密钥

        Gemini 配置：
        --------------------------------------------------
        gemini_thinking - 全文本模式 + Gemini Thinking
                         模型: gemini-2.0-flash-thinking
                         特点: 不使用检索，使用完整文档

    前置条件：
        - 必须先完成 parse-pdfs 和 process-reports
        - 需要配置相应的 API 密钥（OpenAI/Gemini/IBM）
        - 对于使用序列化表格的配置，需先运行 serialize-tables

    输出：
        - answers{suffix}.json - 生成的答案文件
        - 如果文件已存在，会自动添加数字后缀避免覆盖

    配置路径对应关系：
        - base, pdr, max, max_no_ser_tab, max_nst_o3m → databases/
        - max, max_st_o3m → databases_ser_tab/

    工作目录要求：
        必须从数据集目录运行此命令！
    """
    root_path = Path.cwd()
    run_config = configs[config]
    pipeline = Pipeline(root_path, run_config=run_config)

    click.echo(f"Processing questions (config={config})...")
    pipeline.process_questions()


if __name__ == '__main__':
    """
    主程序入口

    当直接运行此文件时，启动 Click CLI 应用。
    """
    cli()
