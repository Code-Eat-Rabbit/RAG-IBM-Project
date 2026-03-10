# ==============================================================================
# ingestion.py - 文档索引模块
# ==============================================================================
# 本模块负责将切分后的报告文档转换为可检索的索引结构：
#   1. BM25Ingestor: 创建基于词频统计的BM25索引（传统稀疏检索）
#   2. VectorDBIngestor: 创建基于语义向量的FAISS索引（稠密检索）
#
# 这两种检索方式可以结合使用（混合检索），提高检索准确率
# ==============================================================================

import os
import json
import pickle
from typing import List, Union
from pathlib import Path
from tqdm import tqdm

from dotenv import load_dotenv
from openai import OpenAI
from rank_bm25 import BM25Okapi  # BM25算法实现
import faiss  # Facebook AI Similarity Search - 高效向量相似度搜索
import numpy as np
from tenacity import retry, wait_fixed, stop_after_attempt  # 重试装饰器


class BM25Ingestor:
    """
    BM25索引构建器

    BM25是一种基于词频-逆文档频率(TF-IDF)改进的检索算法，
    用于评估搜索词与文档之间的相关性。它考虑了：
    - 词项在文档中的频率
    - 词项在文档中的位置（文档长度归一化）
    - 词项在整个语料库中的稀有程度

    优点：不需要额外模型，计算快速，对关键词匹配效果好
    缺点：无法理解语义，受限于词汇匹配
    """

    def __init__(self):
        pass

    def create_bm25_index(self, chunks: List[str]) -> BM25Okapi:
        """
        从文本块列表创建BM25索引

        参数:
            chunks: 文本块列表，每个元素是一段文本

        返回:
            BM25Okapi: BM25索引对象，可用于检索评分

        工作原理:
            1. 将每个文本块按空格分词
            2. 构建BM25索引，记录每个词在每篇文档中的出现情况
            3. 后续可用于计算查询与文档的BM25相关性得分
        """
        # 将文本块按空格分词（英文适用，中文需要额外处理）
        # BM25Okapi需要已分词的文档列表
        tokenized_chunks = [chunk.split() for chunk in chunks]
        return BM25Okapi(tokenized_chunks)

    def process_reports(self, all_reports_dir: Path, output_dir: Path):
        """
        批量处理所有报告，为每个报告创建独立的BM25索引

        参数:
            all_reports_dir: 包含分块后报告JSON文件的目录
            output_dir: BM25索引文件的输出目录

        输出:
            为每个报告生成一个 {sha1_name}.pkl 文件

        设计说明:
            - 每个报告有独立的BM25索引（而非全局索引）
            - 这样设计是因为后续检索时需要针对特定报告进行检索
            - 使用SHA1哈希作为文件名确保唯一性
        """
        # 创建输出目录（如果不存在）
        output_dir.mkdir(parents=True, exist_ok=True)

        # 获取所有JSON报告文件
        all_report_paths = list(all_reports_dir.glob("*.json"))

        # 遍历每个报告文件并创建BM25索引
        for report_path in tqdm(all_report_paths, desc="Processing reports for BM25"):
            # 加载报告JSON文件
            with open(report_path, 'r', encoding='utf-8') as f:
                report_data = json.load(f)

            # 从报告数据中提取所有文本块
            # 数据结构: report_data['content']['chunks'] 是包含多个文本块的列表
            text_chunks = [chunk['text'] for chunk in report_data['content']['chunks']]

            # 为该报告创建BM25索引
            bm25_index = self.create_bm25_index(text_chunks)

            # 使用报告的SHA1哈希值作为唯一标识符
            sha1_name = report_data["metainfo"]["sha1_name"]
            output_file = output_dir / f"{sha1_name}.pkl"

            # 将BM25索引对象序列化保存到磁盘
            with open(output_file, 'wb') as f:
                pickle.dump(bm25_index, f)

        print(f"Processed {len(all_report_paths)} reports")

class VectorDBIngestor:
    """
    向量数据库索引构建器

    使用OpenAI的嵌入模型将文本转换为高维向量，
    并使用FAISS库构建高效的向量相似度搜索索引。

    向量检索（稠密检索）原理:
    - 将文本通过深度学习模型转换为固定长度的数值向量
    - 语义相似的文本在向量空间中距离更近
    - 通过计算向量间的余弦相似度来匹配相关文档

    优点：能够理解语义，不受词汇精确匹配限制
    缺点：需要调用外部API（OpenAI），有成本和延迟
    """

    def __init__(self):
        """
        初始化向量数据库构建器
        自动设置OpenAI客户端用于获取文本嵌入向量
        """
        self.llm = self._set_up_llm()

    def _set_up_llm(self):
        """
        配置OpenAI客户端

        从环境变量中读取API密钥，配置:
        - timeout: None 表示不设置超时（适合长时间批量处理）
        - max_retries: 2 表示API调用失败时自动重试2次

        返回:
            OpenAI客户端实例
        """
        load_dotenv()  # 从.env文件加载环境变量
        llm = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            timeout=None,
            max_retries=2
        )
        return llm

    @retry(wait=wait_fixed(20), stop=stop_after_attempt(2))
    def _get_embeddings(self, text: Union[str, List[str]], model: str = "text-embedding-3-large") -> List[List[float]]:
        """
        获取文本的嵌入向量

        参数:
            text: 单个文本字符串或文本列表
            model: OpenAI嵌入模型名称，默认text-embedding-3-large
                   (3072维，OpenAI最先进的嵌入模型)

        返回:
            嵌入向量列表，每个向量是一个浮点数列表

        装饰器说明:
            @retry: 如果API调用失败，等待20秒后重试，最多重试2次
                    这有助于处理API临时故障或速率限制

        批处理逻辑:
            - OpenAI API每次最多处理2048个文本（按文档），但这里限制为1024
            - 将长列表分批处理，避免单次请求过大
        """
        # 输入验证：拒绝空字符串
        if isinstance(text, str) and not text.strip():
            raise ValueError("Input text cannot be an empty string.")

        # 批处理：如果文本列表过长，分成每批最多1024个
        if isinstance(text, list):
            text_chunks = [text[i:i + 1024] for i in range(0, len(text), 1024)]
        else:
            text_chunks = [text]

        embeddings = []
        # 逐批获取嵌入向量
        for chunk in text_chunks:
            response = self.llm.embeddings.create(input=chunk, model=model)
            # 提取所有嵌入向量
            embeddings.extend([embedding.embedding for embedding in response.data])

        return embeddings

    def _create_vector_db(self, embeddings: List[List[float]]):
        """
        创建FAISS向量索引

        参数:
            embeddings: 嵌入向量列表

        返回:
            FAISS索引对象，可用于高效的相似度搜索

        技术细节:
            - 使用IndexFlatIP：基于内积(Inner Product)的精确搜索
            - 内积等价于余弦相似度（当向量归一化时）
            - Flat表示不做近似，精确搜索所有向量（适合中小规模）
        """
        # 转换为numpy数组，指定float32类型（FAISS要求）
        embeddings_array = np.array(embeddings, dtype=np.float32)

        # 获取向量维度（如text-embedding-3-large是3072维）
        dimension = len(embeddings[0])

        # 创建基于内积的索引（等价于余弦相似度，假设向量已归一化）
        index = faiss.IndexFlatIP(dimension)

        # 将所有向量添加到索引中
        index.add(embeddings_array)

        return index

    def _process_report(self, report: dict):
        """
        处理单个报告：提取文本 -> 生成嵌入 -> 创建向量索引

        参数:
            report: 包含报告内容的字典，结构：
                    {
                        'content': {'chunks': [{'text': '...', 'metadata': {...}}, ...]},
                        'metainfo': {'sha1_name': '...'}
                    }

        返回:
            FAISS索引对象
        """
        # 提取所有文本块
        text_chunks = [chunk['text'] for chunk in report['content']['chunks']]

        # 批量获取所有文本块的嵌入向量
        embeddings = self._get_embeddings(text_chunks)

        # 创建并返回FAISS索引
        index = self._create_vector_db(embeddings)
        return index

    def process_reports(self, all_reports_dir: Path, output_dir: Path):
        """
        批量处理所有报告，为每个报告创建独立的向量索引文件

        参数:
            all_reports_dir: 包含分块后报告JSON文件的目录
            output_dir: FAISS索引文件的输出目录

        输出:
            为每个报告生成一个 {sha1_name}.faiss 文件

        工作流程:
            1. 扫描目录中的所有JSON文件
            2. 逐个加载报告数据
            3. 将文本转换为嵌入向量
            4. 构建FAISS索引
            5. 将索引保存到磁盘

        注意:
            - 每个报告有独立的向量索引（类似BM25的设计）
            - FAISS文件是二进制格式，包含完整的索引结构
        """
        # 获取所有JSON报告文件
        all_report_paths = list(all_reports_dir.glob("*.json"))

        # 创建输出目录
        output_dir.mkdir(parents=True, exist_ok=True)

        # 遍历处理每个报告
        for report_path in tqdm(all_report_paths, desc="Processing reports"):
            # 加载报告JSON
            with open(report_path, 'r', encoding='utf-8') as file:
                report_data = json.load(file)

            # 为该报告创建向量索引
            index = self._process_report(report_data)

            # 使用SHA1哈希作为文件名
            sha1_name = report_data["metainfo"]["sha1_name"]
            faiss_file_path = output_dir / f"{sha1_name}.faiss"

            # 将FAISS索引写入磁盘
            faiss.write_index(index, str(faiss_file_path))

        print(f"Processed {len(all_report_paths)} reports")