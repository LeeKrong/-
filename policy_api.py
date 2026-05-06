import os
os.environ["INTEL_JIT_PROFILER"] = "0"  

# 在导入其他库之前检查依赖版本
try:
    import transformers
    import huggingface_hub
    # 检查版本兼容性
    hf_hub_version = huggingface_hub.__version__
    from packaging import version
    if version.parse(hf_hub_version) < version.parse("0.34.0"):
        print(f"⚠️  警告：huggingface-hub 版本 {hf_hub_version} 过旧，transformers 需要 >=0.34.0")
        print(f"💡 请执行：pip install 'huggingface-hub>=0.34.0,<1.0'")
except ImportError:
    pass

import json
from typing import List, Optional, Any
from contextlib import asynccontextmanager

import torch  # 添加 torch 导入用于 GPU 检测
import lancedb
import ollama
import pyarrow as pa
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
from sentence_transformers import SentenceTransformer
from sse_starlette.sse import EventSourceResponse
from fastapi import UploadFile, File
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 设置 Hugging Face 镜像（解决国内下载慢/超时问题）
# 强制使用国内镜像，增加超时时间
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_MIRROR"] = "https://hf-mirror.com"
os.environ["HUGGINGFACE_HUB_CACHE"] = os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
# 设置请求超时时间（秒）
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "300"  # 5分钟超时
# 禁用SSL验证（如果镜像站证书有问题）
# os.environ["CURL_CA_BUNDLE"] = ""
# os.environ["REQUESTS_CA_BUNDLE"] = ""

# -------------------------- 仅需修改这 3 处配置！（也可用环境变量覆盖）--------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# 默认使用当前目录下 data/knowledge_base.txt
TXT_KNOWLEDGE_PATH = os.environ.get(
    "TXT_KNOWLEDGE_PATH",
    os.path.join(BASE_DIR, "data", "knowledge_base.txt")
)
# 默认将向量库存到当前目录下 lancedb_vector_db
VECTOR_DB_SAVE_PATH = os.environ.get(
    "VECTOR_DB_SAVE_PATH",
    os.path.join(BASE_DIR, "lancedb_vector_db")
)
# Ollama 中可用的模型名
OLLAMA_MODEL_NAME = os.environ.get("OLLAMA_MODEL_NAME", "qwen2.5:7b")

# -------------------------- 固定配置（参考文章方式）--------------------------
EMBED_MODEL = "BAAI/bge-m3"  # 嵌入模型（BAAI/bge-m3，向量维度1024，中文效果更好）
VECTOR_DIMENSION = 1024  # 向量维度（BAAI/bge-m3 模型输出维度）
CHUNK_SIZE = 300  # 文本拆分长度（参考文章：每300个字分一个块）
CHUNK_OVERLAP = 20  # 段落重叠字符数（参考文章：块之间目标重叠20个字符）
TOP_K = 5  # 检索时返回最相关的 5 段内容（增加以提高召回率）

# -------------------------- 全局缓存（服务化后提升性能）--------------------------
_embed_model: Optional[SentenceTransformer] = None
_vector_table = None
_bm25_index = None  # BM25 检索索引
_all_chunks = []  # 所有文本段落（用于 BM25 检索）
_query_cache = {}  # 查询缓存（内存缓存）
_device = None  # 计算设备（GPU/CPU）

def _vector_table_exists() -> bool:
    try:
        os.makedirs(VECTOR_DB_SAVE_PATH, exist_ok=True)
        db = lancedb.connect(VECTOR_DB_SAVE_PATH)
        return "knowledge_table" in db.table_names()
    except Exception:
        return False

def _load_bm25_index_from_table(table: Any):
    """从向量表重建 BM25 索引（启动时或增量更新后调用）"""
    global _bm25_index, _all_chunks
    try:
        # 从向量表读取所有文本内容
        df = table.to_pandas()
        _all_chunks = df["content"].tolist()
        
        if not _all_chunks:
            print("⚠️ 向量表中没有数据，跳过 BM25 索引构建")
            return
        
        from rank_bm25 import BM25Okapi
        
        # 尝试使用 jieba 分词（效果更好）
        try:
            import jieba
            tokenized_chunks = [list(jieba.cut(chunk)) for chunk in _all_chunks]
            print(f"📝 使用 jieba 分词重建 BM25 索引（共 {len(_all_chunks)} 个段落）...")
        except ImportError:
            # 如果没有 jieba，使用字符分割（效果较差）
            tokenized_chunks = [[char for char in chunk if char.strip()] for chunk in _all_chunks]
            print(f"📝 使用字符分割重建 BM25 索引（建议安装 jieba 提升效果，共 {len(_all_chunks)} 个段落）...")
        
        _bm25_index = BM25Okapi(tokenized_chunks)
        print(f"✅ BM25 索引重建完成，共 {len(_all_chunks)} 个段落")
    except ImportError:
        print("⚠️ rank-bm25 未安装，跳过 BM25 索引构建（将仅使用向量检索）")
        _bm25_index = None
    except Exception as e:
        print(f"⚠️ BM25 索引构建失败: {e}，将仅使用向量检索")
        _bm25_index = None


def _open_vector_table_if_exists() -> Optional[Any]:
    """打开已存在的向量表，并重建 BM25 索引"""
    try:
        os.makedirs(VECTOR_DB_SAVE_PATH, exist_ok=True)
        db = lancedb.connect(VECTOR_DB_SAVE_PATH)
        table_name = "knowledge_table"
        if table_name in db.table_names():
            table = db.open_table(table_name)
            # 重建 BM25 索引
            _load_bm25_index_from_table(table)
            return table
        return None
    except Exception:
        return None

def load_and_split_text(file_path: str) -> List[str]:
    """
    加载 TXT 知识库并拆分成适合检索的小段落（参考文章方式：使用 RecursiveCharacterTextSplitter）
    
    文章原文：采用固定长度分割文档，每 300 个字分一个块，但如果采用固定的字数分块
    可能会在中间把一些句子切分开，会影响查询的效果。我们可以再迭代一下，比如基于段落分块，
    如果段落大于 300 个字，我们再把段落拆分开，拆分的时候基于符号进行分割，比如 ,.，。等符号。
    
    RecursiveCharacterTextSplitter 会智能地按照段落、句子边界进行拆分，避免在句子中间切分。
    """
    # 读取 TXT 文件（处理中文编码）
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"知识库文件不存在：{file_path}")
    
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read().strip()
    
    if not content:
        raise ValueError("知识库文件内容为空")
    
    print(f"📚 正在使用 RecursiveCharacterTextSplitter 拆分文本...")
    print(f"   原文长度：{len(content)} 字符")
    
    # 使用 langchain 的 RecursiveCharacterTextSplitter 进行文本拆分
    # 参考文章参数：chunk_size=300, chunk_overlap=20
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,          # 块的最大大小（字符数）
        chunk_overlap=CHUNK_OVERLAP,     # 块之间的目标重叠数量
        length_function=len,             # 长度计算函数
        is_separator_regex=False,        # 分隔符不使用正则表达式
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", "、", " ", ""]  # 中文分隔符优先级
    )
    
    # 拆分文本
    chunks = text_splitter.split_text(content)
    
    # 过滤空chunk
    chunks = [chunk for chunk in chunks if chunk.strip()]
    
    print(f"✅ 文本拆分完成，共拆分成 {len(chunks)} 个段落")
    print(f"   总字符数：{sum(len(c) for c in chunks)} 字符")
    print(f"   平均每段：{sum(len(c) for c in chunks) // len(chunks) if chunks else 0} 字符")
    
    # 显示前几个和最后几个段落预览，帮助验证
    for i, chunk in enumerate(chunks[:3], 1):
        preview = chunk[:80] + "..." if len(chunk) > 80 else chunk
        print(f"   段落 {i} 预览：{preview}")
    if len(chunks) > 3:
        print(f"   ...")
        for i, chunk in enumerate(chunks[-2:], len(chunks)-1):
            preview = chunk[:80] + "..." if len(chunk) > 80 else chunk
            print(f"   段落 {i} 预览：{preview}")
    
    return chunks

def build_vector_database(chunks: List[str]) -> Any:
    """
    创建/连接向量库，将文本段落转成向量存储（参考文章方式：明确指定 schema 和向量维度）
    
    文章原文：
    1. 首先通过 schema = pa.schema 定义表的结构
    2. 需要明确指定向量的维度，否则在搜索的时候会报错
    3. 然后使用 encode 之后的 embedding 数据和原始文本数据，组装数据为符合数据表结构的格式，然后插入到数据表中
    """
    # 1. 创建向量库目录（自动创建，无需手动建）
    os.makedirs(VECTOR_DB_SAVE_PATH, exist_ok=True)
    
    # 2. 连接 LanceDB
    db = lancedb.connect(VECTOR_DB_SAVE_PATH)
    
    # 3. 加载嵌入模型（首次运行自动下载，BAAI/bge-m3 约 1.5GB，后续复用）
    global _embed_model, _device
    if _embed_model is None:
        print(f"📥 正在加载嵌入模型 {EMBED_MODEL}（首次运行需下载，耐心等待...）")
        try:
            # 确定设备：优先使用 GPU
            if _device is None:
                _device = "cuda" if torch.cuda.is_available() else "cpu"
                if _device == "cuda":
                    gpu_count = torch.cuda.device_count()
                    print(f"✅ 检测到 {gpu_count} 个 GPU，使用设备: {_device}")
                    for i in range(gpu_count):
                        print(f"   GPU {i}: {torch.cuda.get_device_name(i)}")
                else:
                    print(f"⚠️ 未检测到 GPU，使用 CPU")
            
            # 加载模型到指定设备（支持离线模式和镜像站）
            try:
                # 首先尝试从本地缓存加载
                cache_base = os.environ.get("HUGGINGFACE_HUB_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))
                model_cache_dir = os.path.join(cache_base, "hub", f"models--{EMBED_MODEL.replace('/', '--')}")
                
                # 可能的模型路径列表（按优先级）
                # 优先级1：直接目录（脚本下载方式，文件都在这里）
                # 优先级2：snapshots 目录（标准 Hugging Face 缓存，但可能是符号链接）
                possible_paths = []
                
                # 1. 优先检查直接下载的路径（脚本下载方式，pytorch_model.bin 实际在这里）
                if os.path.exists(model_cache_dir):
                    # 检查关键文件：pytorch_model.bin 或 model.safetensors
                    has_model_file = (
                        os.path.exists(os.path.join(model_cache_dir, "pytorch_model.bin")) or
                        os.path.exists(os.path.join(model_cache_dir, "model.safetensors"))
                    )
                    if os.path.exists(os.path.join(model_cache_dir, "config.json")) and has_model_file:
                        possible_paths.append(model_cache_dir)
                        print(f"📁 发现模型目录（直接路径）: {model_cache_dir}")
                    
                    # 2. 检查 snapshots 目录（标准 Hugging Face 缓存结构，可能只是符号链接）
                    snapshots_dir = os.path.join(model_cache_dir, "snapshots")
                    if os.path.exists(snapshots_dir):
                        for snapshot in os.listdir(snapshots_dir):
                            snapshot_path = os.path.join(snapshots_dir, snapshot)
                            if os.path.isdir(snapshot_path):
                                # 检查是否有实际文件（不是符号链接）
                                has_real_file = (
                                    os.path.exists(os.path.join(snapshot_path, "pytorch_model.bin")) and
                                    not os.path.islink(os.path.join(snapshot_path, "pytorch_model.bin"))
                                ) or os.path.exists(os.path.join(snapshot_path, "model.safetensors"))
                                if os.path.exists(os.path.join(snapshot_path, "config.json")) and has_real_file:
                                    possible_paths.append(snapshot_path)
                                    print(f"📁 发现模型目录（snapshot）: {snapshot_path}")
                
                # 3. 尝试加载模型（按优先级顺序）
                model_loaded = False
                for model_path in possible_paths:
                    # 检查关键文件是否存在
                    config_exists = os.path.exists(os.path.join(model_path, "config.json"))
                    model_file_exists = (
                        os.path.exists(os.path.join(model_path, "pytorch_model.bin")) or
                        os.path.exists(os.path.join(model_path, "model.safetensors"))
                    )
                    
                    if config_exists and model_file_exists:
                        try:
                            print(f"🔍 尝试从路径加载模型: {model_path}")
                            
                            # PyTorch 2.6+ 可以直接使用 pytorch_model.bin，无需额外检查
                            pytorch_model = os.path.join(model_path, "pytorch_model.bin")
                            safetensors_file = os.path.join(model_path, "model.safetensors")
                            
                            # 检查模型文件格式并显示信息
                            if os.path.exists(safetensors_file):
                                print(f"✅ 使用 safetensors 格式（更安全，加载更快）")
                            elif os.path.exists(pytorch_model):
                                model_size = os.path.getsize(pytorch_model)
                                model_size_gb = model_size / (1024**3)
                                print(f"✅ 使用 pytorch_model.bin 格式（PyTorch 2.6+ 支持）")
                                print(f"📊 模型文件大小: {model_size_gb:.2f} GB")
                            
                            # 加载模型（PyTorch 2.6+ 可以直接加载）
                            _embed_model = SentenceTransformer(model_path, device=_device)
                            print(f"✅ 成功从本地缓存加载模型（路径: {model_path}）")
                            
                            model_loaded = True
                            break
                        except Exception as load_error:
                            error_msg = str(load_error)
                            print(f"⚠️  路径 {model_path} 加载失败: {error_msg[:200]}...")
                            if "torch.load" in error_msg or "CVE-2025-32434" in error_msg:
                                print(f"💡 PyTorch 版本问题：当前版本 {torch.__version__}，需要 >= 2.6.0")
                                print(f"   升级命令：pip install 'torch>=2.6.0' --upgrade --index-url https://download.pytorch.org/whl/cu121")
                            continue
                
                # 如果本地加载失败，尝试在线下载
                if not model_loaded:
                    print(f"📥 本地模型未找到或加载失败，从镜像站下载模型: {EMBED_MODEL}")
                    _embed_model = SentenceTransformer(EMBED_MODEL, device=_device)
                    print(f"✅ 模型下载并加载到设备: {_device}")
            except Exception as download_error:
                print(f"⚠️ 模型加载失败: {download_error}")
                print(f"💡 提示：可以使用手动下载脚本先下载模型")
                raise
        except Exception as e:
            error_msg = str(e)
            if "torch" in error_msg.lower() or "_C" in error_msg:
                raise RuntimeError(
                    f"❌ PyTorch 导入失败！请执行以下命令修复：\n"
                    f"   1. 如果是 CPU 环境：pip install 'torch>=2.6.0' --index-url https://download.pytorch.org/whl/cpu\n"
                    f"   2. 如果有 CUDA 12.1：pip install 'torch>=2.6.0' --index-url https://download.pytorch.org/whl/cu121\n"
                    f"   3. 或者先卸载重装：pip uninstall torch torchvision torchaudio -y && pip install 'torch>=2.6.0' --index-url https://download.pytorch.org/whl/cu121\n"
                    f"原始错误：{error_msg}"
                )
            else:
                raise
    
    # 4. 检查向量表是否已存在（避免重复创建）
    table_name = "knowledge_table"
    if table_name in db.table_names():
        print(f"✅ 向量表 {table_name} 已存在，直接连接")
        table = db.open_table(table_name)
        # 重建 BM25 索引（从表中读取数据）
        _load_bm25_index_from_table(table)
        return table
    
    # 5. 将文本段落转成向量（批量处理，提高效率，GPU 使用更大 batch_size）
    # _device 已在函数开头声明为 global，此处直接使用
    batch_size = 128 if _device == "cuda" else 32  # GPU 使用更大批量以充分利用并行能力
    print(f"🔄 正在将文本转成向量（使用 {EMBED_MODEL}，向量维度 {VECTOR_DIMENSION}，设备: {_device}，批量: {batch_size}）...")
    embeddings = _embed_model.encode(chunks, batch_size=batch_size, show_progress_bar=True, device=_device)
    
    # 验证向量维度
    if len(embeddings) > 0 and embeddings[0].shape[0] != VECTOR_DIMENSION:
        actual_dim = embeddings[0].shape[0]
        raise ValueError(
            f"向量维度不匹配！期望维度 {VECTOR_DIMENSION}，实际维度 {actual_dim}。"
            f"请检查 EMBED_MODEL 和 VECTOR_DIMENSION 配置是否正确。"
        )
    
    # 6. 定义 Schema（参考文章方式：明确指定向量维度，非常重要！）
    # 文章原文：指定vector的长度非常非常重要！直接指定长度，一定要指定长度，否则搜索的时候会报错
    schema = pa.schema([
        pa.field("id", pa.int64()),
        pa.field("content", pa.string()),  # 原始文本内容
        pa.field("vector", pa.list_(pa.float32(), list_size=VECTOR_DIMENSION))  # 向量字段，必须指定长度
    ])
    
    # 7. 构造向量库数据（参考文章方式：组装数据为符合数据表结构的格式）
    # 文章原文：使用 encode 之后的 embedding 数据和原始文本数据，组装数据为符合数据表结构的格式
    data = [
        {
            "id": i,
            "content": chunks[i],
            "vector": embeddings[i].tolist()  # 转换为列表格式
        }
        for i in range(len(chunks))
    ]
    
    # 8. 创建向量表并插入数据（使用指定 schema）
    print(f"📊 正在创建向量表并插入数据（共 {len(chunks)} 条）...")
    table = db.create_table(table_name, data=data, schema=schema, mode="overwrite")
    print(f"✅ 向量数据库搭建完成！共存储 {len(chunks)} 个向量（维度：{VECTOR_DIMENSION}）")
    
    # 9. 构建 BM25 索引（用于关键词检索，保留混合检索功能）
    global _bm25_index, _all_chunks
    _all_chunks = chunks.copy()
    try:
        from rank_bm25 import BM25Okapi
        import jieba  # 中文分词（可选，提升BM25效果）
        
        # 对中文文本进行分词处理，提升 BM25 检索效果
        # 如果没有 jieba，使用简单的字符分割
        try:
            tokenized_chunks = [list(jieba.cut(chunk)) for chunk in chunks]
            print("📝 使用 jieba 分词构建 BM25 索引...")
        except:
            # 如果没有安装 jieba，使用简单的字符分割（效果较差）
            tokenized_chunks = [[char for char in chunk if char.strip()] for chunk in chunks]
            print("📝 使用字符分割构建 BM25 索引（建议安装 jieba 提升效果）...")
        
        _bm25_index = BM25Okapi(tokenized_chunks)
        print(f"✅ BM25 索引构建完成，共 {len(chunks)} 个段落")
    except ImportError:
        print("⚠️ rank-bm25 未安装，跳过 BM25 索引构建（将仅使用向量检索）")
        _bm25_index = None
    except Exception as e:
        print(f"⚠️ BM25 索引构建失败: {e}，将仅使用向量检索")
        _bm25_index = None
    
    return table

def _hybrid_search(question: str, table: Any, top_k: int = TOP_K) -> List[str]:
    """
    混合检索：BM25 + 向量搜索
    结合语义相似度（向量）和关键词匹配（BM25），提高检索准确率和召回率
    """
    import hashlib
    
    # 检查查询缓存
    query_hash = hashlib.md5(question.encode('utf-8')).hexdigest()
    global _query_cache
    if query_hash in _query_cache:
        print(f"💾 使用缓存结果（查询：{question[:30]}...）")
        return _query_cache[query_hash]
    
    results_list = []
    
    # 1. 向量检索（语义相似度）
    global _embed_model, _device
    if _embed_model is None:
        try:
            # 确定设备：优先使用 GPU
            if _device is None:
                _device = "cuda" if torch.cuda.is_available() else "cpu"
                if _device == "cuda":
                    print(f"✅ 检测到 {torch.cuda.device_count()} 个 GPU，使用设备: {_device}")
                else:
                    print(f"⚠️ 未检测到 GPU，使用 CPU")
            
            # 加载模型到指定设备
            _embed_model = SentenceTransformer(EMBED_MODEL, device=_device)
        except Exception as e:
            error_msg = str(e)
            if "torch" in error_msg.lower() or "_C" in error_msg:
                raise RuntimeError(
                    f"❌ PyTorch 导入失败！请检查 PyTorch 安装。"
                ) from e
            else:
                raise
    
    # 使用 GPU 编码查询向量
    question_vector = _embed_model.encode(question, device=_device).tolist()
    
    # 验证查询向量维度
    if len(question_vector) != VECTOR_DIMENSION:
        raise ValueError(
            f"查询向量维度错误！期望维度 {VECTOR_DIMENSION}，实际维度 {len(question_vector)}"
        )
    
    # 文章原文：self.table.search(query_vector).limit(top_k)
    vector_results = table.search(question_vector)\
        .limit(top_k)\
        .to_pandas()
    vector_chunks = vector_results["content"].tolist()
    results_list.extend([(chunk, "vector", i) for i, chunk in enumerate(vector_chunks)])
    print(f"📊 向量检索找到 {len(vector_chunks)} 个结果")
    
    # 2. BM25 检索（关键词匹配）
    global _bm25_index, _all_chunks
    bm25_chunks = []
    if _bm25_index is not None and _all_chunks:
        try:
            import jieba
            # 对查询进行分词
            try:
                tokenized_query = list(jieba.cut(question))
            except:
                tokenized_query = [char for char in question if char.strip()]
        except ImportError:
            # 如果没有 jieba，使用简单字符分割
            tokenized_query = [char for char in question if char.strip()]
        
        # 计算 BM25 分数
        bm25_scores = _bm25_index.get_scores(tokenized_query)
        
        # 获取 Top K 个结果
        top_indices = sorted(range(len(bm25_scores)), key=lambda i: -bm25_scores[i])[:top_k]
        bm25_chunks = [_all_chunks[i] for i in top_indices if bm25_scores[i] > 0]
        results_list.extend([(chunk, "bm25", i) for i, chunk in enumerate(bm25_chunks)])
        print(f"📊 BM25 检索找到 {len(bm25_chunks)} 个结果")
    
    # 3. 合并去重（优先保留向量检索结果）
    seen_chunks = set()
    final_results = []
    
    # 先添加向量检索结果
    for chunk, method, idx in results_list:
        if method == "vector" and chunk not in seen_chunks:
            final_results.append(chunk)
            seen_chunks.add(chunk)
    
    # 再添加 BM25 检索结果（去重）
    for chunk, method, idx in results_list:
        if method == "bm25" and chunk not in seen_chunks:
            final_results.append(chunk)
            seen_chunks.add(chunk)
    
    # 限制返回数量
    final_results = final_results[:top_k * 2]  # 返回稍多结果供后续筛选
    
    # 缓存结果（最多缓存100个查询）
    if len(_query_cache) < 100:
        _query_cache[query_hash] = final_results[:top_k]
    
    print(f"✅ 混合检索完成，返回 {len(final_results[:top_k])} 个去重后的结果")
    return final_results[:top_k]


def retrieve_relevant_content(question: str, table: Any) -> List[str]:
    """根据问题检索向量库中最相关的段落（混合检索版本）"""
    if table is None:
        return []
    
    # 查询扩展：针对特定问题类型进行关键词扩展，提高检索准确率
    expanded_question = question
    import re
    
    # 提取核心主题词
    core_keywords = []
    if '创新创业' in question and '奖学金' in question:
        core_keywords.append('创新创业奖学金')
        if re.search(r'等级|等次|级别|多少.*等', question):
            core_keywords.extend(['特等奖', '一等奖', '二等奖', '三等奖', '奖励等级'])
    if '国家奖学金' in question and '励志' not in question and '创新创业' not in question:
        core_keywords.append('国家奖学金')
    if '国家励志' in question:
        core_keywords.append('国家励志奖学金')
    if '国家助学金' in question:
        core_keywords.append('国家助学金')
    if '生源地' in question or ('助学贷款' in question and '生源地' in question):
        core_keywords.append('生源地信用助学贷款')
    
    # 适度扩展查询
    if re.search(r'等级|等次|级别|分.*等', question):
        if core_keywords:
            expanded_question = f"{question} {' '.join(core_keywords)} 等级 等次"
        else:
            expanded_question = f"{question} 特等 一等 二等 三等 特等奖 一等奖 二等奖 三等奖"
    
    if core_keywords and not any(kw in question for kw in core_keywords):
        expanded_question = f"{question} {' '.join(core_keywords)}"
    
    print(f"🔍 正在检索与问题相关的 {TOP_K} 个段落...")
    print(f"   原始问题：{question}")
    if expanded_question != question:
        print(f"   扩展查询：{expanded_question}")
    
    # 使用混合检索
    relevant_chunks = _hybrid_search(expanded_question, table, top_k=TOP_K)
    
    # 输出检索结果预览
    for i, chunk in enumerate(relevant_chunks, 1):
        chunk_preview = chunk[:150] + "..." if len(chunk) > 150 else chunk
        print(f"相关段落 {i}：{chunk_preview}")
    
    return relevant_chunks

def call_ollama_with_context(question: str, relevant_chunks: List[str], model: Optional[str] = None) -> str:
    """拼接上下文+问题，调用 Ollama 生成答案"""
    # 拼接上下文（让 Ollama 基于知识库回答，不编造信息）
    context = "\n\n".join([f"【相关知识】{chunk}" for chunk in relevant_chunks])
    prompt = f"""规则：
1. 优先使用提供的【相关知识】内容来回答用户问题；
2. 若【相关知识】中没有相关信息，请先回答"抱歉，知识库中没有相关信息，我将根据自己的模型推理继续回答用户的问题"，然后换行，根据自己的模型推理继续回答用户的问题。

请根据相关知识优先回答用户的问题，提供全面、准确、有条理的回答。如果知识库中没有相关信息，请先说明，然后用自己的知识继续回答。

【相关知识】：
{context}

用户问题：
{question}
"""
    
    # 调用 Ollama 模型（自动使用服务器 GPU，无需额外配置）
    use_model = (model or OLLAMA_MODEL_NAME).strip()
    print(f"🤖 正在调用 Ollama 模型 {use_model} 生成答案...")
    try:
        response = ollama.chat(
            model=use_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1  # 低温度=更严谨，避免瞎编
        )
        return response["message"]["content"].strip()
    except Exception as e:
        return f"❌ 模型调用失败：{str(e)}"


# -------------------------- FastAPI 服务与接口 --------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """服务生命周期管理（替代已废弃的 on_event）"""
    # 启动时执行
    try:
        print("🚀 服务启动：尝试连接已存在的向量库…")
        
        # 显示 GPU 信息（不加载模型，只是检测）
        try:
            if torch.cuda.is_available():
                gpu_count = torch.cuda.device_count()
                print(f"✅ 检测到 {gpu_count} 个 GPU 可用")
                for i in range(gpu_count):
                    print(f"   GPU {i}: {torch.cuda.get_device_name(i)}")
                print(f"   PyTorch 版本: {torch.__version__}")
                
                # 检查 PyTorch 版本兼容性（已适配 2.6+）
                torch_version = torch.__version__.split('+')[0]
                from packaging import version
                if version.parse(torch_version) >= version.parse("2.6.0"):
                    print(f"✅ PyTorch 版本兼容（>= 2.6.0，支持安全加载 pytorch_model.bin）")
                else:
                    print(f"⚠️  警告：PyTorch {torch.__version__} 版本过低，建议升级到 >= 2.6.0")
            else:
                print(f"⚠️ 未检测到 GPU，将使用 CPU")
                print(f"   PyTorch 版本: {torch.__version__}")
        except Exception as gpu_error:
            print(f"⚠️ GPU 检测失败: {gpu_error}")
        
        global _vector_table, _bm25_index, _all_chunks
        _vector_table = _open_vector_table_if_exists()
        if _vector_table is not None:
            print("✅ 已连接现有向量库")
            if _bm25_index is not None:
                print(f"✅ BM25 索引已加载，共 {len(_all_chunks)} 个段落")
        else:
            print("ℹ️ 未发现现有向量库，问答将退化为直答模式（无检索）")
            print("💡 提示：调用 /api/build 接口构建向量库")
    except Exception as e:
        print(f"⚠️ 启动阶段忽略错误：{e}")
    
    yield  # 服务运行期间
    
    # 关闭时执行（如果需要清理资源）
    print("🛑 服务正在关闭...")

app = FastAPI(title="Policy Vector QA API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str
    top_k: Optional[int] = None
    history: Optional[List[dict]] = None
    model: Optional[str] = None


def _ensure_vector_table() -> Any:
    """确保 _vector_table 已就绪，不存在则从磁盘打开或重建。"""
    global _vector_table
    # 如已在内存缓存，直接返回
    if _vector_table is not None:
        return _vector_table

    # 连接数据库
    os.makedirs(VECTOR_DB_SAVE_PATH, exist_ok=True)
    db = lancedb.connect(VECTOR_DB_SAVE_PATH)
    table_name = "knowledge_table"

    # 如表存在则直接打开
    if table_name in db.table_names():
        print(f"✅ 向量表 {table_name} 已存在，直接连接")
        _vector_table = db.open_table(table_name)
        return _vector_table

    # 不存在则构建
    chunks = load_and_split_text(TXT_KNOWLEDGE_PATH)
    _vector_table = build_vector_database(chunks)
    return _vector_table




@app.get("/api/health")
def health() -> dict:
    exists_knowledge = os.path.exists(TXT_KNOWLEDGE_PATH)
    db_dir_exists = os.path.exists(VECTOR_DB_SAVE_PATH)
    table_ready = _vector_table is not None
    table_exists = _vector_table_exists()
    return {
        "status": "ok",
        "knowledge_path": TXT_KNOWLEDGE_PATH,
        "knowledge_exists": exists_knowledge,
        "vector_db_path": VECTOR_DB_SAVE_PATH,
        "vector_table_ready": table_ready,
        "vector_table_exists": table_exists,
        "ollama_model": OLLAMA_MODEL_NAME,
        "embed_model": EMBED_MODEL,
        "vector_dimension": VECTOR_DIMENSION,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "top_k": TOP_K,
    }


@app.post("/api/build")
def api_build() -> dict:
    """
    重建/覆盖向量库（读取 TXT、编码、写入 LanceDB）。
    优化：使用 GPU 批量处理，提升速度。
    """
    import time
    start_time = time.time()
    
    try:
        if not os.path.exists(TXT_KNOWLEDGE_PATH):
            raise HTTPException(status_code=404, detail=f"知识库文件不存在：{TXT_KNOWLEDGE_PATH}")

        # 强制重建：先删除已存在的向量表（如果有）
        os.makedirs(VECTOR_DB_SAVE_PATH, exist_ok=True)
        db = lancedb.connect(VECTOR_DB_SAVE_PATH)
        table_name = "knowledge_table"
        if table_name in db.table_names():
            print(f"🗑️ 删除已存在的向量表 {table_name}，准备重建...")
            db.drop_table(table_name)

        # 步骤1：拆分文本（通常很快）
        step1_start = time.time()
        chunks = load_and_split_text(TXT_KNOWLEDGE_PATH)
        step1_time = time.time() - step1_start
        print(f"⏱️ 文本拆分耗时: {step1_time:.2f} 秒")

        # 步骤2：构建向量库（这是最慢的部分，会使用 GPU 加速）
        step2_start = time.time()
        table = build_vector_database(chunks)
        step2_time = time.time() - step2_start
        print(f"⏱️ 向量化耗时: {step2_time:.2f} 秒")

        global _vector_table
        _vector_table = table
        
        total_time = time.time() - start_time
        print(f"✅ 向量库构建完成，总耗时: {total_time:.2f} 秒")
        
        return {
            "success": True, 
            "chunks": len(chunks), 
            "message": f"向量库重建完成，共 {len(chunks)} 个段落",
            "time_stats": {
                "text_split_time": f"{step1_time:.2f}s",
                "vectorization_time": f"{step2_time:.2f}s",
                "total_time": f"{total_time:.2f}s"
            }
        }
    except HTTPException:
        raise
    except Exception as e:
        error_detail = str(e)
        print(f"❌ 构建失败: {error_detail}")
        raise HTTPException(status_code=500, detail=f"构建向量库失败：{error_detail}")


@app.post("/api/upload_knowledge")
def upload_knowledge(file: UploadFile = File(...)) -> dict:
    """上传最新TXT知识文件，覆盖保存到 TXT_KNOWLEDGE_PATH。
    注意：上传后不会自动构建，需要再调用 /api/build 重建向量库。
    """
    try:
        filename = file.filename or ""
        if not filename.lower().endswith(".txt"):
            raise HTTPException(status_code=400, detail="仅支持上传 .txt 文件")

        os.makedirs(os.path.dirname(TXT_KNOWLEDGE_PATH), exist_ok=True)

        content = file.file.read()
        if not content:
            raise HTTPException(status_code=400, detail="文件内容为空")

        # 简单大小限制（例如 5MB），可按需调整
        if len(content) > 5 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="文件过大，限制为 5MB 以内")

        with open(TXT_KNOWLEDGE_PATH, "wb") as f:
            f.write(content)

        return {
            "success": True,
            "saved_path": TXT_KNOWLEDGE_PATH,
            "message": "上传成功，请调用 /api/build 重建向量库"
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"上传失败：{e}")


@app.post("/api/ask")
def api_ask(data: AskRequest) -> dict:
    """基于向量检索 + Ollama 的问答接口。"""
    question = (data.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="question 不能为空")

    # 支持临时覆盖 TopK
    global TOP_K
    orig_top_k = TOP_K
    try:
        if data.top_k and isinstance(data.top_k, int) and data.top_k > 0:
            TOP_K = data.top_k

        table = _open_vector_table_if_exists()
        relevant = retrieve_relevant_content(question, table) if table is not None else []
        answer = call_ollama_with_context(question, relevant, model=data.model)
        return {
            "question": question,
            "relevant": relevant,
            "answer": answer,
            "model": (data.model or OLLAMA_MODEL_NAME)
        }
    finally:
        TOP_K = orig_top_k


def _build_stream_messages(question: str, relevant_chunks: List[str], history: Optional[List[dict]] = None) -> List[dict]:
    """构建带上下文的对话消息列表（用于流式输出）。"""
    # 系统提示，优先使用相关知识，没有时先用模型推理补充
    system_prompt = (
        "规则：\n"
        "1. 优先使用提供的【相关知识】内容来回答用户问题；\n"
        "2. 若【相关知识】中没有相关信息，请先回答\"抱歉，知识库中没有相关信息\"，根据自己的模型推理继续回答用户的问题。\n\n"
        "请根据相关知识优先回答用户的问题，提供全面、准确、有条理的回答。如果知识库中没有相关信息，请先说明，然后用自己的知识继续回答。"
    )
    messages = [{"role": "system", "content": system_prompt}]

    # 合法化历史消息（只保留 role/content）
    if history:
        for msg in history[-10:]:
            role = msg.get("role")
            content = msg.get("content")
            if role in ("user", "assistant") and isinstance(content, str) and content.strip():
                messages.append({"role": role, "content": content.strip()})

    # 追加当前查询，拼接相关知识
    context = "\n\n".join([f"【相关知识】{chunk}" for chunk in relevant_chunks])
    user_prompt = f"【相关知识】\n{context}\n\n用户问题：\n{question}"
    messages.append({"role": "user", "content": user_prompt})
    return messages


def _stream_ollama_chat(messages: List[dict], model_name: Optional[str] = None):
    """Ollama 流式输出生成器，包装为SSE数据。"""
    try:
        use_model = (model_name or OLLAMA_MODEL_NAME).strip()
        stream = ollama.chat(model=use_model, messages=messages, stream=True, options={"temperature": 0.1})
        for chunk in stream:
            try:
                content = chunk.get("message", {}).get("content", "")
                if content:
                    yield json.dumps({"content": content, "done": False})
            except Exception:
                continue
        # 结束标记
        yield json.dumps({"content": "", "done": True})
    except Exception as e:
        yield json.dumps({"content": "", "done": True, "error": f"流式生成失败：{e}"})


@app.post("/api/ask/stream")
def api_ask_stream(data: AskRequest):
    """基于向量检索 + Ollama 的流式问答接口（SSE）。"""
    question = (data.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="question 不能为空")

    # 支持临时覆盖 TopK
    global TOP_K
    orig_top_k = TOP_K
    try:
        if data.top_k and isinstance(data.top_k, int) and data.top_k > 0:
            TOP_K = data.top_k

        table = _open_vector_table_if_exists()
        relevant = retrieve_relevant_content(question, table) if table is not None else []
        messages = _build_stream_messages(question, relevant, history=data.history)
        return EventSourceResponse(_stream_ollama_chat(messages, model_name=data.model), media_type="text/event-stream")
    finally:
        TOP_K = orig_top_k

def main():
    # 作为独立服务运行
    uvicorn.run(app, host="0.0.0.0", port=8899)

if __name__ == "__main__":
    main()