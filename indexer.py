import os
from llama_index.core import (
    SimpleDirectoryReader, 
    VectorStoreIndex, 
    Settings
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

print("🔧 [配置] 正在加载本地 BGE 向量模型...")

embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-zh-v1.5")
Settings.embed_model = embed_model

Settings.llm = None 

DATA_DIR = "./data"
if not os.path.exists(DATA_DIR):
    raise FileNotFoundError(f"❌ 找不到数据目录 {DATA_DIR}，请先创建并放入 txt/md 文件！")

print(f"📂 [解析] 正在读取 {DATA_DIR} 目录下的文件...")
# 亮点：限制只读取特定的后缀名，防止读取到系统隐藏文件（如 .DS_Store）或不支持的二进制文件
reader = SimpleDirectoryReader(input_dir=DATA_DIR, required_exts=[".txt", ".md", ".mdx"])
documents = reader.load_data()

for d in documents:
    if not hasattr(d, "metadata") or not isinstance(d.metadata, dict):
        d.metadata = {}
    # SimpleDirectoryReader 通常会给 file_path
    path = d.metadata.get("file_path") or d.metadata.get("path")
    if path:
        rel = os.path.normpath(path).replace("\\", "/")
        d.doc_id = rel
        d.metadata["doc_id"] = rel
        d.metadata["path"] = rel
        d.metadata["file_name"] = os.path.basename(rel)
print(f"✅ [解析] 成功读取 {len(documents)} 个文件。")

print("✂️ [切块] 正在进行语义切块 (Chunking)...")
# 【面试官必问考点】：你为什么设置 chunk_size=512，chunk_overlap=50？
# 回答：因为 BGE-small 模型的最大输入上下文长度通常是 512 tokens。
# 设置 50 的 overlap（重叠率），是为了防止文档里的一句话正好被一刀切断，导致上下午语义丢失。
text_parser = SentenceSplitter(chunk_size=512, chunk_overlap=50)
nodes = text_parser.get_nodes_from_documents(documents)
print(f"✅ [切块] 文件已被切割为 {len(nodes)} 个语义块 (Nodes)。")


# ==========================================
# 核心模块 2：向量化与持久化引擎
# ==========================================
STORAGE_DIR = "./storage"

print("🧠 [向量化] 正在提取语义向量并构建本地索引库...")
# 这里会自动调用 BGE 模型，把上面切好的 text nodes 变成一堆多维 float 数组
index = VectorStoreIndex(nodes)

print(f"💾 [落盘] 正在将向量库持久化保存至 {STORAGE_DIR} ...")
# 彻底告别内存存储！把索引结果直接写进本地硬盘。
# 下次启动服务时，直接从 ./storage ���载，做到真正的“秒级冷启动”。
index.storage_context.persist(persist_dir=STORAGE_DIR)

print("🎉 [成功] 离线物理知识库构建完毕！向量数据已安全落盘！")