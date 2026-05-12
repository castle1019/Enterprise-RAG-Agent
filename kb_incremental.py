import os
from llama_index.core import StorageContext, load_index_from_storage, Settings
from llama_index.core.schema import Document
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-zh-v1.5")
Settings.llm = None
from kb_manifest import (
    load_manifest, save_manifest, fingerprint, doc_id_from_path
)

PERSIST_DIR = "./storage"
DATA_DIR = "./data"

def _load_index():
    sc = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
    return load_index_from_storage(sc)

def _persist(index):
    index.storage_context.persist(persist_dir=PERSIST_DIR)

def _read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def upsert_file(path: str) -> str:
    """
    新增或覆盖（内容变更则覆盖；未变更则跳过）
    返回 doc_id
    """
    m = load_manifest()
    doc_id = doc_id_from_path(path)
    fp = fingerprint(path)

    old = m["docs"].get(doc_id)
    if old and old.get("sha256") == fp["sha256"]:
        return doc_id  # 幂等：内容没变

    index = _load_index()

    # 覆盖：先删除旧 ref_doc
    if old:
        _delete_ref_doc(index, doc_id)

    text = _read_text(path)
    doc = Document(
        text=text,
        doc_id=doc_id,
        metadata={
            "doc_id": doc_id,
            "path": doc_id,
            "file_name": os.path.basename(doc_id),
        },
    )
    index.insert(doc)
    _persist(index)

    m["docs"][doc_id] = {"path": doc_id, **fp}
    save_manifest(m)
    return doc_id

def delete_doc(doc_id: str) -> None:
    m = load_manifest()
    if doc_id not in m["docs"]:
        return

    index = _load_index()
    _delete_ref_doc(index, doc_id)
    _persist(index)

    del m["docs"][doc_id]
    save_manifest(m)

def _delete_ref_doc(index, doc_id: str) -> None:
    """
    真删除：vector_store + docstore 都清理。
    正确顺序：先取 node_ids -> 删 vector -> 删 docstore ref
    """
    ds = index.storage_context.docstore
    vs = index.vector_store

    if not ds.ref_doc_exists(doc_id):
        return

    # 1) 先拿 node_ids（必须在 delete_ref_doc 前）
    node_ids = []
    try:
        info = ds.get_ref_doc_info(doc_id)
        node_ids = getattr(info, "node_ids", None) or (info.get("node_ids") if isinstance(info, dict) else None) or []
    except Exception:
        node_ids = []

    # 2) 删向量
    if node_ids:
        vs.delete_nodes(node_ids)
    else:
        # 兜底：尝试按 ref_doc_id 删除（如果该签名支持）
        try:
            vs.delete(ref_doc_id=doc_id)
        except TypeError:
            pass

    # 3) 删 docstore 的 ref_doc 映射（最后删）
    ds.delete_ref_doc(doc_id)
    
def sync_data_dir() -> dict:
    """
    扫描 ./data 做双向同步：
    - 新增/修改：upsert
    - 已从磁盘删除：delete_doc
    返回统计信息
    """
    m = load_manifest()
    known = set(m["docs"].keys())

    existing = set()
    changed = 0
    added = 0

    for root, _, files in os.walk(DATA_DIR):
        for fn in files:
            if not fn.lower().endswith((".md", ".txt", ".mdx")):
                continue
            path = os.path.join(root, fn)
            doc_id = doc_id_from_path(path)
            existing.add(doc_id)

            old = m["docs"].get(doc_id)
            fp = fingerprint(path)
            if (not old):
                upsert_file(path)
                added += 1
            elif old.get("sha256") != fp["sha256"]:
                upsert_file(path)
                changed += 1

    deleted = 0
    for doc_id in sorted(known - existing):
        delete_doc(doc_id)
        deleted += 1

    return {"added": added, "changed": changed, "deleted": deleted}