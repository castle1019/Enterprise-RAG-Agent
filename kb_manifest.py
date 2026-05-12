# kb_manifest.py
import os, json, hashlib, time

MANIFEST_PATH = os.path.join("storage", "manifest.json")

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def doc_id_from_path(path: str) -> str:
    # 用相对路径作为 doc_id：稳定、可解释、易删除
    return os.path.normpath(path).replace("\\", "/")

def load_manifest() -> dict:
    if not os.path.exists(MANIFEST_PATH):
        return {"version": 1, "docs": {}}
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def save_manifest(m: dict) -> None:
    os.makedirs(os.path.dirname(MANIFEST_PATH), exist_ok=True)
    tmp = MANIFEST_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(m, f, ensure_ascii=False, indent=2)
    os.replace(tmp, MANIFEST_PATH)

def fingerprint(path: str) -> dict:
    st = os.stat(path)
    return {
        "sha256": sha256_file(path),
        "mtime": int(st.st_mtime),
        "size": int(st.st_size),
        "updated_at": int(time.time()),
    }