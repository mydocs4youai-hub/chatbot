"""Local RAG chatbot: FastAPI + Ollama. Run: python app.py -> http://localhost:8000"""
import json, os, re
from pathlib import Path

import httpx
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

OLLAMA = os.getenv("OLLAMA_URL", "http://localhost:11434")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
TOP_K = int(os.getenv("TOP_K", "4"))
CHUNK, STEP = 800, 650  # characters per chunk, and stride (overlap = 150)

BASE = Path(__file__).parent
DOCS, DATA = BASE / "docs", BASE / "data"
DOCS.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
INDEX_FILE = DATA / "index.json"
EXTS = {".txt", ".md", ".pdf"}

app = FastAPI()
index = {"files": {}, "chunks": []}  # chunks: {file, text, vec}
matrix = None  # normalized embeddings, one row per chunk


# ---------- indexing ----------
def rebuild_matrix():
    global matrix
    if not index["chunks"]:
        matrix = None
        return
    m = np.array([c["vec"] for c in index["chunks"]], dtype=np.float32)
    matrix = m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-9)


def save_index():
    INDEX_FILE.write_text(json.dumps(index))


def read_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk_text(text: str):
    text = re.sub(r"\s+", " ", text).strip()
    out, i = [], 0
    while i < len(text):
        end = min(i + CHUNK, len(text))
        if end < len(text):  # snap to a word boundary
            sp = text.rfind(" ", i, end)
            end = sp if sp > i else end
        out.append(text[i:end].strip())
        if end >= len(text):
            break
        i = max(end - (CHUNK - STEP), i + 1)
    return [c for c in out if c]


def embed(texts):
    vecs = []
    with httpx.Client(timeout=300) as c:
        for i in range(0, len(texts), 16):
            r = c.post(f"{OLLAMA}/api/embed", json={"model": EMBED_MODEL, "input": texts[i:i + 16]})
            r.raise_for_status()
            vecs += r.json()["embeddings"]
    return vecs


def ingest(path: Path):
    stamp = path.stat().st_mtime
    if index["files"].get(path.name) == stamp:
        return
    index["chunks"] = [c for c in index["chunks"] if c["file"] != path.name]
    pieces = chunk_text(read_text(path))
    if pieces:
        for t, v in zip(pieces, embed(pieces)):
            index["chunks"].append({"file": path.name, "text": t, "vec": v})
    index["files"][path.name] = stamp


def sync_docs():
    if INDEX_FILE.exists():
        index.update(json.loads(INDEX_FILE.read_text()))
    present = {p.name for p in DOCS.iterdir() if p.suffix.lower() in EXTS}
    for name in list(index["files"]):
        if name not in present:
            index["files"].pop(name)
            index["chunks"] = [c for c in index["chunks"] if c["file"] != name]
    for name in sorted(present):
        try:
            print(f"indexing {name}")
            ingest(DOCS / name)
        except Exception as e:
            print(f"  skipped {name}: {e}")
    save_index(); rebuild_matrix()


@app.on_event("startup")
def startup():
    sync_docs()


# ---------- routes ----------
@app.get("/")
def home():
    return FileResponse(BASE / "index.html")


@app.get("/api/docs")
def list_docs():
    counts = {}
    for c in index["chunks"]:
        counts[c["file"]] = counts.get(c["file"], 0) + 1
    return [{"name": n, "chunks": counts.get(n, 0)} for n in sorted(index["files"])]


@app.post("/api/upload")
def upload(file: UploadFile):
    name = Path(file.filename).name
    if Path(name).suffix.lower() not in EXTS:
        raise HTTPException(400, "Use a .txt, .md or .pdf file.")
    path = DOCS / name
    path.write_bytes(file.file.read())
    try:
        ingest(path); save_index(); rebuild_matrix()
    except httpx.HTTPError as e:
        raise HTTPException(502, f"Embedding failed. Is Ollama running with '{EMBED_MODEL}'? ({e})")
    return {"ok": True}


@app.delete("/api/docs/{name}")
def delete_doc(name: str):
    name = Path(name).name
    (DOCS / name).unlink(missing_ok=True)
    index["files"].pop(name, None)
    index["chunks"] = [c for c in index["chunks"] if c["file"] != name]
    save_index(); rebuild_matrix()
    return {"ok": True}


class ChatReq(BaseModel):
    message: str
    history: list[dict] = []


SYSTEM = (
    "You are a helpful assistant. Answer using the numbered context passages below. "
    "Cite passages like [1] when you use them. If the context does not contain the answer, "
    "say so plainly, then answer from general knowledge only if you label it as such."
)


@app.post("/api/chat")
async def chat(req: ChatReq):
    def line(kind, data):
        return json.dumps({"type": kind, "data": data}) + "\n"

    async def gen():
        try:
            sources, context = [], ""
            if matrix is not None:
                async with httpx.AsyncClient(timeout=120) as c:
                    r = await c.post(f"{OLLAMA}/api/embed", json={"model": EMBED_MODEL, "input": [req.message]})
                    r.raise_for_status()
                q = np.array(r.json()["embeddings"][0], dtype=np.float32)
                scores = matrix @ (q / (np.linalg.norm(q) + 1e-9))
                for rank, i in enumerate(np.argsort(-scores)[:TOP_K], 1):
                    ch = index["chunks"][int(i)]
                    sources.append({"n": rank, "file": ch["file"], "score": round(float(scores[i]), 3), "text": ch["text"]})
                    context += f"[{rank}] ({ch['file']}) {ch['text']}\n\n"
                yield line("sources", sources)

            system = SYSTEM + ("\n\nContext:\n" + context if context else "\n\n(No documents are indexed yet.)")
            messages = [{"role": "system", "content": system}] + req.history[-6:] + [{"role": "user", "content": req.message}]
            async with httpx.AsyncClient(timeout=None) as c:
                async with c.stream("POST", f"{OLLAMA}/api/chat",
                                    json={"model": CHAT_MODEL, "messages": messages, "stream": True}) as resp:
                    if resp.status_code != 200:
                        yield line("error", f"Ollama returned {resp.status_code}. Run: ollama pull {CHAT_MODEL}")
                        return
                    async for raw in resp.aiter_lines():
                        if raw:
                            tok = json.loads(raw).get("message", {}).get("content", "")
                            if tok:
                                yield line("token", tok)
        except httpx.ConnectError:
            yield line("error", f"Can't reach Ollama at {OLLAMA}. Start it with: ollama serve")
        except Exception as e:
            yield line("error", str(e))

    return StreamingResponse(gen(), media_type="application/x-ndjson")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
