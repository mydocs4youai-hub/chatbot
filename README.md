# Local RAG chatbot

Runs entirely on your machine: Ollama (LLM + embeddings), FastAPI, and a small web UI.

## Setup
1. Install Ollama from https://ollama.com and pull two models:
  
# Ubunu Host:
   ```
   #apt install python3-pip  (for Ubuntu Host)
   #curl -fsSL https://ollama.com/install.sh | sh
   ```
# Windows Host:
   Download Ollama:
   https://ollama.com/download/windows
       [OR]
   irm https://ollama.com/install.ps1 | iex
   ``` 
   ollama pull llama3.2
   ollama pull nomic-embed-text
   ```
2. Install and run:
   ```
   pip install -r requirements.txt
   python app.py
   ```
3. Open http://localhost:8000

## Using it
- Drop `.txt`, `.md` or `.pdf` files into the sidebar, or put them in the `docs/` folder and restart. Changed files are re-indexed on startup.
- Each answer lists the passages it used under "Sources".

## Options (environment variables)
`CHAT_MODEL` (default `llama3.2`), `EMBED_MODEL` (default `nomic-embed-text`), `OLLAMA_URL` (default `http://localhost:11434`), `TOP_K` (default `4`).
Example: `CHAT_MODEL=qwen2.5:7b python app.py`

## Notes
- The server binds to 127.0.0.1 only, so it isn't reachable from other machines.
- Scanned PDFs without a text layer won't index (no OCR).
- The index is a JSON file in `data/` searched with cosine similarity, which is fine for hundreds of documents. For much larger collections, swap in Chroma or FAISS.
