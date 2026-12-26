import os
from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel
from app.api.schemas import UploadResponse, DocumentInfo, DeleteResponse
from app.core.document_processor import DocumentProcessor
from app.core.vector_store import VectorStore
from app.config import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()
ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md", ".csv"}
MAX_FILE_SIZE = 50 * 1024 * 1024


class UrlIngestRequest(BaseModel):
    url: str
    type: str = "webpage"


@router.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type '{ext}'. Allowed: {', '.join(ALLOWED_EXTENSIONS)}")
    content = await file.read()
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(413, "File too large. Maximum 50MB.")
    try:
        processor = DocumentProcessor()
        chunks = await processor.process(content, file.filename or "unknown", ext)
        vs = VectorStore()
        doc_ids = await vs.add_documents(chunks)
        logger.info(f"Uploaded '{file.filename}' -> {len(chunks)} chunks")
        return UploadResponse(message="Uploaded successfully", filename=file.filename or "unknown", chunks_created=len(chunks), document_ids=doc_ids)
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        raise HTTPException(500, f"Failed to process document: {str(e)}")


@router.post("/fetch-url", response_model=UploadResponse)
async def fetch_url(request: UrlIngestRequest):
    from urllib.parse import urlparse
    url = request.url.strip()
    parsed = urlparse(url)
    is_github = "github.com" in parsed.netloc
    try:
        if is_github:
            text, filename = await _fetch_github(url, parsed)
        elif url.lower().endswith(".pdf"):
            text, filename = await _fetch_pdf_url(url, parsed)
        else:
            text, filename = await _fetch_webpage(url, parsed)
        content = text.encode("utf-8")
        processor = DocumentProcessor()
        chunks = await processor.process(content, filename, ".txt")
        vs = VectorStore()
        doc_ids = await vs.add_documents(chunks)
        logger.info(f"Ingested URL '{url}' -> {len(chunks)} chunks")
        return UploadResponse(message="URL ingested successfully", filename=filename, chunks_created=len(chunks), document_ids=doc_ids)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"URL ingestion failed: {e}")
        raise HTTPException(500, f"Failed to ingest URL: {str(e)}")


async def _fetch_github(url, parsed):
    import httpx
    parts = parsed.path.strip("/").split("/")
    if len(parts) < 2:
        raise HTTPException(400, "Invalid GitHub URL")
    owner, repo = parts[0], parts[1]
    branch = parts[3] if len(parts) > 3 and parts[2] == "tree" else "main"
    subpath = "/".join(parts[4:]) if len(parts) > 4 else ""
    filename = f"{owner}_{repo}.txt"
    texts = []
    readable_exts = {".md",".txt",".rst",".py",".js",".ts",".go",".java",".yaml",".yml",".json",".toml"}
    async with httpx.AsyncClient(timeout=30) as client:
        api_url = f"https://api.github.com/repos/{owner}/{repo}/git/trees/{branch}?recursive=1"
        r = await client.get(api_url, headers={"Accept": "application/vnd.github.v3+json"})
        if r.status_code == 404:
            raise HTTPException(404, f"Repo '{owner}/{repo}' not found or private.")
        if r.status_code == 403:
            raise HTTPException(429, "GitHub API rate limit. Try again later.")
        tree = r.json().get("tree", [])
        files = [f for f in tree if f["type"]=="blob" and any(f["path"].endswith(e) for e in readable_exts) and (not subpath or f["path"].startswith(subpath))][:40]
        if not files:
            raise HTTPException(404, "No readable files found.")
        for f in files:
            raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{f['path']}"
            try:
                resp = await client.get(raw_url)
                if resp.status_code == 200:
                    texts.append(f"### File: {f['path']}\n\n{resp.text}\n")
            except Exception:
                pass
    if not texts:
        raise HTTPException(500, "Could not fetch any file content.")
    return "\n\n---\n\n".join(texts), filename


async def _fetch_webpage(url, parsed):
    import httpx
    filename = (parsed.netloc + parsed.path).replace("/","_").strip("_") + ".txt"
    if not filename or filename == ".txt":
        filename = "webpage.txt"
    async with httpx.AsyncClient(timeout=20, follow_redirects=True) as client:
        r = await client.get(url, headers={"User-Agent": "RagForge/1.0"})
        if r.status_code != 200:
            raise HTTPException(r.status_code, f"HTTP {r.status_code}")
        text = _strip_html(r.text) if "html" in r.headers.get("content-type","") else r.text
    return text, filename


async def _fetch_pdf_url(url, parsed):
    import httpx, io, pypdf
    filename = parsed.path.split("/")[-1] or "document.pdf"
    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
        r = await client.get(url)
        if r.status_code != 200:
            raise HTTPException(r.status_code, f"HTTP {r.status_code}")
    reader = pypdf.PdfReader(io.BytesIO(r.content))
    pages = [f"[Page {i+1}]\n{p.extract_text()}" for i,p in enumerate(reader.pages) if p.extract_text()]
    return "\n\n".join(pages), filename.replace(".pdf",".txt")


def _strip_html(html):
    import re
    html = re.sub(r"<(script|style|nav|footer|header)[^>]*>.*?</\1>"," ",html,flags=re.DOTALL|re.IGNORECASE)
    html = re.sub(r"<[^>]+>"," ",html)
    html = html.replace("&amp;","&").replace("&lt;","<").replace("&gt;",">").replace("&nbsp;"," ").replace("&#39;","'").replace("&quot;",'"')
    html = re.sub(r"\s{3,}","\n\n",html)
    return html.strip()


@router.get("/info", response_model=DocumentInfo)
async def get_collection_info():
    try:
        vs = VectorStore()
        info = await vs.get_collection_info()
        return DocumentInfo(collection_name=settings.COLLECTION_NAME, total_vectors=info.get("total_vectors",0), embedding_model=settings.EMBEDDING_MODEL, chunk_size=settings.CHUNK_SIZE, chunk_overlap=settings.CHUNK_OVERLAP)
    except Exception as e:
        raise HTTPException(500, f"Failed to get info: {str(e)}")


@router.delete("/collection", response_model=DeleteResponse)
async def delete_collection():
    try:
        vs = VectorStore()
        await vs.delete_collection()
        return DeleteResponse(message="Collection deleted successfully", collection_name=settings.COLLECTION_NAME)
    except Exception as e:
        raise HTTPException(500, f"Failed to delete: {str(e)}")
