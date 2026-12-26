import io
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.config import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)

class DocumentProcessor:
    def __init__(self):
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=settings.CHUNK_SIZE, chunk_overlap=settings.CHUNK_OVERLAP, separators=["\n\n", "\n", ". ", " ", ""])

    async def process(self, content: bytes, filename: str, ext: str) -> list[Document]:
        text = await self._extract_text(content, filename, ext)
        chunks = self.splitter.create_documents([text], metadatas=[{"source": filename, "file_type": ext.lstrip(".")}])
        logger.info(f"Processed '{filename}' → {len(chunks)} chunks")
        return chunks

    async def _extract_text(self, content: bytes, filename: str, ext: str) -> str:
        if ext in (".txt", ".md"): return content.decode("utf-8", errors="replace")
        elif ext == ".pdf": return self._extract_pdf(content)
        elif ext == ".csv": return self._extract_csv(content)
        raise ValueError(f"Unsupported extension: {ext}")

    def _extract_pdf(self, content: bytes) -> str:
        import pypdf
        reader = pypdf.PdfReader(io.BytesIO(content))
        pages = [f"[Page {i+1}]\n{p.extract_text()}" for i, p in enumerate(reader.pages) if p.extract_text()]
        return "\n\n".join(pages)

    def _extract_csv(self, content: bytes) -> str:
        import csv
        reader = csv.reader(io.StringIO(content.decode("utf-8", errors="replace")))
        rows = list(reader)
        if not rows: return ""
        headers = rows[0]
        return "\n".join([", ".join(headers)] + ["; ".join(f"{h}: {v}" for h, v in zip(headers, r)) for r in rows[1:]])
