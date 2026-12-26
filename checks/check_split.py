"""How is the sample document split? Free: no OpenAI call. Run with: python -m checks.check_split"""
import asyncio
from pathlib import Path

from app.core.document_processor import DocumentProcessor

path = Path("sample/returns-and-refunds.md")
chunks = asyncio.run(DocumentProcessor().process(path.read_bytes(), path.name, ".md"))
for i, c in enumerate(chunks, 1):
    print(f"Chunk {i}: {len(c.page_content)} characters, starts with {c.page_content[:40]!r}")
