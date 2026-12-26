"""Store the sample and search it. Uses its own collection. Run with: python -m checks.check_search"""
import asyncio
from pathlib import Path

from app.core.document_processor import DocumentProcessor
from app.core.vector_store import VectorStore


async def main():
    path, vs = Path("sample/returns-and-refunds.md"), VectorStore()
    vs.collection = "check_search"
    await vs.add_documents(await DocumentProcessor().process(path.read_bytes(), path.name, ".md"))
    for doc in vs.search("How long does a UPI refund take?", k=3):
        print(doc.metadata["score"], repr(doc.page_content[:60]))
    await vs.delete_collection()


asyncio.run(main())
