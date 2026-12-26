"""The full RAG chain in the terminal. Uses its own collection. Run with: python -m checks.check_rag"""
import asyncio
from pathlib import Path

from app.core.document_processor import DocumentProcessor
from app.core.rag_chain import RagChain


async def main():
    path, chain = Path("sample/returns-and-refunds.md"), RagChain()
    chain.vs.collection = "check_rag"
    await chain.vs.add_documents(await DocumentProcessor().process(path.read_bytes(), path.name, ".md"))
    for question in ("How many days do I have to return a phone?", "Does CoreMart have a shop in Dubai?"):
        result = await chain.invoke(question, enable_evaluation=True)
        print("Q:", question)
        print("A:", result["answer"])
        print("Faithfulness:", result["evaluation"].faithfulness, "\n")
    await chain.vs.delete_collection()


asyncio.run(main())
