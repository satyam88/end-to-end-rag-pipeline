from typing import AsyncIterator
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from app.config import settings
from app.core.vector_store import VectorStore
from app.core.evaluator import RagEvaluator
from app.api.schemas import SourceDocument
from app.utils.logger import get_logger

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are RagForge, an expert assistant that answers questions based strictly on the provided context.

Rules:
- Answer only from the context below. If the answer is not in the context, say so clearly.
- Be concise, accurate, and cite relevant details.
- Do not hallucinate or add information not present in the context.
- Write plain text, without Markdown.

Context:
{context}"""

HUMAN_PROMPT = "{question}"


class RagChain:
    def __init__(self):
        self.llm = ChatOpenAI(
            model=settings.LLM_MODEL,
            reasoning_effort=settings.LLM_REASONING_EFFORT,   # GPT-6 models use this instead of temperature
            use_responses_api=True,
            api_key=settings.OPENAI_API_KEY,
        )
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human", HUMAN_PROMPT),
        ])
        self.vs = VectorStore()

    def _format_docs(self, docs: list[Document]) -> str:
        return "\n\n---\n\n".join(
            f"[Source: {d.metadata.get('source', 'unknown')}]\n{d.page_content}"
            for d in docs
        )

    async def invoke(
        self,
        question: str,
        top_k: int = 4,
        include_sources: bool = True,
        enable_evaluation: bool = False,
    ) -> dict:
        docs = self.vs.search(question, k=top_k)                  # 1. retrieve
        context = self._format_docs(docs)                         # 2. augment

        chain = self.prompt | self.llm | StrOutputParser()
        answer = await chain.ainvoke({"context": context, "question": question})   # 3. generate

        result: dict = {"question": question, "answer": answer}

        if include_sources:
            result["sources"] = [
                SourceDocument(content=d.page_content, metadata=d.metadata)
                for d in docs
            ]

        if enable_evaluation:
            result["evaluation"] = await RagEvaluator().evaluate(
                question=question,
                answer=answer,
                contexts=[d.page_content for d in docs],
            )

        return result

    async def stream(self, question: str, top_k: int = 4) -> AsyncIterator[str]:
        docs = self.vs.search(question, k=top_k)
        context = self._format_docs(docs)

        chain = self.prompt | self.llm | StrOutputParser()
        async for token in chain.astream({"context": context, "question": question}):
            yield token
