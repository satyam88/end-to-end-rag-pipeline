from typing import AsyncIterator
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser
from langchain.schema import Document
from app.config import settings
from app.core.vector_store import VectorStore
from app.core.ragas_evaluator import RagasEvaluator
from app.api.schemas import SourceDocument, EvaluationResult
from app.utils.logger import get_logger

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are RagForge, an expert assistant that answers questions based strictly on the provided context.

Rules:
- Answer only from the context below. If the answer is not in the context, say so clearly.
- Be concise, accurate, and cite relevant details.
- Do not hallucinate or add information not present in the context.

Context:
{context}"""

HUMAN_PROMPT = "{question}"


class RagChain:
    def __init__(self):
        self.llm = ChatOpenAI(
            model=settings.LLM_MODEL,
            temperature=settings.LLM_TEMPERATURE,
            openai_api_key=settings.OPENAI_API_KEY,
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
        retriever = self.vs.as_retriever(k=top_k)
        docs = retriever.invoke(question)
        context = self._format_docs(docs)

        chain = self.prompt | self.llm | StrOutputParser()
        answer = await chain.ainvoke({"context": context, "question": question})

        result: dict = {"question": question, "answer": answer}

        if include_sources:
            result["sources"] = [
                SourceDocument(content=d.page_content, metadata=d.metadata)
                for d in docs
            ]

        if enable_evaluation:
            evaluator = RagasEvaluator()
            eval_result = await evaluator.evaluate(
                question=question,
                answer=answer,
                contexts=[d.page_content for d in docs],
            )
            result["evaluation"] = eval_result

        return result

    async def stream(self, question: str, top_k: int = 4) -> AsyncIterator[str]:
        retriever = self.vs.as_retriever(k=top_k)
        docs = retriever.invoke(question)
        context = self._format_docs(docs)

        chain = self.prompt | self.llm | StrOutputParser()
        async for token in chain.astream({"context": context, "question": question}):
            yield token
