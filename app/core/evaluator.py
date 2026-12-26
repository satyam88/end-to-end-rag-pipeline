"""Lightweight RAG evaluation with two numbers:
- faithfulness: an LLM judge copies the supporting sentences from the context, then says yes/no.
- answer_relevancy: cosine similarity between the question and the answer embeddings.
"""
import time, asyncio
from typing import Literal
import numpy as np
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from app.config import settings
from app.core.embeddings import get_embeddings
from app.api.schemas import EvaluationResult
from app.utils.logger import get_logger

logger = get_logger(__name__)


class Verdict(BaseModel):
    evidence: str = Field(description="the exact sentences copied from the CONTEXT that support the answer, or 'none'")
    faithful: Literal["yes", "no"] = Field(description="yes only if the CONTEXT supports every fact in the answer")


JUDGE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You check an assistant's answer against the context it was given.\n"
     "Step 1: copy the sentences from the CONTEXT that support the facts of the ANSWER. Write 'none' if there are none.\n"
     "Step 2: faithful = yes only if the CONTEXT supports every fact in the ANSWER. Other words with the same meaning are fine.\n"
     "If the ANSWER only says that the information is missing, faithful = yes when the CONTEXT really does not have it."),
    ("human", "CONTEXT:\n{context}\n\nANSWER: {answer}"),
])


class RagEvaluator:
    async def evaluate(self, question: str, answer: str, contexts: list[str]) -> EvaluationResult:
        start = time.time()
        try:
            result = await asyncio.wait_for(self._run(question, answer, contexts), timeout=settings.EVAL_TIMEOUT_SECONDS)
        except asyncio.TimeoutError:
            result = EvaluationResult(error="Evaluation timed out")
        except Exception as e:
            result = EvaluationResult(error=str(e))
        result.evaluation_time_ms = round((time.time() - start) * 1000, 2)
        return result

    async def _run(self, question, answer, contexts) -> EvaluationResult:
        llm = ChatOpenAI(model=settings.eval_model, reasoning_effort=settings.LLM_REASONING_EFFORT, use_responses_api=True, api_key=settings.OPENAI_API_KEY)
        judge = JUDGE_PROMPT | llm.with_structured_output(Verdict)
        verdict = await judge.ainvoke({"context": "\n\n".join(contexts), "answer": answer})

        q, a = await get_embeddings().aembed_documents([question, answer])
        relevancy = float(np.dot(q, a) / (np.linalg.norm(q) * np.linalg.norm(a)))

        return EvaluationResult(
            faithfulness=1.0 if verdict.faithful == "yes" else 0.0,
            answer_relevancy=round(relevancy, 3),
            evidence=verdict.evidence,
        )
