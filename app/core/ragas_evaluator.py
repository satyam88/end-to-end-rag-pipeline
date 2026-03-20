import time, asyncio
from app.config import settings
from app.api.schemas import EvaluationResult
from app.utils.logger import get_logger

logger = get_logger(__name__)

class RagasEvaluator:
    async def evaluate(self, question: str, answer: str, contexts: list[str]) -> EvaluationResult:
        start = time.time()
        try:
            result = await asyncio.wait_for(self._run_evaluation(question, answer, contexts), timeout=settings.RAGAS_TIMEOUT_SECONDS)
            result.evaluation_time_ms = round((time.time() - start) * 1000, 2)
            return result
        except asyncio.TimeoutError:
            return EvaluationResult(error="Evaluation timed out", evaluation_time_ms=round((time.time() - start) * 1000, 2))
        except Exception as e:
            return EvaluationResult(error=str(e), evaluation_time_ms=round((time.time() - start) * 1000, 2))

    async def _run_evaluation(self, question, answer, contexts) -> EvaluationResult:
        from ragas import evaluate
        from ragas.metrics import faithfulness, answer_relevancy
        from ragas.llms import LangchainLLMWrapper
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
        from datasets import Dataset

        dataset = Dataset.from_dict({"question": [question], "answer": [answer], "contexts": [contexts]})
        llm = LangchainLLMWrapper(ChatOpenAI(model=settings.ragas_model, openai_api_key=settings.OPENAI_API_KEY))
        emb = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model=settings.EMBEDDING_MODEL, openai_api_key=settings.OPENAI_API_KEY))
        scores = evaluate(dataset=dataset, metrics=[faithfulness, answer_relevancy], llm=llm, embeddings=emb, raise_exceptions=False)
        df = scores.to_pandas()
        return EvaluationResult(
            faithfulness=float(df["faithfulness"].iloc[0]) if "faithfulness" in df.columns else None,
            answer_relevancy=float(df["answer_relevancy"].iloc[0]) if "answer_relevancy" in df.columns else None,
        )
