from dataclasses import dataclass
from time import perf_counter

from src.rag.citations.builder import attach_citations_to_answer
from src.rag.citations.validators import validate_rag_answer
from src.rag.context_builder import ContextBuildResult, build_rag_context
from src.rag.generation.answer_generator import (
    NO_ANSWER_TEXT,
    AnswerGenerationError,
    AnswerGenerator,
    add_medical_disclaimer_if_needed,
)
from src.rag.question_processor import process_question
from src.rag.retrieval.hybrid import HybridRetrievalError, HybridRetriever
from src.schemas import RagAnswer, RetrievedChunk
from src.settings import get_settings


class RagServiceError(RuntimeError):
    pass


@dataclass
class RagServiceResult:
    answer: RagAnswer
    context_result: ContextBuildResult | None = None
    retrieved_chunks: list[RetrievedChunk] | None = None
    retrieval_time: float = 0.0
    generation_time: float = 0.0
    total_time: float = 0.0
    token_usage: dict[str, int] | None = None


class RagService:
    def __init__(
        self,
        retriever: HybridRetriever | None = None,
        answer_generator: AnswerGenerator | None = None,
        strict_citations: bool | None = None,
        corpus_name: str | None = None,
    ) -> None:
        self.corpus_name = corpus_name
        self.retriever = (
            retriever if retriever is not None else HybridRetriever(corpus_name=corpus_name)
        )
        self.answer_generator = (
            answer_generator if answer_generator is not None else AnswerGenerator()
        )
        self.strict_citations = (
            strict_citations if strict_citations is not None else get_settings().strict_citations
        )

    def answer_question(
        self,
        question: str,
        top_k_final: int | None = None,
    ) -> RagServiceResult:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must not be empty")

        total_started_at = perf_counter()
        try:
            question_result = process_question(question)
            if question_result.status == "rejected":
                return RagServiceResult(
                    answer=RagAnswer(
                        status="no_answer",
                        answer=NO_ANSWER_TEXT,
                        citations=[],
                    ),
                    context_result=None,
                    retrieved_chunks=[],
                    total_time=perf_counter() - total_started_at,
                    token_usage={},
                )

            retrieval_started_at = perf_counter()
            retrieved_chunks = self.retriever.search(
                question_result.normalized_question,
                top_k_final=top_k_final,
            )
            retrieval_time = perf_counter() - retrieval_started_at
            if not retrieved_chunks:
                return RagServiceResult(
                    answer=RagAnswer(status="no_answer", answer=NO_ANSWER_TEXT, citations=[]),
                    context_result=None,
                    retrieved_chunks=[],
                    retrieval_time=retrieval_time,
                    total_time=perf_counter() - total_started_at,
                    token_usage={},
                )

            context_result = build_rag_context(question_result.normalized_question, retrieved_chunks)
            generation_started_at = perf_counter()
            if hasattr(self.answer_generator, "generate_with_metadata"):
                generation_result = self.answer_generator.generate_with_metadata(
                    context_result.context
                )
                answer = generation_result.answer
                token_usage = generation_result.token_usage
            else:
                answer = self.answer_generator.generate(context_result.context)
                token_usage = {}
            generation_time = perf_counter() - generation_started_at
            if answer.status == "success":
                answer = attach_citations_to_answer(
                    answer,
                    context_result,
                    append_markers=True,
                )
                answer = answer.model_copy(update={"sources": context_result.sources})
                answer = add_medical_disclaimer_if_needed(
                    answer,
                    question_result.normalized_question,
                )

            validation_result = validate_rag_answer(
                answer,
                require_citations_for_success=self.strict_citations,
            )
            if not validation_result.is_valid and self.strict_citations:
                return RagServiceResult(
                    answer=RagAnswer(
                        status="error",
                        answer="Ошибка проверки цитат.",
                        citations=[],
                    ),
                    context_result=context_result,
                    retrieved_chunks=retrieved_chunks,
                    retrieval_time=retrieval_time,
                    generation_time=generation_time,
                    total_time=perf_counter() - total_started_at,
                    token_usage=token_usage,
                )

            return RagServiceResult(
                answer=answer,
                context_result=context_result,
                retrieved_chunks=retrieved_chunks,
                retrieval_time=retrieval_time,
                generation_time=generation_time,
                total_time=perf_counter() - total_started_at,
                token_usage=token_usage,
            )
        except HybridRetrievalError as exc:
            raise RagServiceError("rag retrieval failed") from exc
        except AnswerGenerationError as exc:
            raise RagServiceError("rag answer generation failed") from exc
        except RagServiceError:
            raise
        except Exception as exc:
            raise RagServiceError("rag service failed") from exc


def answer_question(
    question: str,
    top_k_final: int | None = None,
    service: RagService | None = None,
    corpus_name: str | None = None,
) -> RagServiceResult:
    resolved_service = service if service is not None else RagService(corpus_name=corpus_name)
    return resolved_service.answer_question(question, top_k_final=top_k_final)


ragservice = RagService


__all__ = [
    "RagService",
    "ragservice",
    "RagServiceError",
    "RagServiceResult",
    "answer_question",
]
