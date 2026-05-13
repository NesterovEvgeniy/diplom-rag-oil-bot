from dataclasses import dataclass
import re

from src.rag.clients.llm_client import LLMClient, LLMClientError, LLMResponse, get_llm_client
from src.rag.retrieval.bm25 import tokenize_text
from src.schemas import RagAnswer, RagContext


class AnswerGenerationError(RuntimeError):
    pass


NO_ANSWER_TEXT = "В источниках нет ответа."
MEDICAL_DISCLAIMER_TEXT = (
    "Это справочная информация из источников и не заменяет консультацию врача."
)
_SENSITIVE_MEDICAL_PATTERNS = (
    r"\bприменен\w*",
    r"\bприменя\w*",
    r"\bиспользован\w*",
    r"\bиспользу\w*",
    r"\bдозиров\w*",
    r"\bсколько\s+капель\b",
    r"\bкапл\w*",
    r"\bберемен\w*",
    r"\bдет\w*",
    r"\bреб[её]н\w*",
    r"\bастм\w*",
    r"\bлечен\w*",
    r"\bлечит\w*",
    r"\bлечить\b",
    r"\bпротивопоказ\w*",
    r"\bзаболеван\w*",
    r"\bболезн\w*",
    r"\bсимптом\w*",
    r"\bингаляц\w*",
    r"\bнаружн\w*",
    r"\bвнутр\w*",
)
_FALLBACK_STOPWORDS = {
    "для",
    "используют",
    "используется",
    "масл",
    "масло",
    "эфирн",
    "эфирное",
    "чего",
    "что",
}


def build_system_prompt() -> str:
    return (
        "Ты отвечаешь только по предоставленному контексту. "
        "Нельзя использовать внешние знания. "
        "Нельзя выдумывать. "
        f"Если в контексте нет ответа, нужно ответить ровно: {NO_ANSWER_TEXT} "
        "Если вопрос широкий или обзорный, например 'что говорится о ...' или 'что сказано о ...', "
        "и в контексте есть тематически релевантные фрагменты, дай краткое обобщение только по этим фрагментам, "
        f"а не отказывайся. Если релевантных фрагментов нет, ответь ровно: {NO_ANSWER_TEXT} "
        "Ответ должен быть кратким, понятным и на русском языке. "
        "Если ответ есть, сформулируй его естественно: дай короткое связное объяснение "
        "в 1-3 абзацах, а не набор обрывочных цитат. "
        "Маркированный список используй только если вопрос просит перечисление. "
        "Если используешь факты из контекста, сохраняй смысл источника. "
        "Ставь ссылку на источник только если он прямо подтверждает утверждение. "
        "Ссылки вида [1] ставь рядом с поддержанным утверждением или в конце "
        "соответствующего предложения. "
        "Для вопроса про одну сущность цитируй только источники, где эта сущность явно упомянута."
    )


def build_user_prompt(question: str, context: RagContext) -> str:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must not be empty")
    return (
        "Вопрос пользователя:\n"
        f"{question}\n\n"
        "Контекст из источников:\n"
        f"{context.context_text}\n\n"
        "Инструкция:\n"
        f"Ответь только по контексту выше. Если ответа нет, напиши: {NO_ANSWER_TEXT}. "
        "Если ответ есть, напиши его как краткое связное объяснение на русском, "
        "обычно в 1-3 абзацах. Не копируй длинные куски контекста, а аккуратно "
        "объясни смысл только тех фрагментов, которые отвечают на вопрос. "
        "Для широкого вопроса в стиле 'что говорится/сказано о теме' кратко обобщи релевантные фрагменты из контекста. "
        "Ссылки [1], [2] держи рядом с фактами, которые они подтверждают. "
        "Не цитируй нерелевантные фрагменты."
    )


def is_no_answer_text(text: str) -> bool:
    normalized = re.sub(r"\s+", " ", str(text or "").strip().lower())
    normalized = re.sub(r"\[\d+\]", " ", normalized)
    normalized = normalized.replace("ё", "е")
    refusal_patterns = (
        "в источниках нет ответа",
        "в источниках нет информации",
        "в предоставленных источниках нет ответа",
        "в предоставленных источниках нет информации",
        "в материалах нет ответа",
        "в материалах нет информации",
        "нет информации в источниках",
        "нет ответа в источниках",
    )
    return any(pattern in normalized for pattern in refusal_patterns)


def is_sensitive_medical_question(question: str) -> bool:
    normalized = re.sub(r"\s+", " ", str(question or "").strip().lower()).replace("ё", "е")
    if not normalized:
        return False
    return any(re.search(pattern, normalized) for pattern in _SENSITIVE_MEDICAL_PATTERNS)


def has_medical_disclaimer(text: str) -> bool:
    normalized = re.sub(r"\s+", " ", str(text or "").strip().lower()).replace("ё", "е")
    return (
        "не заменяет консультацию врача" in normalized
        or "консультация врача" in normalized
        or "консультацию врача" in normalized
        or "consult" in normalized
        or "doctor" in normalized
        or "specialist" in normalized
    )


def add_medical_disclaimer_if_needed(answer: RagAnswer, question: str) -> RagAnswer:
    if answer.status != "success":
        return answer
    if not is_sensitive_medical_question(question):
        return answer
    if has_medical_disclaimer(answer.answer):
        return answer
    answer_text = answer.answer.strip()
    if not answer_text:
        return answer
    return answer.model_copy(update={"answer": f"{answer_text}\n\n{MEDICAL_DISCLAIMER_TEXT}"})


def _content_tokens(text: str) -> set[str]:
    return {token for token in tokenize_text(text) if token not in _FALLBACK_STOPWORDS}


def is_broad_summary_question(question: str) -> bool:
    normalized = re.sub(r"\s+", " ", str(question or "").strip().lower()).replace("ё", "е")
    patterns = (
        r"\bчто\s+говорится\s+о\b",
        r"\bчто\s+говорится\s+об\b",
        r"\bчто\s+сказано\s+о\b",
        r"\bчто\s+сказано\s+об\b",
        r"\bрасскажи,\s*что\s+говорится\b",
        r"\bрасскажи\s+что\s+говорится\b",
        r"\bрасскажи\s+о\b",
        r"\bобобщи\b",
        r"\bкратко\s+расскажи\b",
    )
    return any(re.search(pattern, normalized) for pattern in patterns)


def _first_sentence(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text or "").strip()
    if not normalized:
        return ""
    parts = re.split(r"(?<=[.!?])\s+", normalized, maxsplit=1)
    return parts[0].strip()


def _sentence_candidates(text: str) -> list[str]:
    normalized = re.sub(r"\s+", " ", text or "").strip()
    if not normalized:
        return []
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", normalized) if part.strip()]


def _clean_fallback_sentence(sentence: str) -> str:
    cleaned = re.sub(r"^\d+\s+", "", sentence or "").strip()
    cleaned = re.sub(r"^Часть\s+\d+\.\s+", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def _best_supported_sentence(text: str, question_tokens: set[str]) -> tuple[str, int]:
    best_sentence = ""
    best_score = 0
    for sentence in _sentence_candidates(text):
        cleaned = _clean_fallback_sentence(sentence)
        if not cleaned:
            continue
        score = len(question_tokens & _content_tokens(cleaned))
        if score <= 0:
            continue
        starts_like_fragment = cleaned[:1].islower()
        if starts_like_fragment:
            score -= 1
        if len(cleaned) < 25:
            score -= 1
        if score > best_score:
            best_sentence = cleaned
            best_score = score
    return best_sentence, best_score


def build_extractive_fallback_answer(context: RagContext) -> str:
    question_tokens = _content_tokens(context.question)
    if not question_tokens:
        return ""
    best_sentence = ""
    best_overlap = 0
    for chunk in context.chunks:
        sentence, overlap = _best_supported_sentence(chunk.text, question_tokens)
        if not sentence or overlap <= best_overlap:
            continue
        best_sentence = sentence
        best_overlap = overlap
    return best_sentence


def build_broad_summary_fallback_answer(context: RagContext) -> str:
    if not is_broad_summary_question(context.question):
        return ""
    question_tokens = _content_tokens(context.question)
    if not question_tokens:
        return ""
    selected_sentences: list[str] = []
    seen: set[str] = set()
    for chunk in context.chunks:
        sentence, overlap = _best_supported_sentence(chunk.text, question_tokens)
        if overlap <= 0:
            continue
        if not sentence or sentence in seen:
            continue
        selected_sentences.append(sentence)
        seen.add(sentence)
        if len(selected_sentences) >= 2:
            break
    if not selected_sentences:
        return ""
    return " ".join(selected_sentences)


def build_supported_fallback_answer(context: RagContext) -> str:
    broad_summary = build_broad_summary_fallback_answer(context)
    if broad_summary:
        return broad_summary
    return build_extractive_fallback_answer(context)


@dataclass
class AnswerGenerationResult:
    answer: RagAnswer
    token_usage: dict[str, int]


class AnswerGenerator:
    def __init__(
        self,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.llm_client = llm_client if llm_client is not None else get_llm_client()

    @staticmethod
    def _token_usage_from_response(response: LLMResponse) -> dict[str, int]:
        usage = {
            "prompt_tokens": int(getattr(response, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(response, "completion_tokens", 0) or 0),
            "total_tokens": int(getattr(response, "total_tokens", 0) or 0),
        }
        return {key: value for key, value in usage.items() if value}

    def generate_with_metadata(
        self,
        context: RagContext,
    ) -> AnswerGenerationResult:
        if not isinstance(context.question, str) or not context.question.strip():
            raise ValueError("context.question must not be empty")
        if not context.context_text.strip() or not context.chunks:
            return AnswerGenerationResult(
                answer=RagAnswer(status="no_answer", answer=NO_ANSWER_TEXT, citations=[]),
                token_usage={},
            )

        system_prompt = build_system_prompt()
        user_prompt = build_user_prompt(context.question, context)
        try:
            response = self.llm_client.complete(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )
        except LLMClientError as exc:
            raise AnswerGenerationError("answer generation failed") from exc
        except Exception as exc:
            raise AnswerGenerationError("answer generation failed") from exc

        token_usage = self._token_usage_from_response(response)
        answer_text = response.content.strip()
        if not answer_text and response.reasoning_content.strip():
            raise AnswerGenerationError("llm returned reasoning without final answer")
        if not answer_text:
            fallback_answer = build_supported_fallback_answer(context)
            if fallback_answer:
                return AnswerGenerationResult(
                    answer=RagAnswer(status="success", answer=fallback_answer, citations=[]),
                    token_usage=token_usage,
                )
            return AnswerGenerationResult(
                answer=RagAnswer(status="no_answer", answer=NO_ANSWER_TEXT, citations=[]),
                token_usage=token_usage,
            )
        if is_no_answer_text(answer_text):
            fallback_answer = build_supported_fallback_answer(context)
            if fallback_answer:
                return AnswerGenerationResult(
                    answer=RagAnswer(status="success", answer=fallback_answer, citations=[]),
                    token_usage=token_usage,
                )
            return AnswerGenerationResult(
                answer=RagAnswer(status="no_answer", answer=NO_ANSWER_TEXT, citations=[]),
                token_usage=token_usage,
            )
        return AnswerGenerationResult(
            answer=RagAnswer(status="success", answer=answer_text, citations=[]),
            token_usage=token_usage,
        )

    def generate(
        self,
        context: RagContext,
    ) -> RagAnswer:
        return self.generate_with_metadata(context).answer


def generate_answer(
    context: RagContext,
    llm_client: LLMClient | None = None,
) -> RagAnswer:
    generator = AnswerGenerator(llm_client=llm_client)
    return generator.generate(context)


RagAnswerGenerator = AnswerGenerator


__all__ = [
    "AnswerGenerator",
    "AnswerGenerationResult",
    "RagAnswerGenerator",
    "AnswerGenerationError",
    "MEDICAL_DISCLAIMER_TEXT",
    "NO_ANSWER_TEXT",
    "add_medical_disclaimer_if_needed",
    "build_system_prompt",
    "build_user_prompt",
    "build_extractive_fallback_answer",
    "build_broad_summary_fallback_answer",
    "build_supported_fallback_answer",
    "is_broad_summary_question",
    "has_medical_disclaimer",
    "is_sensitive_medical_question",
    "is_no_answer_text",
    "generate_answer",
]
