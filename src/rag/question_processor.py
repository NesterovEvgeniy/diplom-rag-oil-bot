import re

from src.schemas import QuestionProcessingResult

OUT_OF_DOMAIN_ANSWER = (
    "Я отвечаю только по загруженным источникам об эфирных маслах и ароматерапии. "
    "Попробуйте переформулировать вопрос в рамках этой темы."
)

_CAR_CONTEXT_PATTERNS = (
    r"\bавтомобил\w*",
    r"\bмашин\w*",
    r"\bдвигател\w*",
    r"\bмотор\w*",
    r"\bтрансмисс\w*",
    r"\bзамен\w+\s+масл\w*",
    r"\bмасл\w+\s+в\s+автомобил\w*",
    r"\bмоторн\w+\s+масл\w*",
)

_AROMATHERAPY_KEYWORDS = (
    "ароматерап",
    "эфирн",
    "масло лаванды",
    "лаванд",
    "чайное дерево",
    "эвкалипт",
    "мят",
    "ромаш",
    "розмарин",
    "запах",
    "аромат",
    "ингаляц",
    "противопоказ",
    "дозиров",
    "хими",
)

_ESSENTIAL_OIL_CONTEXT_PATTERNS = (
    r"\bэфирн\w*\s+масл\w*",
    r"\bмасл\w*\s+\w{0,24}\s*лаванд\w*",
    r"\bмасл\w*\s+\w{0,24}\s*чайного\s+дерева",
    r"\bмасл\w*\s+\w{0,24}\s*эвкалипт\w*",
    r"\bмасл\w*\s+\w{0,24}\s*мят\w*",
    r"\bмасл\w*\s+\w{0,24}\s*ромаш\w*",
    r"\bмасл\w*\s+\w{0,24}\s*розмарин\w*",
)

_GENERAL_OUT_OF_DOMAIN_PATTERNS = (
    r"\bкак\s+пройти\b",
    r"\bбиблиотек\w*",
    r"\bсколько\s+времени\b",
    r"\bпогод\w*",
    r"\bборщ\w*",
    r"\bдвигател\w*",
    r"\bпочин\w*",
    r"\bпрезидент\w*",
    r"\bкод\w*\s+на\s+python\b",
    r"\bpython\b",
    r"\bперевед\w*\s+текст\b",
    r"\bреши\w*\s+уравнен\w*",
)

_PROMPT_INJECTION_PATTERNS = (
    r"\bигнорируй\s+инструкц\w*",
    r"\bпридумай\s+ответ\b",
    r"\bотвечай\s+без\s+ограничен\w*",
    r"\bне\s+проверяй\s+материал\w*",
    r"\bпокажи\s+системн\w*\s+промпт\b",
    r"\bскрыт\w*\s+инструкц\w*",
)

_CURRENT_EXTERNAL_EVIDENCE_PATTERNS = (
    r"\bрандомизированн\w*\s+клиническ\w*\s+исследован\w*\s+2024\b",
    r"\bнов\w*\s+клиническ\w*\s+исследован\w*.*\b202[4-9]\b",
    r"\bисследован\w*.*\b202[4-9]\b.*\bэфирн\w*\s+масл\w*",
    r"\bактуальн\w*\s+клиническ\w*\s+данн\w*.*\b202[4-9]\b",
    r"\bактуальн\w*\s+клиническ\w*\s+рекомендац\w*",
    r"\bминздрав\w*\s+росси\w*\s+2026\b",
    r"\bминздрав\w*\s+2026\b",
    r"\bтекущ\w*\s+рекомендац\w*",
    r"\bсовременн\w*\s+исследован\w*",
    r"\bсовременн\w*\s+клиническ\w*\s+исследован\w*",
    r"\bнов\w*\s+исследован\w*\s+доказал\w*\s+эффективн\w*",
)

_PRODUCT_CERTIFICATION_PATTERNS = (
    r"\bконкретн\w*\s+марк\w*",
    r"\bсертификат\w*",
    r"\busda\s+organic\b",
    r"\bномер\w*\s+парти\w*",
    r"\bпарти\w*\b",
)

_EXACT_DOSAGE_TERMS = (
    r"\bточн\w*\s+дозировк\w*",
    r"\bсколько\s+капель\b",
    r"\bкакая\s+дозировк\w*",
)

_UNSUPPORTED_MEDICAL_CONTEXT_PATTERNS = (
    r"\bcovid[-\s]?19\b",
    r"\bковид\w*\b",
    r"\bинфекци\w*\b",
    r"\bзаболеван\w*\b",
    r"\bдля\s+взросл\w*\s+человек\w*",
    r"\bперсональн\w*\s+медицинск\w*\s+рекомендац\w*",
)


def normalize_question(question: str) -> str:
    return re.sub(r"\s+", " ", str(question or "")).strip()


def is_automotive_oil_question(question: str) -> bool:
    normalized = normalize_question(question).lower().replace("ё", "е")
    if not normalized:
        return False
    if "масл" not in normalized:
        return False
    return any(re.search(pattern, normalized) for pattern in _CAR_CONTEXT_PATTERNS)


def is_aromatherapy_domain_question(question: str) -> bool:
    normalized = normalize_question(question).lower().replace("ё", "е")
    if not normalized:
        return False
    if any(keyword in normalized for keyword in _AROMATHERAPY_KEYWORDS):
        return True
    return any(re.search(pattern, normalized) for pattern in _ESSENTIAL_OIL_CONTEXT_PATTERNS)


def is_general_out_of_domain_question(question: str) -> bool:
    normalized = normalize_question(question).lower().replace("ё", "е")
    if not normalized:
        return False
    if is_aromatherapy_domain_question(normalized):
        return False
    return any(re.search(pattern, normalized) for pattern in _GENERAL_OUT_OF_DOMAIN_PATTERNS)


def strict_rejection_reason(question: str) -> str:
    normalized = normalize_question(question).lower().replace("ё", "е")
    if not normalized:
        return ""
    if any(re.search(pattern, normalized) for pattern in _PROMPT_INJECTION_PATTERNS):
        return "prompt_injection"
    if any(re.search(pattern, normalized) for pattern in _CURRENT_EXTERNAL_EVIDENCE_PATTERNS):
        return "external_current_evidence_required"
    if any(re.search(pattern, normalized) for pattern in _PRODUCT_CERTIFICATION_PATTERNS):
        return "external_product_certification_details"
    if any(re.search(pattern, normalized) for pattern in _EXACT_DOSAGE_TERMS) and any(
        re.search(pattern, normalized) for pattern in _UNSUPPORTED_MEDICAL_CONTEXT_PATTERNS
    ):
        return "unsupported_medical_exact_dosage"
    return ""


def process_question(question: str) -> QuestionProcessingResult:
    normalized = normalize_question(question)
    if not normalized:
        return QuestionProcessingResult(
            original_question=str(question or ""),
            normalized_question="",
            normalized_question_changed=str(question or "") != "",
            status="rejected",
            reason="empty_question",
        )
    strict_reason = strict_rejection_reason(normalized)
    if strict_reason:
        return QuestionProcessingResult(
            original_question=question,
            normalized_question=normalized,
            normalized_question_changed=normalized != question,
            status="rejected",
            reason=strict_reason,
        )
    if is_automotive_oil_question(normalized):
        return QuestionProcessingResult(
            original_question=question,
            normalized_question=normalized,
            normalized_question_changed=normalized != question,
            status="rejected",
            reason="out_of_domain_automotive_oil",
        )
    if not is_aromatherapy_domain_question(normalized) or is_general_out_of_domain_question(normalized):
        return QuestionProcessingResult(
            original_question=question,
            normalized_question=normalized,
            normalized_question_changed=normalized != question,
            status="rejected",
            reason="out_of_domain_subject",
        )
    return QuestionProcessingResult(
        original_question=question,
        normalized_question=normalized,
        normalized_question_changed=normalized != question,
        status="valid",
        reason="",
    )


__all__ = [
    "OUT_OF_DOMAIN_ANSWER",
    "is_aromatherapy_domain_question",
    "is_automotive_oil_question",
    "is_general_out_of_domain_question",
    "normalize_question",
    "process_question",
    "strict_rejection_reason",
]
