import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_EXPERIMENTAL_PAGE_MAP_PATH = Path("data/page_maps/experimental_corpus_page_maps.json")


@dataclass(frozen=True)
class PageMapRule:
    pdf_page_start: int
    printed_page_start: int
    pdf_page_end: int | None = None


class PageMap:
    def __init__(self, rules_by_source: dict[str, list[PageMapRule]] | None = None) -> None:
        self.rules_by_source = rules_by_source or {}

    @classmethod
    def load(cls, path: str | Path = DEFAULT_EXPERIMENTAL_PAGE_MAP_PATH) -> "PageMap":
        source_path = Path(path)
        if not source_path.exists():
            return cls()
        try:
            data = json.loads(source_path.read_text(encoding="utf-8"))
        except Exception:
            return cls()
        return cls(_parse_rules(data))

    def get_page_label(self, source_filename: str, page: int) -> str:
        return get_page_label(
            source_filename=source_filename,
            page=page,
            page_map=self,
        )


def _parse_rules(data: dict[str, Any]) -> dict[str, list[PageMapRule]]:
    parsed: dict[str, list[PageMapRule]] = {}
    for source_filename, config in data.items():
        rules: list[PageMapRule] = []
        for item in dict(config or {}).get("rules", []):
            try:
                pdf_page_start = int(item["pdf_page_start"])
                printed_page_start = int(item["printed_page_start"])
                pdf_page_end = item.get("pdf_page_end")
                rules.append(
                    PageMapRule(
                        pdf_page_start=pdf_page_start,
                        printed_page_start=printed_page_start,
                        pdf_page_end=int(pdf_page_end) if pdf_page_end is not None else None,
                    )
                )
            except Exception:
                continue
        rules.sort(key=lambda rule: rule.pdf_page_start)
        parsed[str(source_filename)] = rules
    return parsed


def load_page_map(path: str | Path = DEFAULT_EXPERIMENTAL_PAGE_MAP_PATH) -> PageMap:
    return PageMap.load(path)


def get_page_label(
    source_filename: str,
    page: int,
    page_map: PageMap | None = None,
) -> str:
    resolved = _get_mapped_page_label(source_filename, page, page_map)
    return resolved if resolved is not None else str(page)


def _get_mapped_page_label(
    source_filename: str,
    page: int,
    page_map: PageMap | None = None,
) -> str | None:
    try:
        physical_page = int(page)
    except Exception:
        return None
    if physical_page < 1:
        return None

    resolved_page_map = page_map if page_map is not None else load_page_map()
    rules = resolved_page_map.rules_by_source.get(str(source_filename or ""), [])
    matching_rule: PageMapRule | None = None
    for rule in rules:
        if physical_page < rule.pdf_page_start:
            continue
        if rule.pdf_page_end is not None and physical_page > rule.pdf_page_end:
            continue
        matching_rule = rule
    if matching_rule is None:
        return None
    printed_page = matching_rule.printed_page_start + (
        physical_page - matching_rule.pdf_page_start
    )
    return str(printed_page)


def resolve_page_label(
    source_filename: str,
    page: int,
    existing_page_label: str | None = None,
) -> str:
    mapped_page_label = _get_mapped_page_label(source_filename, page)
    if mapped_page_label is not None:
        return mapped_page_label
    if existing_page_label is not None and str(existing_page_label).strip():
        return str(existing_page_label).strip()
    return get_page_label(source_filename, page)


__all__ = [
    "DEFAULT_EXPERIMENTAL_PAGE_MAP_PATH",
    "PageMap",
    "PageMapRule",
    "get_page_label",
    "load_page_map",
    "resolve_page_label",
]
