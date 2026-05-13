import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

DEFAULT_SOURCE_CATALOG_PATH = Path("data/source_catalog.json")


class SourceCatalogEntry(BaseModel):
    model_config = ConfigDict(extra="ignore")

    source_filename: str
    display_title: str
    author: str | None = None
    year: int | None = None
    corpus_type: str = ""
    is_test_source: bool = False


def load_source_catalog(
    catalog_path: str | Path = DEFAULT_SOURCE_CATALOG_PATH,
) -> list[SourceCatalogEntry]:
    path = Path(catalog_path)
    if not path.exists():
        return []
    try:
        raw_data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(raw_data, list):
        return []

    entries: list[SourceCatalogEntry] = []
    for item in raw_data:
        if not isinstance(item, dict):
            continue
        try:
            entry = SourceCatalogEntry.model_validate(item)
        except ValueError:
            continue
        if entry.source_filename and entry.display_title:
            entries.append(entry)
    return entries


def build_source_title_lookup(
    catalog_path: str | Path = DEFAULT_SOURCE_CATALOG_PATH,
) -> dict[str, str]:
    return {
        entry.source_filename: entry.display_title
        for entry in load_source_catalog(catalog_path)
        if entry.source_filename and entry.display_title
    }


def get_display_title(
    source_filename: str,
    catalog_path: str | Path = DEFAULT_SOURCE_CATALOG_PATH,
) -> str:
    if not source_filename:
        return ""
    return build_source_title_lookup(catalog_path).get(source_filename, source_filename)


__all__ = [
    "DEFAULT_SOURCE_CATALOG_PATH",
    "SourceCatalogEntry",
    "build_source_title_lookup",
    "get_display_title",
    "load_source_catalog",
]
