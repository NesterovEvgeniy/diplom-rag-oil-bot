import re
from pathlib import Path
from typing import Literal

CorpusMode = Literal["test", "experimental", "extended", "all"]

DEFAULT_SOURCES_ROOT = Path("data/sources_raw")
TEST_CORPUS_DIRNAME = "test_corpus"
EXPERIMENTAL_CORPUS_DIRNAME = "experimental_corpus"
EXTENDED_CORPUS_DIRNAME = "extended_corpus"
TEST_SOURCE_FILENAME = "test_aroma_source.pdf"
EXPECTED_EXPERIMENTAL_PDF_COUNT = 3

CORPUS_DIRNAMES: dict[CorpusMode, str] = {
    "test": TEST_CORPUS_DIRNAME,
    "experimental": EXPERIMENTAL_CORPUS_DIRNAME,
    "extended": EXTENDED_CORPUS_DIRNAME,
}


class CorpusSelectionError(RuntimeError):
    pass


def validate_safe_pdf_filename(filename: str) -> str:
    if not filename or filename in {".", ".."}:
        raise CorpusSelectionError("unsafe filename")
    if filename != filename.strip():
        raise CorpusSelectionError(f"unsafe filename: {filename}")
    if "/" in filename or "\\" in filename:
        raise CorpusSelectionError(f"unsafe filename: {filename}")
    if any(ord(char) < 32 for char in filename):
        raise CorpusSelectionError(f"unsafe filename: {filename}")
    if re.search(r'[<>:"|?*]', filename):
        raise CorpusSelectionError(f"unsafe filename: {filename}")
    if Path(filename).suffix.lower() != ".pdf":
        raise CorpusSelectionError(f"expected .pdf file: {filename}")
    return filename


def get_corpus_dir(
    mode: CorpusMode,
    sources_root: str | Path = DEFAULT_SOURCES_ROOT,
) -> Path:
    if mode == "all":
        raise CorpusSelectionError("all corpus mode does not have a single directory")
    try:
        dirname = CORPUS_DIRNAMES[mode]
    except KeyError as exc:
        raise CorpusSelectionError(f"unsupported corpus mode: {mode}") from exc
    return Path(sources_root) / dirname


def _iter_pdf_files(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    files: list[Path] = []
    for item in sorted(directory.iterdir()):
        if not item.is_file() or item.suffix.lower() != ".pdf":
            continue
        validate_safe_pdf_filename(item.name)
        files.append(item)
    return files


def select_corpus_pdf_files(
    mode: CorpusMode,
    sources_root: str | Path = DEFAULT_SOURCES_ROOT,
) -> list[Path]:
    if mode == "all":
        files: list[Path] = []
        for child_mode in ("test", "experimental", "extended"):
            files.extend(select_corpus_pdf_files(child_mode, sources_root=sources_root))
        return files
    files = _iter_pdf_files(get_corpus_dir(mode, sources_root=sources_root))
    validate_corpus_membership(mode, files)
    return files


def validate_corpus_membership(mode: CorpusMode, files: list[Path]) -> None:
    if mode == "experimental" and any(
        path.name.lower() == TEST_SOURCE_FILENAME for path in files
    ):
        raise CorpusSelectionError(
            "test_aroma_source.pdf must be placed in data/sources_raw/test_corpus"
        )


def find_legacy_root_pdf_files(
    sources_root: str | Path = DEFAULT_SOURCES_ROOT,
) -> list[Path]:
    root = Path(sources_root)
    if not root.exists():
        return []
    return sorted(
        item
        for item in root.iterdir()
        if item.is_file() and item.suffix.lower() == ".pdf"
    )


def validate_experimental_corpus(
    sources_root: str | Path = DEFAULT_SOURCES_ROOT,
) -> list[Path]:
    files = select_corpus_pdf_files("experimental", sources_root=sources_root)
    if not files:
        legacy_files = find_legacy_root_pdf_files(sources_root)
        if legacy_files:
            raise CorpusSelectionError(
                "move real pdf files into data/sources_raw/experimental_corpus"
            )
        raise CorpusSelectionError(
            "put real pdf files into data/sources_raw/experimental_corpus"
        )
    if len(files) != EXPECTED_EXPERIMENTAL_PDF_COUNT:
        raise CorpusSelectionError(
            f"expected 3 experimental pdf files, found {len(files)}"
        )
    return files


__all__ = [
    "CORPUS_DIRNAMES",
    "DEFAULT_SOURCES_ROOT",
    "EXPECTED_EXPERIMENTAL_PDF_COUNT",
    "EXPERIMENTAL_CORPUS_DIRNAME",
    "EXTENDED_CORPUS_DIRNAME",
    "CorpusMode",
    "CorpusSelectionError",
    "TEST_CORPUS_DIRNAME",
    "TEST_SOURCE_FILENAME",
    "find_legacy_root_pdf_files",
    "get_corpus_dir",
    "select_corpus_pdf_files",
    "validate_corpus_membership",
    "validate_experimental_corpus",
    "validate_safe_pdf_filename",
]
