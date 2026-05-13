import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import fitz

from src.storage.corpus_selection import (
    DEFAULT_SOURCES_ROOT,
    EXPERIMENTAL_CORPUS_DIRNAME,
    CorpusSelectionError,
    validate_experimental_corpus,
)

TEST_SOURCE_FILENAME = "test_aroma_source.pdf"
EXPECTED_REAL_PDF_COUNT = 3
DEFAULT_SOURCES_DIR = DEFAULT_SOURCES_ROOT / EXPERIMENTAL_CORPUS_DIRNAME


class RealCorpusPrecheckError(RuntimeError):
    pass


@dataclass(frozen=True)
class RealCorpusPdfCheck:
    path: Path
    filename: str
    sha256: str
    page_count: int
    extraction_supported: bool

    @property
    def short_sha256(self) -> str:
        return self.sha256[:12]


@dataclass(frozen=True)
class RealCorpusPrecheckResult:
    files: list[RealCorpusPdfCheck]
    warnings: list[str]


def calculate_sha256(file_path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(file_path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_test_source_filename(filename: str) -> bool:
    return filename.lower() == TEST_SOURCE_FILENAME


def validate_safe_pdf_filename(filename: str) -> str:
    if not filename or filename in {".", ".."}:
        raise RealCorpusPrecheckError("unsafe filename")
    if filename != filename.strip():
        raise RealCorpusPrecheckError(f"unsafe filename: {filename}")
    if "/" in filename or "\\" in filename:
        raise RealCorpusPrecheckError(f"unsafe filename: {filename}")
    if any(ord(char) < 32 for char in filename):
        raise RealCorpusPrecheckError(f"unsafe filename: {filename}")
    if re.search(r'[<>:"|?*]', filename):
        raise RealCorpusPrecheckError(f"unsafe filename: {filename}")
    if Path(filename).suffix.lower() != ".pdf":
        raise RealCorpusPrecheckError(f"expected .pdf file: {filename}")
    return filename


def find_real_pdf_files(sources_dir: str | Path = DEFAULT_SOURCES_DIR) -> list[Path]:
    path = Path(sources_dir)
    if path.name == EXPERIMENTAL_CORPUS_DIRNAME:
        return validate_experimental_corpus(path.parent)
    if not path.exists():
        return []
    files = sorted(
        item
        for item in path.iterdir()
        if item.is_file()
        and item.suffix.lower() == ".pdf"
        and not is_test_source_filename(item.name)
    )
    if len(files) != EXPECTED_REAL_PDF_COUNT:
        raise RealCorpusPrecheckError(f"expected 3 experimental pdf files, found {len(files)}")
    return files


def get_pdf_page_count(file_path: str | Path) -> int:
    path = Path(file_path)
    try:
        document = fitz.open(path)
    except Exception as exc:
        raise RealCorpusPrecheckError(f"cannot open pdf file: {path.name}") from exc
    try:
        return document.page_count
    finally:
        document.close()


def can_extract_text_from_any_page(file_path: str | Path) -> bool:
    path = Path(file_path)
    try:
        document = fitz.open(path)
    except Exception as exc:
        raise RealCorpusPrecheckError(f"cannot open pdf file: {path.name}") from exc
    try:
        for page_index in range(document.page_count):
            text = document.load_page(page_index).get_text("text") or ""
            if text.strip():
                return True
        return False
    finally:
        document.close()


def check_real_pdf_file(file_path: str | Path) -> RealCorpusPdfCheck:
    path = Path(file_path)
    if not path.exists():
        raise RealCorpusPrecheckError(f"file not found: {path.name}")
    if not path.is_file():
        raise RealCorpusPrecheckError(f"source path is not a file: {path.name}")

    filename = validate_safe_pdf_filename(path.name)
    sha256 = calculate_sha256(path)
    page_count = get_pdf_page_count(path)
    if page_count <= 0:
        raise RealCorpusPrecheckError(f"pdf has no pages: {filename}")

    extraction_supported = can_extract_text_from_any_page(path)
    if not extraction_supported:
        raise RealCorpusPrecheckError(f"text extraction is not supported: {filename}")

    return RealCorpusPdfCheck(
        path=path,
        filename=filename,
        sha256=sha256,
        page_count=page_count,
        extraction_supported=extraction_supported,
    )


def ensure_no_duplicate_sha256(files: list[RealCorpusPdfCheck]) -> None:
    seen: dict[str, str] = {}
    for checked_file in files:
        duplicate_of = seen.get(checked_file.sha256)
        if duplicate_of is not None:
            raise RealCorpusPrecheckError(
                "duplicate sha256 detected: "
                f"{checked_file.filename} duplicates {duplicate_of}"
            )
        seen[checked_file.sha256] = checked_file.filename


def precheck_real_corpus(
    sources_dir: str | Path = DEFAULT_SOURCES_DIR,
) -> RealCorpusPrecheckResult:
    try:
        paths = find_real_pdf_files(sources_dir)
    except CorpusSelectionError as exc:
        raise RealCorpusPrecheckError(str(exc)) from exc
    if not paths:
        raise RealCorpusPrecheckError(
            "put real pdf files into data/sources_raw/experimental_corpus"
        )
    if len(paths) != EXPECTED_REAL_PDF_COUNT:
        raise RealCorpusPrecheckError(f"expected 3 experimental pdf files, found {len(paths)}")

    warnings: list[str] = []
    checked_files = [check_real_pdf_file(path) for path in paths]
    ensure_no_duplicate_sha256(checked_files)
    return RealCorpusPrecheckResult(files=checked_files, warnings=warnings)


def format_precheck_success(result: RealCorpusPrecheckResult) -> list[str]:
    lines = [
        "real corpus precheck started",
        f"real pdf files found: {len(result.files)}",
    ]
    for warning in result.warnings:
        lines.append(f"warning: {warning}")
        lines.append("real pdf files:")
        lines.extend(f"- {checked_file.filename}" for checked_file in result.files)
    for index, checked_file in enumerate(result.files, start=1):
        lines.append(
            f"file {index} ok: {checked_file.filename}, "
            f"pages={checked_file.page_count}, sha256={checked_file.short_sha256}"
        )
    lines.extend(
        [
            "duplicates ok",
            "extraction ok",
            "real corpus precheck completed successfully",
        ]
    )
    return lines


def run_precheck_smoke(
    sources_dir: str | Path = DEFAULT_SOURCES_DIR,
    *,
    printer=print,
) -> int:
    printer("real corpus precheck started")
    try:
        result = precheck_real_corpus(sources_dir)
    except RealCorpusPrecheckError as exc:
        printer(str(exc))
        return 1
    except Exception:
        printer("real corpus precheck failed")
        return 1

    for line in format_precheck_success(result)[1:]:
        printer(line)
    return 0


__all__ = [
    "DEFAULT_SOURCES_DIR",
    "EXPECTED_REAL_PDF_COUNT",
    "RealCorpusPdfCheck",
    "RealCorpusPrecheckError",
    "RealCorpusPrecheckResult",
    "TEST_SOURCE_FILENAME",
    "calculate_sha256",
    "can_extract_text_from_any_page",
    "check_real_pdf_file",
    "ensure_no_duplicate_sha256",
    "find_real_pdf_files",
    "format_precheck_success",
    "get_pdf_page_count",
    "is_test_source_filename",
    "precheck_real_corpus",
    "run_precheck_smoke",
    "validate_safe_pdf_filename",
]
