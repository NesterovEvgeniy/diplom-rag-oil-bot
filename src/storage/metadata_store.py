import json
from pathlib import Path

from src.schemas import DocumentMetadata


def _validate_doc_id(doc_id: str) -> None:
    if not doc_id:
        raise ValueError("doc_id must not be empty")
    if "://" in doc_id or "/" in doc_id or "\\" in doc_id or ".." in doc_id:
        raise ValueError("doc_id contains unsafe characters")


class MetadataStore:
    def __init__(self, metadata_dir: str | Path = "data/metadata") -> None:
        self.metadata_dir = Path(metadata_dir)
        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        self.documents_path = self.metadata_dir / "documents.jsonl"

    def save_document(self, document: DocumentMetadata) -> None:
        _validate_doc_id(document.doc_id)
        documents_by_id = {item.doc_id: item for item in self.load_documents()}
        documents_by_id[document.doc_id] = document
        self._write_documents(list(documents_by_id.values()))

    def load_documents(self) -> list[DocumentMetadata]:
        if not self.documents_path.exists():
            return []

        documents: list[DocumentMetadata] = []
        with self.documents_path.open("r", encoding="utf-8") as file:
            for line in file:
                stripped = line.strip()
                if not stripped:
                    continue
                documents.append(DocumentMetadata.model_validate(json.loads(stripped)))
        return documents

    def get_document(self, doc_id: str) -> DocumentMetadata | None:
        _validate_doc_id(doc_id)
        for document in self.load_documents():
            if document.doc_id == doc_id:
                return document
        return None

    def document_exists(self, doc_id: str) -> bool:
        _validate_doc_id(doc_id)
        return self.get_document(doc_id) is not None

    def delete_document(self, doc_id: str) -> bool:
        _validate_doc_id(doc_id)
        documents = self.load_documents()
        filtered_documents = [document for document in documents if document.doc_id != doc_id]
        if len(filtered_documents) == len(documents):
            return False
        self._write_documents(filtered_documents)
        return True

    def _write_documents(self, documents: list[DocumentMetadata]) -> None:
        temp_path = self.metadata_dir / "documents.jsonl.tmp"
        with temp_path.open("w", encoding="utf-8") as file:
            for document in documents:
                data = document.model_dump(mode="json")
                file.write(json.dumps(data, ensure_ascii=False) + "\n")
        temp_path.replace(self.documents_path)


__all__ = ["MetadataStore"]
