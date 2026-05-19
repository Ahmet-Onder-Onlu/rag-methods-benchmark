from __future__ import annotations

from pathlib import Path
from typing import Iterable, List
import uuid

import fitz
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.utils import clean_text

TEXT_EXTENSIONS = {".txt", ".md", ".markdown", ".csv"}


def _iter_files(data_dir: str, globs: Iterable[str]) -> List[Path]:
    base_dir = Path(data_dir)
    paths: List[Path] = []
    for pattern in globs:
        paths.extend(base_dir.glob(pattern))
    # Deduplicate while preserving deterministic order.
    return sorted({p.resolve() for p in paths if p.is_file()})


def load_pdf_pages(data_dir: str, pdf_glob: str) -> List[Document]:
    return load_documents(data_dir=data_dir, globs=[pdf_glob], include_text=False)


def load_documents(data_dir: str, globs: Iterable[str], include_text: bool = True) -> List[Document]:
    """Load PDF pages and plain text-like files from a data directory.

    PDFs are loaded page-by-page. TXT/MD/CSV files are loaded as a single logical
    page so the same chunker and source metadata can be reused.
    """
    base_dir = Path(data_dir)
    paths = _iter_files(data_dir, globs)
    documents: List[Document] = []

    if not paths:
        raise FileNotFoundError(f"Veri dosyası bulunamadı: {base_dir.resolve()} | globs={list(globs)}")

    for file_path in paths:
        suffix = file_path.suffix.lower()
        if suffix == ".pdf":
            try:
                pdf = fitz.open(str(file_path))
            except Exception as exc:
                print(f"PDF açılamadı, atlanıyor: {file_path} | Hata: {exc}")
                continue

            try:
                for page_index in range(len(pdf)):
                    page = pdf.load_page(page_index)
                    text = clean_text(page.get_text("text"))
                    if not text:
                        continue
                    documents.append(
                        Document(
                            page_content=text,
                            metadata={
                                "node_id": f"page::{uuid.uuid4().hex}",
                                "source": file_path.name,
                                "source_path": str(file_path),
                                "page": page_index + 1,
                                "level": -1,
                                "node_type": "page",
                                "file_type": "pdf",
                            },
                        )
                    )
            finally:
                pdf.close()
        elif include_text and suffix in TEXT_EXTENSIONS:
            try:
                text = clean_text(file_path.read_text(encoding="utf-8", errors="ignore"))
            except Exception as exc:
                print(f"Metin dosyası okunamadı, atlanıyor: {file_path} | Hata: {exc}")
                continue
            if not text:
                continue
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "node_id": f"doc::{uuid.uuid4().hex}",
                        "source": file_path.name,
                        "source_path": str(file_path),
                        "page": 1,
                        "level": -1,
                        "node_type": "document",
                        "file_type": suffix.lstrip("."),
                    },
                )
            )

    return documents


def chunk_documents(
    page_docs: List[Document],
    chunk_size: int,
    chunk_overlap: int,
    separators: List[str],
) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators,
    )

    chunked_docs: List[Document] = []

    for page_doc in page_docs:
        chunks = splitter.split_text(page_doc.page_content)
        source_title = page_doc.metadata.get("source", "unknown")
        page_no = page_doc.metadata.get("page", "?")

        for chunk_index, chunk in enumerate(chunks):
            chunk = clean_text(chunk)
            if not chunk:
                continue

            metadata = dict(page_doc.metadata)
            metadata.update(
                {
                    "node_id": f"chunk::{uuid.uuid4().hex}",
                    "chunk_index": chunk_index,
                    "level": 0,
                    "node_type": "chunk",
                    "heading_path": f"{source_title} / Sayfa {page_no} / Chunk {chunk_index}",
                }
            )

            metadata.pop("parent_id", None)
            metadata.pop("children_ids", None)

            chunked_docs.append(Document(page_content=chunk, metadata=metadata))

    return chunked_docs
