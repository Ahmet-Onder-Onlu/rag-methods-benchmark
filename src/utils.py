import json
import re
from pathlib import Path
from typing import Dict, Iterable, List

from langchain_core.documents import Document


def ensure_dirs(paths: Iterable[str]) -> None:
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


def clean_text(text: str) -> str:
    text = (text or "").replace("\x00", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def docs_to_jsonl(documents: List[Document], output_path: str) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for doc in documents:
            payload = {"page_content": doc.page_content, "metadata": doc.metadata}
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def docs_from_jsonl(input_path: str) -> List[Document]:
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"JSONL bulunamadı: {input_path}")

    documents: List[Document] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            payload = json.loads(line)
            documents.append(
                Document(
                    page_content=payload["page_content"],
                    metadata=payload.get("metadata", {}),
                )
            )
    return documents


def build_node_maps(documents: List[Document]) -> Dict[str, Dict]:
    by_id: Dict[str, Document] = {}
    children: Dict[str, List[str]] = {}

    for doc in documents:
        node_id = str(doc.metadata.get("node_id", ""))
        if not node_id:
            continue
        by_id[node_id] = doc
        child_ids = [str(x) for x in doc.metadata.get("children_ids", [])]
        if child_ids:
            children[node_id] = child_ids

    return {"by_id": by_id, "children": children}
