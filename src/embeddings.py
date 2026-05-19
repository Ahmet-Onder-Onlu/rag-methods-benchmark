import torch
from langchain_huggingface import HuggingFaceEmbeddings


def create_embeddings(cfg: dict) -> HuggingFaceEmbeddings:
    emb_cfg = cfg["embedding"]
    device = emb_cfg.get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    return HuggingFaceEmbeddings(
        model_name=emb_cfg["model_name"],
        model_kwargs={"device": device},
        encode_kwargs={
            "normalize_embeddings": emb_cfg.get("normalize_embeddings", True),
            "batch_size": emb_cfg.get("batch_size", 16),
        },
    )
