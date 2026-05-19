from langchain_ollama import ChatOllama


def create_llm(cfg: dict) -> ChatOllama:
    llm_cfg = cfg["llm"]
    return ChatOllama(
        model=llm_cfg["model_name"],
        base_url=llm_cfg.get("base_url", "http://localhost:11434"),
        temperature=llm_cfg.get("temperature", 0.1),
        num_ctx=llm_cfg.get("num_ctx", 8192),
        timeout=llm_cfg.get("timeout", 180),
    )
