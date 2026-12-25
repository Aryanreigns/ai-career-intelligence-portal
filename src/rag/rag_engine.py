import json
from pathlib import Path
import torch
from sentence_transformers import util
from src.ml.semantic_matcher import get_model

KB_PATH = Path("data/knowledge_base/career_guides.json")

_kb_cache = None
_kb_embeddings = None


def load_knowledge_base():
    global _kb_cache, _kb_embeddings
    if _kb_cache is None or _kb_embeddings is None:
        with open(KB_PATH, "r", encoding="utf-8") as f:
            _kb_cache = json.load(f)
        if not _kb_cache:
            return [], None
        model = get_model()
        docs = [
            f"{item['skill']} {item['category']} {item['roadmap']} {item['project_idea']}"
            for item in _kb_cache
        ]
        emb = model.encode(docs, convert_to_numpy=True)
        _kb_embeddings = torch.as_tensor(emb, dtype=torch.float32)
    return _kb_cache, _kb_embeddings


def retrieve_career_guidance(missing_skills: list[str], top_k: int = 3) -> list[dict]:
    """
    Uses semantic vector retrieval over the curated career knowledge base
    to return grounded roadmaps, project ideas, and resume bullet tips
    for the candidate's missing skills.
    """
    if not missing_skills:
        return []

    kb, kb_emb = load_knowledge_base()
    if not kb or kb_emb is None:
        return []

    model = get_model()
    query = "Missing skills to learn: " + ", ".join(missing_skills)
    q_np = model.encode(query, convert_to_numpy=True)
    query_emb = torch.as_tensor(q_np, dtype=torch.float32)

    scores = util.cos_sim(query_emb, kb_emb)[0]
    k = min(top_k, len(kb))
    top_indices = scores.argsort(descending=True)[:k].tolist()

    results = []
    for idx in top_indices:
        item = kb[idx].copy()
        item["relevance_score"] = round(max(0.0, float(scores[idx])) * 100, 2)
        results.append(item)

    return results


if __name__ == "__main__":
    sample_missing = ["docker", "fastapi", "langchain", "vector database"]
    recs = retrieve_career_guidance(sample_missing, top_k=3)
    print("RAG Retrieved Guidance:")
    for r in recs:
        print(f"  - {r['skill'].upper()} ({r['relevance_score']}% match): {r['roadmap']}")