from sentence_transformers import SentenceTransformer, util

# Lightweight, fast, and industry-standard model for semantic similarity
_MODEL = None


def get_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _MODEL


def compute_semantic_similarity(resume_text: str, jd_text: str) -> float:
    """
    Converts resume and JD text into dense vector embeddings
    and returns their cosine similarity as a percentage (0 to 100).
    """
    if not resume_text.strip() or not jd_text.strip():
        return 0.0

    model = get_model()
    emb_resume = model.encode(resume_text, convert_to_tensor=True)
    emb_jd = model.encode(jd_text, convert_to_tensor=True)

    similarity = util.cos_sim(emb_resume, emb_jd).item()
    # Clamp between 0 and 1, then convert to percentage
    score = max(0.0, min(1.0, similarity)) * 100
    return round(score, 2)