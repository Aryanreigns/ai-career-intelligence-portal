from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv(Path(__file__).resolve().parents[2] / ".env")


def _get_secret(key: str, default: str | None = None) -> str | None:
    """Read config from environment variables first, then Streamlit secrets."""
    val = os.getenv(key)
    if val:
        return val
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return default


def _format_rag_context(
    rag_guidance: list[dict[str, Any]] | None,
    limit: int = 5,
    min_relevance: float = 0.40,
) -> str:
    if not rag_guidance:
        return "No local JSON guide matches found."

    lines: list[str] = []
    for item in rag_guidance:
        if len(lines) >= limit:
            break
        if not isinstance(item, dict):
            lines.append(f"- {item}")
            continue

        score = item.get("score")
        if score is None:
            score = item.get("relevance")
        if isinstance(score, (int, float)):
            norm_score = score / 100.0 if score > 1.0 else float(score)
            if norm_score < min_relevance:
                continue

        skill = item.get("skill") or item.get("topic") or item.get("title") or "Guide"
        summary = item.get("summary") or item.get("roadmap") or item.get("guidance") or str(item)
        lines.append(f"- {skill}: {summary}")

    return "\n".join(lines) if lines else "No high-relevance local JSON guide matches found."


def generate_tailored_coaching(
    missing_skills: list[str] | None,
    rag_guidance: list[dict[str, Any]] | None,
    jd_text: str = "",
    resume_text: str = "",
    min_relevance: float = 0.40,
) -> str | None:
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    api_key = _get_secret("GEMINI_API_KEY") or _get_secret("GOOGLE_API_KEY")
    if not api_key:
        st.error("API key not found in os.getenv or st.secrets. Check key name: GEMINI_API_KEY")
        return None

    model_name = _get_secret("GEMINI_MODEL", "gemini-3.5-flash-lite")
    missing = [s.strip() for s in (missing_skills or []) if str(s).strip()]
    context_text = _format_rag_context(rag_guidance, limit=5, min_relevance=min_relevance)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a sharp career intelligence coach. Use the local JSON guides "
                "ONLY when relevant to the candidate's domain and JD. "
                "STRICT GROUNDING RULES: "
                "1) Never invent numbers, percentages, counts, or metrics (like 35% or 12 bugs) "
                "that are not explicitly in the resume. "
                "2) If a bullet has no verified metric in the resume, use [ADD VERIFIED METRIC]. "
                "3) Match the candidate's actual domain; do not force unrelated tech stacks.",
            ),
            (
                "human",
                "Target JD:\n{jd_text}\n\n"
                "Candidate Resume (source of truth for facts/metrics):\n{resume_text}\n\n"
                "Missing skills (may include items outside JSON):\n{missing_skills}\n\n"
                "Relevant local JSON guides (max 5):\n{rag_context}\n\n"
                "Provide:\n"
                "1. Grounded takeaways from the JSON guides (or state if none are relevant).\n"
                "2. Fallback AI roadmap + 1 hands-on project for skills missing from JSON.\n"
                "3. 2 tailored resume bullet points grounded strictly in the resume "
                "(use [ADD VERIFIED METRIC] if no metric exists; plain text, no raw ** markers).",
            ),
        ]
    )

    llm = ChatGoogleGenerativeAI(
        model=model_name,
        temperature=0.2,
        api_key=api_key,
    )
    chain = prompt | llm | StrOutputParser()

    try:
        result = chain.invoke(
            {
                "jd_text": (jd_text or "").strip()[:2500],
                "resume_text": (resume_text or "").strip()[:2500] or "Not provided",
                "missing_skills": ", ".join(missing) if missing else "None explicitly listed",
                "rag_context": context_text,
            }
        )
        return result.strip() if result else None
    except Exception as e:
        st.error(f"LLM Error: {type(e).__name__}: {e}")
        return None