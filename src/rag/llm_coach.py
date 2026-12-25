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


def _format_rag_context(rag_guidance: list[dict[str, Any]] | None, limit: int = 5) -> str:
    if not rag_guidance:
        return "No local JSON guide matches found."

    lines: list[str] = []
    for item in rag_guidance[:limit]:
        if not isinstance(item, dict):
            lines.append(f"- {item}")
            continue
        skill = item.get("skill") or item.get("topic") or item.get("title") or "Guide"
        summary = item.get("summary") or item.get("roadmap") or item.get("guidance") or str(item)
        lines.append(f"- {skill}: {summary}")
    return "\n".join(lines)


def generate_tailored_coaching(
    missing_skills: list[str] | None,
    rag_guidance: list[dict[str, Any]] | None,
    jd_text: str = "",
) -> str | None:
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    api_key = _get_secret("GEMINI_API_KEY") or _get_secret("GOOGLE_API_KEY")
    if not api_key:
        st.error("API key not found in os.getenv or st.secrets. Check key name: GEMINI_API_KEY")
        return None

    model_name = _get_secret("GEMINI_MODEL", "gemini-3.5-flash-lite")
    missing = [s.strip() for s in (missing_skills or []) if str(s).strip()]
    context_text = _format_rag_context(rag_guidance, limit=5)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a sharp career intelligence coach. Use the top local JSON guides "
                "as grounded reference when relevant, and dynamically fill gaps for any "
                "missing or niche skills not present in the JSON database. Keep advice "
                "concrete, structured, and non-repetitive.",
            ),
            (
                "human",
                "Target JD:\n{jd_text}\n\n"
                "Missing skills (may include items outside JSON):\n{missing_skills}\n\n"
                "Top local JSON guides (max 5):\n{rag_context}\n\n"
                "Provide:\n"
                "1. Grounded takeaways from the JSON guides.\n"
                "2. Fallback AI roadmap + 1 hands-on project for skills missing from JSON.\n"
                "3. 2 tailored resume bullet points (action + metric).",
            ),
        ]
    )

    llm = ChatGoogleGenerativeAI(
        model=model_name,
        temperature=0.4,
        api_key=api_key,
    )
    chain = prompt | llm | StrOutputParser()

    try:
        result = chain.invoke(
            {
                "jd_text": (jd_text or "").strip()[:2500],
                "missing_skills": ", ".join(missing) if missing else "None explicitly listed",
                "rag_context": context_text,
            }
        )
        return result.strip() if result else None
    except Exception as e:
        st.error(f"LLM Error: {type(e).__name__}: {e}")
        return None