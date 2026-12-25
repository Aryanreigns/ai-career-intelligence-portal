import json
import re
from pathlib import Path

TAXONOMY_PATH = Path(__file__).resolve().parents[2] / "data" / "skills_taxonomy.json"


def load_skill_aliases() -> dict[str, list[str]]:
    with open(TAXONOMY_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


SKILL_ALIASES = load_skill_aliases()


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s\+\#\.]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_normalized_skills(text: str) -> list[str]:
    cleaned_text = normalize_text(text)
    found_skills = set()

    for canonical_skill, aliases in SKILL_ALIASES.items():
        for alias in aliases:
            pattern = r"(?<!\w)" + re.escape(alias.lower()) + r"(?!\w)"
            if re.search(pattern, cleaned_text):
                found_skills.add(canonical_skill)
                break

    return sorted(found_skills)