from src.ingestion.skill_normalizer import (
    extract_normalized_skills,
    normalize_text,
)


def test_normalize_text_cleans_symbols_and_case():
    raw = "  Python 3,   ML!!   "
    assert normalize_text(raw) == "python 3 ml"


def test_extracts_canonical_aliases():
    text = "Worked with Python 3, PostgreSQL, sklearn, ML, and PowerBI."
    result = extract_normalized_skills(text)
    assert result == [
        "machine learning",
        "power bi",
        "python",
        "scikit-learn",
        "sql",
    ]


def test_word_boundary_prevents_false_matches():
    text = "Experience with NoSQL and HTML only."
    result = extract_normalized_skills(text)
    assert "sql" not in result
    assert "machine learning" not in result


def test_no_duplicate_skills():
    text = "Python, python, Python 3, Python Programming"
    result = extract_normalized_skills(text)
    assert result == ["python"]