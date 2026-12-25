from pathlib import Path
import pymupdf  # PyMuPDF
from docx import Document
from src.ingestion.skill_normalizer import extract_normalized_skills


def extract_text_from_pdf(file_path: Path) -> str:
    text_parts = []
    with pymupdf.open(file_path) as doc:
        for page in doc:
            text_parts.append(page.get_text("text"))
    return "\n".join(text_parts)


def extract_text_from_docx(file_path: Path) -> str:
    doc = Document(file_path)
    return "\n".join(paragraph.text for paragraph in doc.paragraphs)


def parse_resume(file_path: str) -> dict:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    ext = path.suffix.lower()
    if ext == ".pdf":
        raw_text = extract_text_from_pdf(path)
    elif ext == ".docx":
        raw_text = extract_text_from_docx(path)
    elif ext == ".txt":
        raw_text = path.read_text(encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type: {ext}. Use .pdf, .docx, or .txt")

    return {
        "file_name": path.name,
        "char_count": len(raw_text),
        "skills": extract_normalized_skills(raw_text),
        "raw_text": raw_text,
    }


if __name__ == "__main__":
    # Test ke liye ek sample file path daalo (e.g., data/raw/my_resume.pdf)
    sample_path = "data/raw/sample_resume.txt"
    try:
        result = parse_resume(sample_path)
        print("File:", result["file_name"])
        print("Characters extracted:", result["char_count"])
        print("Normalized skills:", result["skills"])
    except FileNotFoundError:
        print(f"Pehle ek real resume file yahan daalo: {sample_path}")