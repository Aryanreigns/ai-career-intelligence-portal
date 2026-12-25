import re

def audit_resume_sections(resume_text):
    t = resume_text.lower()
    return {
        "projects": any(k in t for k in ["project", "projects"]),
        "experience": any(k in t for k in ["experience", "intern", "internship", "work history"]),
        "education": any(k in t for k in ["education", "b.tech", "b.e", "degree", "cgpa", "gpa"]),
        "quantified_metrics": bool(re.search(r"\b\d+%|\$\d+|₹\s*\d+|\b\d+\s*(x|users|clients|projects)\b", t)),
        "portfolio_links": ("github.com" in t) or ("linkedin.com" in t),
    }
