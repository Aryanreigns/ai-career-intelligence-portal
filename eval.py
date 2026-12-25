from src.ml.matcher import match_resume_to_jd

# 10 labelled resume-JD pairs (high >= 65, medium 40-64, low < 40)
TEST_PAIRS = [
    {
        "name": "1. ML Engineer (Strong Match)",
        "expected": "high",
        "resume": "Python, Machine Learning, Pandas, Scikit-learn, SQL, built classification and churn prediction models.",
        "jd": "ML Engineer skilled in Python, Machine Learning, Pandas, SQL, and Scikit-learn.",
    },
    {
        "name": "2. Backend Python Dev (Strong Match)",
        "expected": "high",
        "resume": "Python, FastAPI, Django, PostgreSQL, Docker, built REST APIs and microservices.",
        "jd": "Backend Developer experienced with Python, FastAPI, PostgreSQL, Docker, and REST APIs.",
    },
    {
        "name": "3. Data Analyst (Strong Match)",
        "expected": "high",
        "resume": "SQL, Excel, Tableau, Power BI, Python, Pandas, created executive dashboards and KPI reports.",
        "jd": "Data Analyst proficient in SQL, Tableau, Power BI, Excel, and Pandas.",
    },
    {
        "name": "4. Frontend Dev (Strong Match)",
        "expected": "high",
        "resume": "React, JavaScript, TypeScript, HTML, CSS, Tailwind, built responsive web applications.",
        "jd": "Frontend Engineer skilled in React, TypeScript, JavaScript, HTML, and CSS.",
    },
    {
        "name": "5. ML Resume vs Data Analyst JD (Medium)",
        "expected": "medium",
        "resume": "Python, Pandas, Scikit-learn, SQL, built ML classification models.",
        "jd": "Data Analyst needing SQL, Tableau, Power BI, Excel, A/B testing, and Pandas.",
    },
    {
        "name": "6. Backend Dev vs DevOps JD (Medium)",
        "expected": "medium",
        "resume": "Python, Docker, Linux, Git, PostgreSQL, built REST APIs.",
        "jd": "DevOps Engineer skilled in Docker, Kubernetes, Terraform, AWS, CI/CD, and Linux.",
    },
    {
        "name": "7. Frontend Dev vs Fullstack JD (Medium)",
        "expected": "medium",
        "resume": "React, JavaScript, HTML, CSS, Tailwind, Redux.",
        "jd": "Fullstack Engineer needing React, JavaScript, Node.js, MongoDB, Docker, and AWS.",
    },
    {
        "name": "8. Frontend Dev vs ML Engineer JD (Low)",
        "expected": "low",
        "resume": "HTML, CSS, React, Figma, built responsive marketing websites.",
        "jd": "ML Engineer skilled in Python, Machine Learning, Pandas, SQL, PyTorch, and FAISS.",
    },
    {
        "name": "9. Graphic Designer vs Backend Dev JD (Low)",
        "expected": "low",
        "resume": "Photoshop, Illustrator, Figma, Canva, branding, typography, social media creatives.",
        "jd": "Backend Engineer proficient in Python, FastAPI, PostgreSQL, Redis, Docker, and Kafka.",
    },
    {
        "name": "10. Sales Exec vs Data Scientist JD (Low)",
        "expected": "low",
        "resume": "B2B sales, CRM, Salesforce, cold calling, lead generation, client negotiation.",
        "jd": "Data Scientist needing Python, Machine Learning, Statistics, SQL, TensorFlow, and NLP.",
    },
]


def label_from_score(score: float) -> str:
    if score >= 65:
        return "high"
    if score >= 40:
        return "medium"
    return "low"


def main():
    correct = 0
    print("\n=== Hybrid Matcher Evaluation (10 Labelled Pairs) ===\n")
    for pair in TEST_PAIRS:
        res = match_resume_to_jd(pair["resume"], pair["jd"])
        score = res["final_match_score"]
        pred = label_from_score(score)
        passed = pred == pair["expected"]
        if passed:
            correct += 1
        status = "PASS" if passed else "MISS"
        print(
            f"[{status}] {pair['name']} -> "
            f"Final: {score:.1f}% | "
            f"Skill: {res['skill_match_score']:.1f}%, "
            f"Semantic: {res['semantic_similarity']:.1f}%, "
            f"TF-IDF: {res['tfidf_similarity']:.1f}% | "
            f"pred={pred}, expected={pair['expected']}"
        )

    acc = (correct / len(TEST_PAIRS)) * 100
    print(f"\nAccuracy: {correct}/{len(TEST_PAIRS)} ({acc:.1f}%)\n")


if __name__ == "__main__":
    main()