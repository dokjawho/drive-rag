"""Asks the sample questions against a running server and writes the real replies
to a Markdown file.

    python -m scripts.run_samples [output.md] [base_url]
"""
import sys
from pathlib import Path

import requests

QUESTIONS = [
    "What is our refund policy?",
    "What are our company policies on compliance?",
    "How many earned leaves does an intern get?",
    "What is the hotel limit for grade G7 in a Tier 2 city?",
    "What should I do if I lose my laptop?",
    "What does SOP-SEC-014 cover?",
    "What is the annual learning budget?",
    "What are the payment terms with Kaveri Logistics?",
    "When are supplier deliveries?",
    "What is the CEO's salary?",
    "What is our stock option policy?",
]


def main() -> None:
    out = sys.argv[1] if len(sys.argv) > 1 else "docs/SAMPLE_QUERIES.md"
    base = (sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:8000").rstrip("/")
    health = requests.get(f"{base}/health", timeout=10).json()
    if not health["chunks"]:
        sys.exit("Nothing is indexed yet. Run POST /sync-drive first.")
    if not health["llm"]["ok"]:
        sys.exit("The language model is not ready: " + health["llm"]["note"])
    lines = ["# Sample queries and outputs", "", f"Recorded by `scripts/run_samples.py` with the model `{health['llm']['model']}`.", ""]
    for q in QUESTIONS:
        r = requests.post(f"{base}/ask", json={"query": q}, timeout=300)
        r.raise_for_status()
        a = r.json()
        print(f"\nQ: {q}\nA: {a['answer']}\n   {a['sources']} ({a['mode']})" + (f"\n   ! {a['warning']}" if a["warning"] else ""))
        lines += [f"## {q}", "", a["answer"], "", "Sources: " + (", ".join(f"`{s}`" for s in a["sources"]) or "none"), ""]
        if a["warning"]:
            lines += [f"Warning: {a['warning']}", ""]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text("\n".join(lines), encoding="utf-8")
    print("\nSaved to", out)


if __name__ == "__main__":
    main()
