"""
score_summaries.py
--------------------
Step 2 of the eval: read the summaries produced by run_summarization.py
and score each one two ways:

  1. Rule-based checks (fast, free, no API calls):
       - Is it close to 3 sentences?
       - Does it mention the key facts (numbers, names) from the article?

  2. LLM-as-judge (uses one Groq model to grade the others):
       - Accuracy, completeness, conciseness, each out of 10.

Run this AFTER run_summarization.py:
    python scripts/score_summaries.py
"""

import os
import re
import json
import time
import pandas as pd
from dotenv import load_dotenv
from call_models import call_groq

load_dotenv()
GROQ_KEY = os.getenv("GROQ_API_KEY")

RESULTS_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "summaries.json")
SCORES_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "scores.csv")

JUDGE_MODEL = "openai/gpt-oss-120b"  # used only as an impartial grader

JUDGE_PROMPT = """You are grading an AI-generated summary of a news article. Be strict and objective.

ARTICLE:
{article_text}

SUMMARY TO GRADE:
{summary}

Score the summary on three criteria, each from 1 (bad) to 10 (excellent):
- accuracy: does it only state facts that are actually in the article (no made-up info)?
- completeness: does it cover the article's most important points?
- conciseness: is it appropriately short and free of filler?

Respond with ONLY a JSON object in this exact format, nothing else:
{{"accuracy": <number>, "completeness": <number>, "conciseness": <number>}}"""


def count_sentences(text: str) -> int:
    sentences = re.split(r"[.!?]+", text.strip())
    return len([s for s in sentences if s.strip()])


def extract_key_facts(article_text: str) -> list:
    """Pulls out numbers and capitalized words/phrases as a rough proxy for 'important facts'."""
    numbers = re.findall(r"\b\d[\d,\.]*\s?(?:percent|million|kilometers|meters|rupees|dollars)?\b", article_text)
    proper_nouns = re.findall(r"\b[A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+)*\b", article_text)
    facts = set(numbers) | set(proper_nouns)
    # drop very short/common tokens that aren't useful signals
    return [f for f in facts if len(f) > 2]


def coverage_score(summary: str, key_facts: list) -> float:
    if not key_facts:
        return 0.0
    hits = sum(1 for fact in key_facts if fact.lower() in summary.lower())
    return round(hits / len(key_facts), 2)


def get_judge_score(article_text: str, summary: str) -> dict:
    if not summary.strip():
        return {"accuracy": 0, "completeness": 0, "conciseness": 0}

    prompt = JUDGE_PROMPT.format(article_text=article_text, summary=summary)

    # Retry up to 4 times if we get rate-limited (free tier = limited requests per minute)
    for attempt in range(4):
        output = call_groq(JUDGE_MODEL, prompt, GROQ_KEY, max_tokens=800)

        if output["error"] and "429" in output["error"]:
            wait_time = 15 * (attempt + 1)  # 15s, 30s, 45s, 60s
            print(f"    ! Rate limited, waiting {wait_time}s before retry...")
            time.sleep(wait_time)
            continue

        if output["error"]:
            print(f"    ! Judge API error: {output['error']}")
            return {"accuracy": None, "completeness": None, "conciseness": None}

        try:
            cleaned = output["text"].replace("```json", "").replace("```", "").strip()
            match = re.search(r"\{[^{}]*\}", cleaned, re.DOTALL)
            if match:
                cleaned = match.group(0)
            return json.loads(cleaned)
        except Exception as e:
            print(f"    ! Judge parse failed: {e} | raw text was: {repr(output['text'][:200])}")
            return {"accuracy": None, "completeness": None, "conciseness": None}

    print("    ! Gave up after repeated rate limiting.")
    return {"accuracy": None, "completeness": None, "conciseness": None}


def main():
    if not GROQ_KEY:
        print("Missing GROQ_API_KEY in your .env file.")
        return

    with open(RESULTS_PATH, "r") as f:
        results = json.load(f)

    rows = []
    for i, r in enumerate(results, 1):
        print(f"[{i}/{len(results)}] Scoring {r['model']} on article {r['article_id']}...")

        summary = r["summary"]
        sentence_count = count_sentences(summary)
        length_ok = 1 if 2 <= sentence_count <= 4 else 0

        key_facts = extract_key_facts(r["article_text"])
        coverage = coverage_score(summary, key_facts)

        judge = get_judge_score(r["article_text"], summary)
        time.sleep(3)

        rows.append({
            "article_id": r["article_id"],
            "model": r["model"],
            "sentence_count": sentence_count,
            "length_ok": length_ok,
            "fact_coverage": coverage,
            "judge_accuracy": judge.get("accuracy"),
            "judge_completeness": judge.get("completeness"),
            "judge_conciseness": judge.get("conciseness"),
            "latency_seconds": r["latency_seconds"],
            "had_error": bool(r["error"]),
        })

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(SCORES_PATH), exist_ok=True)
    df.to_csv(SCORES_PATH, index=False)
    print(f"\nDone. Saved scores to {SCORES_PATH}")


if __name__ == "__main__":
    main()
