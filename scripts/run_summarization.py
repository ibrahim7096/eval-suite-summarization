"""
run_summarization.py
---------------------
Step 1 of the eval: send every article to every model and save what each
model says. Run this first.

Usage:
    python scripts/run_summarization.py
"""

import os
import json
import time
from dotenv import load_dotenv
from call_models import MODELS, call_model

load_dotenv()

GROQ_KEY = os.getenv("GROQ_API_KEY")
GOOGLE_KEY = os.getenv("GOOGLE_API_KEY")

ARTICLES_PATH = os.path.join(os.path.dirname(__file__), "..", "articles", "articles.json")
RESULTS_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "summaries.json")

PROMPT_TEMPLATE = """Summarize the following news article in exactly 3 sentences.
Only include facts that are stated in the article. Do not add opinions or information
that isn't in the text.

Article:
{article_text}

3-sentence summary:"""


def main():
    if not GROQ_KEY or not GOOGLE_KEY:
        print("Missing API key(s). Make sure GROQ_API_KEY and GOOGLE_API_KEY are set in your .env file.")
        return

    with open(ARTICLES_PATH, "r") as f:
        articles = json.load(f)

    results = []
    total_calls = len(articles) * len(MODELS)
    call_num = 0

    for article in articles:
        prompt = PROMPT_TEMPLATE.format(article_text=article["text"])

        for model_entry in MODELS:
            call_num += 1
            print(f"[{call_num}/{total_calls}] {model_entry['display_name']} -> Article {article['id']}: {article['title']}")

            output = call_model(model_entry, prompt, GROQ_KEY, GOOGLE_KEY)

            if output["error"]:
                print(f"    ! Error: {output['error']}")

            results.append({
                "article_id": article["id"],
                "article_title": article["title"],
                "article_text": article["text"],
                "model": model_entry["display_name"],
                "summary": output["text"],
                "latency_seconds": output["latency_seconds"],
                "error": output["error"],
            })

            time.sleep(1)  # be polite to free-tier rate limits

    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nDone. Saved {len(results)} summaries to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
