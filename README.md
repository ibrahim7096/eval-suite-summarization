# LLM Summarization Showdown

A small eval suite that compares how well different free LLMs summarize news
articles. Instead of just calling an API and printing the result, this
project scores each model's output against a rubric (length, factual
coverage) and an LLM-as-judge grader, then charts the results.

## Why this project

Anyone can call an LLM API. Building a system that *measures whether an LLM
is actually good at a task* is a different, more in-demand skill — the kind
used internally at companies shipping AI features.

## Models compared

| Model | Provider |
|---|---|
| GPT-OSS 120B | Groq (free) |
| GPT-OSS 20B | Groq (free) |
| Qwen3.6 27B | Groq (free) |
| Qwen3.8 27B | Groq (free) |

(Model line-ups on free tiers change over time — if one of these IDs stops
working, check the provider's docs and swap it in `scripts/call_models.py`.)

## How it works

1. **`articles/articles.json`** — 10 short sample news articles (written for
   this project). Swap in real articles anytime.
2. **`scripts/run_summarization.py`** — sends every article to every model,
   asking for a 3-sentence summary. Saves raw outputs to
   `results/summaries.json`.
3. **`scripts/score_summaries.py`** — scores each summary two ways:
   - Rule-based: is the length right? does it mention the article's key
     facts (numbers, names)?
   - LLM-as-judge: a separate model grades each summary 1-10 on accuracy,
     completeness, and conciseness.
   Saves everything to `results/scores.csv`.
4. **`scripts/visualize_results.py`** — averages the scores per model and
   produces `results/model_comparison.png` plus a summary table.

## Setup

```bash
# 1. Create a virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your API key
cp .env.example .env
# then open .env and paste in your Groq API key
```

Get a free key here: https://console.groq.com → API Keys

## Running the eval

```bash
cd scripts
python run_summarization.py
python score_summaries.py
python visualize_results.py
```

Results land in the `results/` folder:
- `summaries.json` — raw model outputs
- `scores.csv` — per-summary scores
- `summary_table.csv` — averaged scores per model
- `model_comparison.png` — bar chart

## Findings

Ran the full eval on 10 sample articles across all 4 models (40 summaries total, each graded by rule-based checks plus an LLM-as-judge).

**Overall judge score (accuracy + completeness + conciseness, averaged):**

| Model | Overall | Accuracy | Completeness | Conciseness | Fact coverage | Correct length |
|---|---|---|---|---|---|---|
| **Qwen3.8 27B** | **9.5** | 10.0 | 9.4 | 9.1 | 82% | 100% |
| GPT-OSS 120B | 9.3 | 9.7 | 9.3 | 9.0 | 65% | 100% |
| GPT-OSS 20B | 7.6 | 9.7 | 4.8 | 8.3 | 44% | 50% |
| Qwen3.6 27B | 3.4 | 4.5 | 3.1 | 2.7 | 89% | 0% |

**Qwen3.8 27B was the clear winner** — perfect accuracy, the highest completeness score, and it followed the 3-sentence instruction every single time.

**GPT-OSS 120B was a close second**, with nearly identical accuracy and completeness, also always respecting the length limit.

**GPT-OSS 20B was accurate but incomplete.** It never invented facts (9.7 accuracy) but consistently left out important details (4.8 completeness), and only followed the length instruction about half the time.

**Qwen3.6 27B was the clear underperformer, and its failure mode was the most interesting finding.** It scored *highest* on raw "fact coverage" (89%) — but that number is misleading: it never once respected the 3-sentence limit, instead writing 15-20 sentence "summaries" every time. Mentioning more facts is trivial when you're barely summarizing at all. The LLM-as-judge caught what the simple rule-based check missed, scoring it lowest on completeness (3.1) and conciseness (2.7) despite the high coverage number.

**Takeaway:** a single metric like "fact coverage" can reward a model for ignoring instructions rather than summarizing well. Combining a cheap rule-based check (sentence count) with a qualitative LLM-as-judge score gives a much more reliable picture than either method alone.

## Possible extensions

- Add more articles or a different task (Q&A, product descriptions).
- Add more models (OpenRouter, Together AI, Hugging Face).
- Try multiple judge models and check how much they agree with each other.
- Add a human-scored subset to sanity-check the LLM judge.
