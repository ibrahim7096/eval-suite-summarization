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
| Llama 3.3 70B | Groq (free) |
| GPT-OSS 20B | Groq (free) |
| Qwen3 32B | Groq (free) |
| Gemini 2.5 Flash | Google AI Studio (free) |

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

# 3. Add your API keys
cp .env.example .env
# then open .env and paste in your Groq and Google AI Studio keys
```

Get free keys here:
- Groq: https://console.groq.com → API Keys
- Google AI Studio: https://aistudio.google.com → Get API Key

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

*(Fill this in after running it — this is the part that actually shows up
well on a CV/portfolio: what did you find surprising? Which model was most
accurate vs. fastest vs. most concise? Did any model hallucinate facts?)*

## Possible extensions

- Add more articles or a different task (Q&A, product descriptions).
- Add more models (OpenRouter, Together AI, Hugging Face).
- Try multiple judge models and check how much they agree with each other.
- Add a human-scored subset to sanity-check the LLM judge.
