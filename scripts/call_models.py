"""
call_models.py
----------------
Small helper functions that send a prompt to a model and return the text
it generated. Keeping these in one file means the rest of the project
doesn't need to care HOW each API works.
"""

import os
import time
import requests

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_URL_TEMPLATE = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def call_groq(model_id: str, prompt: str, api_key: str, timeout: int = 60, max_tokens: int = 300) -> dict:
    """
    Calls a Groq model (OpenAI-compatible chat endpoint).
    Returns a dict: {"text": "...", "latency_seconds": 1.23, "error": None}
    """
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.3,
        "max_tokens": max_tokens,
    }

    start = time.time()
    try:
        response = requests.post(GROQ_URL, headers=headers, json=payload, timeout=timeout)
        response.raise_for_status()
        data = response.json()
        text = data["choices"][0]["message"]["content"].strip()
        return {"text": text, "latency_seconds": round(time.time() - start, 2), "error": None}
    except Exception as e:
        return {"text": "", "latency_seconds": round(time.time() - start, 2), "error": str(e)}


def call_gemini(model_id: str, prompt: str, api_key: str, timeout: int = 60) -> dict:
    """
    Calls a Gemini model via Google AI Studio's generateContent endpoint.
    Returns the same shape as call_groq() so the rest of the code doesn't
    need to know which provider it's talking to.
    """
    url = GEMINI_URL_TEMPLATE.format(model=model_id)
    params = {"key": api_key}
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": 300},
    }

    start = time.time()
    try:
        response = requests.post(url, params=params, json=payload, timeout=timeout)
        response.raise_for_status()
        data = response.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
        return {"text": text, "latency_seconds": round(time.time() - start, 2), "error": None}
    except Exception as e:
        return {"text": "", "latency_seconds": round(time.time() - start, 2), "error": str(e)}


# ---------------------------------------------------------------------------
# MODELS TO TEST
# ---------------------------------------------------------------------------
# Each entry says which provider to use, which model ID to send, and a
# short display name used in charts and tables.
#
# NOTE: Free model line-ups change over time. If a model ID below returns
# an error, check console.groq.com/docs/models or ai.google.dev/models
# and swap in the current free model ID.
MODELS = [
    {"display_name": "GPT-OSS 120B",  "provider": "groq", "model_id": "openai/gpt-oss-120b"},
    {"display_name": "GPT-OSS 20B",   "provider": "groq", "model_id": "openai/gpt-oss-20b"},
    {"display_name": "Qwen3.6 27B",   "provider": "groq", "model_id": "qwen/qwen3.6-27b"},
    {"display_name": "Qwen3.8 27B",   "provider": "groq", "model_id": "qwen/qwen3.8-27b"},
]


def call_model(model_entry: dict, prompt: str, groq_key: str, google_key: str) -> dict:
    """Routes the call to the right provider based on model_entry['provider']."""
    if model_entry["provider"] == "groq":
        return call_groq(model_entry["model_id"], prompt, groq_key)
    elif model_entry["provider"] == "google":
        return call_gemini(model_entry["model_id"], prompt, google_key)
    else:
        raise ValueError(f"Unknown provider: {model_entry['provider']}")
