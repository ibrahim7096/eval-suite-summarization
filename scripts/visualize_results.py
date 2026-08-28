"""
visualize_results.py
----------------------
Step 3 of the eval: turn scores.csv into something you can put in your
README or CV project page.

Run this LAST:
    python scripts/visualize_results.py
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

SCORES_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "scores.csv")
CHART_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "model_comparison.png")
SUMMARY_TABLE_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "summary_table.csv")


def main():
    df = pd.read_csv(SCORES_PATH)

    # Average each metric per model
    summary = df.groupby("model").agg(
        avg_accuracy=("judge_accuracy", "mean"),
        avg_completeness=("judge_completeness", "mean"),
        avg_conciseness=("judge_conciseness", "mean"),
        avg_fact_coverage=("fact_coverage", "mean"),
        length_ok_rate=("length_ok", "mean"),
        avg_latency_seconds=("latency_seconds", "mean"),
        error_rate=("had_error", "mean"),
    ).round(2)

    summary.to_csv(SUMMARY_TABLE_PATH)
    print("=== Summary Table ===")
    print(summary)
    print(f"\nSaved table to {SUMMARY_TABLE_PATH}")

    # Bar chart: overall judge score (average of accuracy, completeness, conciseness) per model
    summary["overall_judge_score"] = summary[
        ["avg_accuracy", "avg_completeness", "avg_conciseness"]
    ].mean(axis=1)

    plt.figure(figsize=(8, 5))
    bars = plt.bar(summary.index, summary["overall_judge_score"], color="#4C72B0")
    plt.ylabel("Average judge score (0-10)")
    plt.title("Summarization quality by model")
    plt.ylim(0, 10)
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, height + 0.1, f"{height:.1f}", ha="center")
    plt.tight_layout()
    plt.savefig(CHART_PATH)
    print(f"Saved chart to {CHART_PATH}")


if __name__ == "__main__":
    main()
