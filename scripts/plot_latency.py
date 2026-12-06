"""Visualise the latency budget from logs/latency.csv.

    python scripts/plot_latency.py                       # all turns
    python scripts/plot_latency.py --last 20             # most recent 20 turns
    python scripts/plot_latency.py --out docs/latency.png

Produces:
  1. A stacked bar per turn showing where the end-to-end time went.
  2. A P50 / P95 summary table per (STT model, LLM model, TTS engine) configuration.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

STAGES = [
    ("stt_ms", "Speech-to-text", "#4C72B0"),
    ("llm_ttft_ms", "LLM time to first token", "#DD8452"),
    ("sentence_wait_ms", "Wait for first full sentence", "#C9A227"),
    ("tts_ttfa_ms", "TTS first audio", "#55A868"),
    ("other_ms", "Other / queueing", "#8C8C8C"),
]


def load(path: str, last: int | None) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["e2e_answer_ms"].notna()].copy()     # skip turns where nothing was answered
    if last:
        df = df.tail(last)
    df["sentence_wait_ms"] = (df["first_sentence_ms"] - df["llm_ttft_ms"]).clip(lower=0)
    known = df[["stt_ms", "llm_ttft_ms", "sentence_wait_ms", "tts_ttfa_ms"]].fillna(0).sum(axis=1)
    df["other_ms"] = (df["e2e_answer_ms"] - known).clip(lower=0)
    df["config"] = df["stt_model"] + " | " + df["llm_model"] + " | " + df["tts_engine"]
    return df.reset_index(drop=True)


def summary(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["stt_ms", "llm_ttft_ms", "tts_ttfa_ms", "e2e_answer_ms", "llm_tokens_per_s"]
    g = df.groupby("config")[cols]
    out = pd.concat({"P50": g.quantile(0.5), "P95": g.quantile(0.95)}, axis=1).round(0)
    out[("n", "turns")] = df.groupby("config").size()
    return out


def plot(df: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(max(8, len(df) * 0.45), 5))
    bottom = pd.Series(0.0, index=df.index)
    for col, label, color in STAGES:
        vals = df[col].fillna(0)
        ax.bar(df.index, vals, bottom=bottom, label=label, color=color, width=0.75)
        bottom += vals
    ax.axhline(1500, color="#C44E52", linestyle="--", linewidth=1, label="1.5 s target")
    ax.set_xlabel("Turn")
    ax.set_ylabel("Milliseconds from end of speech to first answer audio")
    ax.set_title("Voice assistant latency budget per turn")
    ax.set_xticks(df.index)
    ax.set_xticklabels(df["turn"].astype(int), fontsize=8)
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"Saved chart to {out}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="logs/latency.csv")
    p.add_argument("--last", type=int)
    p.add_argument("--out", default="logs/latency_budget.png")
    args = p.parse_args()

    df = load(args.csv, args.last)
    if df.empty:
        print("No completed turns in the log yet.")
        return
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary(df))
    plot(df, Path(args.out))


if __name__ == "__main__":
    main()
