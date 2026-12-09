"""Compare latency between builds of the assistant, using the same segments as the baseline.

    python scripts/compare_runs.py                         # every log in logs/ vs docs/perf/baseline-2026-12-08.json
    python scripts/compare_runs.py --logs logs --baseline docs/perf/baseline-2026-12-08.json
    python scripts/compare_runs.py --save-baseline docs/perf/my-baseline.json   # freeze current figures

Rows are grouped by the `build` column the assistant writes (version, commit and key settings).
Logs written before that column existed are grouped as "pre-0.2".

Camera comment segments (vision_latency*.csv, change events only):
    debounce          change first seen -> confirmed (debounce, or held back by the cooldown)
    queue_and_sentence  confirmed -> first sentence on screen, minus the model's first word
                        (= waiting behind earlier comments + writing the first sentence)
    first_word        camera context ready -> model's first token
    speech_start      text on screen -> first audio (falls back to TTS first-audio time)
    total             change first seen -> first audio
    frame_to_yolo, yolo   camera frame -> detector start, and detector time
Voice segments (latency*.csv):
    stt, first_word (LLM time to first token), total (end of speech -> first audio),
    prompt_eval and model_load (Ollama's own timings, from 0.3.3), prompt tokens (median),
    stt_timeout_rate (share of turns where Whisper hit its timeout)
Both: retry_rate (an answer mentioned undetected objects and was asked again) and
    blocked_rate (it did so twice and the "please try again" message was spoken).
    Logs from before the grounding check (pre-0.3) have no such events.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import pandas as pd

CAMERA = ["debounce", "queue_and_sentence", "first_word", "speech_start", "total", "frame_to_yolo", "yolo",
          "prompt_eval", "model_load"]
VOICE = ["stt", "first_word", "total", "prompt_eval", "model_load"]


def _load(pattern: str) -> pd.DataFrame:
    frames = []
    for f in sorted(glob.glob(pattern)):
        try:
            d = pd.read_csv(f)
        except Exception:  # noqa: BLE001 - an unreadable file shouldn't stop the comparison
            continue
        d["source_file"] = os.path.basename(f)
        frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def camera_segments(v: pd.DataFrame) -> pd.DataFrame:
    v = v[v.get("event", "change") == "change"].copy()
    if v.empty or "context_to_first_token_ms" not in v:
        return pd.DataFrame()
    speech = (v["e2e_ms"] - v["e2e_text_ms"]).fillna(v["tts_ttfa_ms"])
    out = pd.DataFrame({
        "build": v.get("build", pd.Series("pre-0.2", index=v.index)).fillna("pre-0.2"),
        "debounce": v["confirm_ms"],
        "first_word": v["context_to_first_token_ms"],
        "speech_start": speech,
        "total": v["e2e_ms"],
        "frame_to_yolo": v.get("frame_to_yolo_ms"),
        "yolo": v["detect_ms"],
        "prompt_eval": v.get("llm_prompt_ms"),
        "model_load": v.get("llm_load_ms"),
        "prompt_tokens": v.get("llm_prompt_tokens"),
        "events": v["events"].fillna("") if "events" in v else "",
    })
    # Template comments (0.3.5+) have no model step: count it as 0 rather than losing the row.
    out["queue_and_sentence"] = (out["total"] - out["debounce"] - out["first_word"].fillna(0)
                                 - out["speech_start"])
    return out.dropna(subset=["total"])


def voice_segments(t: pd.DataFrame) -> pd.DataFrame:
    if t.empty:
        return pd.DataFrame()
    return pd.DataFrame({
        "build": t.get("build", pd.Series("pre-0.2", index=t.index)).fillna("pre-0.2"),
        "stt": t["stt_ms"],
        "first_word": t["llm_ttft_ms"],
        "total": t["e2e_ms"],
        "prompt_eval": t.get("llm_prompt_ms"),
        "model_load": t.get("llm_load_ms"),
        "prompt_tokens": t.get("llm_prompt_tokens"),
        "stt_timeout": t["events"].fillna("").str.contains("stt_timeout"),
        "events": t["events"].fillna(""),
    })


def summarise(seg: pd.DataFrame, cols) -> dict:
    out = {}
    for build, g in seg.groupby("build", sort=False):
        row = {"n": int(len(g))}
        for c in cols:
            s = g[c].dropna()
            if len(s):
                row[c] = {"median_s": round(s.median() / 1000, 2), "mean_s": round(s.mean() / 1000, 2),
                          "p95_s": round(s.quantile(0.95) / 1000, 2)}
        if "prompt_tokens" in g and g["prompt_tokens"].notna().any():
            row["prompt_tokens"] = float(pd.to_numeric(g["prompt_tokens"], errors="coerce").median())
        if "stt_timeout" in g:
            row["stt_timeout_rate"] = round(float(g["stt_timeout"].mean()), 3)
        if "events" in g:
            ev = g["events"].astype(str)
            row["retry_rate"] = round(float(ev.str.contains("hallucination_retry").mean()), 3)
            row["blocked_rate"] = round(float(ev.str.contains("hallucination_blocked").mean()), 3)
        out[build] = row
    return out


def summary_from_logs(log_dir: str) -> dict:
    cam = camera_segments(_load(os.path.join(log_dir, "vision_latency*.csv")))
    voice = voice_segments(_load(os.path.join(log_dir, "latency*.csv")))
    return {"camera": summarise(cam, CAMERA) if not cam.empty else {},
            "voice": summarise(voice, VOICE) if not voice.empty else {}}


def _fmt(cur, base):
    if cur is None:
        return "–"
    if base is None:
        return f"{cur:.2f}"
    change = (cur - base) / base * 100 if base else 0.0
    return f"{cur:.2f} ({change:+.0f}%)"


def print_comparison(current: dict, baseline: dict | None) -> None:
    for kind, cols in (("camera", CAMERA), ("voice", VOICE)):
        builds = current.get(kind, {})
        if not builds:
            continue
        base = None
        if baseline:
            base_builds = baseline.get(kind, {})
            base = next(iter(base_builds.values()), None) if base_builds else None
        title = "Camera comments" if kind == "camera" else "Voice questions"
        print(f"\n{title}: median seconds (change vs baseline)")
        names = list(builds)
        header = f"{'segment':<20}" + ("baseline".rjust(14) if base else "") + "".join(n[:40].rjust(42) for n in names)
        print(header)
        rates = (["stt_timeout_rate"] if kind == "voice" else []) + ["retry_rate", "blocked_rate"]
        for c in cols + rates:
            if c in rates:
                b = base.get(c) if base else None
                line = f"{c.replace('_', ' '):<20}" + ((f"{b:.0%}" if b is not None else "–").rjust(14) if base else "")
                for n in names:
                    v = builds[n].get(c)
                    line += ("–" if v is None else f"{v:.0%}").rjust(42)
                print(line)
                continue
            b = base.get(c, {}).get("median_s") if base else None
            line = f"{c:<20}" + (("–" if b is None else f"{b:.2f}").rjust(14) if base else "")
            for n in names:
                line += _fmt(builds[n].get(c, {}).get("median_s"), b).rjust(42)
            print(line)
        if any("prompt_tokens" in builds[n] for n in names):
            print(f"{'prompt tokens':<20}" + ("–".rjust(14) if base else "")
                  + "".join((f"{builds[n]['prompt_tokens']:.0f}" if "prompt_tokens" in builds[n] else "–").rjust(42)
                            for n in names))
        print(f"{'turns / comments':<20}" + (str(base.get('n', '–')).rjust(14) if base else "")
              + "".join(str(builds[n]["n"]).rjust(42) for n in names))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--logs", default="logs")
    p.add_argument("--baseline", default="docs/perf/baseline-2026-12-08.json")
    p.add_argument("--save-baseline", metavar="FILE")
    args = p.parse_args()

    current = summary_from_logs(args.logs)
    if args.save_baseline:
        Path(args.save_baseline).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save_baseline).write_text(json.dumps(current, indent=2), encoding="utf-8")
        print(f"Saved {args.save_baseline}")
        return
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8")) if Path(args.baseline).exists() else None
    if baseline is None:
        print(f"(no baseline file at {args.baseline}; showing current logs only)")
    print_comparison(current, baseline)


if __name__ == "__main__":
    main()
