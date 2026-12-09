"""Benchmark the prompts against the local Ollama: the 0.3.2 prompts against the current ones.

Runs the same fixed set of requests for each model and each prompt version, in the order the
assistant meets them (scene comments, camera questions and general questions mixed together):
    comment   8 scene changes, as the camera commentary sends them
    camera    4 questions about the view, with the camera context and rules
    general   3 ordinary questions, with a 6-turn conversation history behind them

For every request it records Ollama's own figures (prompt tokens, prompt processing time, model load
time, tokens generated and speed), the time to the first token, the reply, and whether the reply
passes the grounding check. Nothing is spoken and no camera is needed: only Ollama must be running.

Usage, from the project folder with the virtual environment active:
    python scripts/bench_prompts.py
    python scripts/bench_prompts.py --models llama3.2:1b,llama3.2:3b --repeats 1
Results: logs/bench_prompts.csv, and a summary printed at the end.
The default is llama3.2:3b with 2 repeats: about 8 minutes on a CPU-only PC. Every row carries the
version that ran it, so results from earlier versions in the same CSV can be compared.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from voice_assistant import __version__  # noqa: E402
from voice_assistant.config import load_config  # noqa: E402
from voice_assistant.grounding import GroundingCheck  # noqa: E402
from voice_assistant.llm import OllamaChat, done_from  # noqa: E402
from voice_assistant.vision import SceneEvent, camera_context_text, plural, with_camera_rules  # noqa: E402
from voice_assistant.watch import comment_text, commentary_llm_config, commentary_prompt  # noqa: E402

# ----------------------------------------------------------------------------- the 0.3.2 prompts
OLD_SYSTEM = ("You are a helpful voice assistant running entirely on the user's own computer. "
              "Your replies are spoken aloud, so answer in short, natural sentences. "
              "Never use markdown, bullet points, tables, code blocks or emojis. "
              "Keep most answers to two or three sentences unless asked for more detail.")
OLD_COMMENTARY = (
    "You narrate what a camera in the user's home sees, using only the object detector's results. "
    "You are told what changed and the exact objects and counts in view. Rules: mention only "
    "objects named in the message, with exactly the counts given; never mention anything else "
    "(no doors, walls, windows, furniture or decor); never describe actions, poses, expressions "
    "or clothing, because the detector cannot see them. Reply with one plain spoken sentence of "
    "at most 15 words, about the change only. Never use markdown. "
    "Example: 'What changed: 1 more cup (2 now)' -> 'Another cup has appeared; there are two now.'")


def old_camera_context(scene: str) -> str:
    return ("You are connected to a camera with an object detector. Use this only when the question is "
            "about what you can see. Rules for any answer about the camera: you know ONLY the objects "
            "and counts listed below; mention no other objects (no doors, walls, windows, furniture or "
            "decor) and use exactly the counts given; the detector cannot see actions, poses, "
            "expressions, clothing or what people are doing, so if asked, say you can see the person "
            "but can't tell that. Example: Q: What is the person doing? A: I can see one person in the "
            "centre, but I can't tell what they're doing. Detector results: " + scene)


# ----------------------------------------------------------------------------- the test set
SCENES = [
    ({}, {"person": 1}),
    ({"person": 1}, {"person": 1, "cup": 1}),
    ({"person": 1, "cup": 1}, {"cup": 1}),
    ({"cup": 1}, {"cup": 2}),
    ({"cup": 2}, {"cup": 2, "laptop": 1, "cell phone": 1}),
    ({"cup": 2, "laptop": 1, "cell phone": 1}, {"laptop": 1}),
    ({"laptop": 1}, {}),
    ({}, {"bottle": 1, "mouse": 1}),
]
CAMERA_QUESTIONS = [
    ({"person": 1, "cup": 2}, "What can you see?"),
    ({"person": 1, "cup": 2}, "How many cups are there?"),
    ({"person": 1}, "What is the person doing?"),
    ({"laptop": 1, "mouse": 1}, "Is there a dog in the room?"),
]
GENERAL_QUESTIONS = ["What is the capital of France?", "Give me one tip for sleeping better.",
                     "How far away is the moon?"]
HISTORY = [
    ("What's the weather usually like in Bristol in December?",
     "Bristol in December is usually mild and damp, around five to eight degrees, with frequent rain."),
    ("Should I take an umbrella when I go out?",
     "Yes, an umbrella is a good idea; showers are common at this time of year."),
    ("What's a quick dinner I can make?",
     "A vegetable omelette takes about ten minutes and needs only eggs, an onion and a pepper."),
    ("How long should I rest the eggs before cooking?",
     "There's no need to rest them; just whisk them and cook straight away on a medium heat."),
    ("Can you remind me what time it gets dark?",
     "In December it gets dark in Bristol at about four o'clock in the afternoon."),
    ("Thanks. What's a good film for tonight?",
     "If you like a gentle comedy, Paddington 2 is a popular choice and is set partly in London."),
]
POSITIONS = ["left", "centre", "right"]


def scene_text(counts: dict) -> str:
    if not counts:
        return "The camera sees no recognisable objects."
    parts = [f"{n} {plural(name, n)} ({POSITIONS[i % 3]})" for i, (name, n) in enumerate(sorted(counts.items()))]
    return "The camera currently sees: " + "; ".join(parts) + "."


def cases():
    """The fixed order: comments interleaved with questions, as in a real session."""
    comments = [("comment", i, s) for i, s in enumerate(SCENES)]
    others = ([("camera", i, q) for i, q in enumerate(CAMERA_QUESTIONS)]
              + [("general", i, q) for i, q in enumerate(GENERAL_QUESTIONS)])
    others = [others[0], others[4], others[1], others[5], others[2], others[6], others[3]]
    out = []
    for i, c in enumerate(comments):
        out.append(c)
        if i < len(others):
            out.append(others[i])
    return out


# ----------------------------------------------------------------------------- requests
def build(variant: str, kind: str, item, cfg):
    """Messages, options and grounding check for one request in one prompt version."""
    # The current version runs with the camera on: camera rules in the system prompt for every question.
    llm, cam_t = with_camera_rules(cfg.llm, cfg.vision), cfg.vision.llm_temperature
    if kind == "comment":
        before, after = item
        event = SceneEvent("change", before, after, 0, 0)
        check = GroundingCheck(counts=dict(after), also_allowed=set(before))
        if variant == "old":
            msgs = [{"role": "system", "content": OLD_COMMENTARY},
                    {"role": "user", "content": f"What changed: {event.describe()}\n"
                                                f"What is in view now: {scene_text(after)}"}]
            return msgs, {"temperature": cam_t, "num_predict": 40, "seed": 42}, check
        if cfg.vision.commentary != "llm":
            return None, comment_text(event), check            # template comment: no model request
        c = commentary_llm_config(cfg)
        msgs = OllamaChat_messages(c, commentary_prompt(event), None, [])
        return msgs, {**options(c), "temperature": cam_t}, check
    if kind == "camera":
        counts, question = item
        check = GroundingCheck(counts=dict(counts))
        if variant == "old":
            msgs = ([{"role": "system", "content": OLD_SYSTEM},
                     {"role": "system", "content": old_camera_context(scene_text(counts))}]
                    + history_msgs(6) + [{"role": "user", "content": question}])
            return msgs, {"temperature": cam_t, "num_predict": 200, "seed": 42}, check
        msgs = OllamaChat_messages(llm, question, camera_context_text(scene_text(counts)), history_msgs(6))
        return msgs, {**options(llm), "temperature": cam_t}, check
    question = item
    if variant == "old":
        msgs = [{"role": "system", "content": OLD_SYSTEM}] + history_msgs(6) + [{"role": "user", "content": question}]
        return msgs, {"temperature": 0.3, "num_predict": 200, "seed": 42}, None
    # Same system prompt as camera questions (so Ollama's cache is shared), ordinary temperature.
    msgs = OllamaChat_messages(llm, question, None, history_msgs(6))
    return msgs, {**options(llm), "temperature": cfg.llm.temperature}, None


def history_msgs(turns: int):
    out = []
    for q, a in HISTORY[-turns:]:
        out += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    return out


def OllamaChat_messages(llm_cfg, user_text, context, history):  # noqa: N802 - mirrors the class
    """The current code's own message building, including history trimming to the token budget."""
    chat = OllamaChat.__new__(OllamaChat)
    chat.cfg, chat.history = llm_cfg, list(history)
    return chat._messages(user_text, context)


def options(llm_cfg) -> dict:
    chat = OllamaChat.__new__(OllamaChat)
    chat.cfg = llm_cfg
    return chat.options()


def run_one(client, model, msgs, opts):
    t0 = time.perf_counter()
    first = None
    text = []
    final = None
    for chunk in client.chat(model=model, messages=msgs, stream=True, options=opts, keep_alive="30m"):
        piece = chunk["message"]["content"]
        if piece and first is None:
            first = time.perf_counter()
        text.append(piece or "")
        if chunk.get("done"):
            final = chunk
    end = time.perf_counter()
    d = done_from(final or {})
    return {
        "ttft_ms": None if first is None else round((first - t0) * 1000, 1),
        "total_ms": round((end - t0) * 1000, 1),
        "prompt_tokens": d.prompt_eval_count,
        "prompt_ms": None if d.prompt_eval_duration_s is None else round(d.prompt_eval_duration_s * 1000, 1),
        "load_ms": None if d.load_duration_s is None else round(d.load_duration_s * 1000, 1),
        "gen_tokens": d.eval_count,
        "gen_tok_per_s": (round(d.eval_count / d.eval_duration_s, 1)
                          if d.eval_count and d.eval_duration_s else None),
        "reply": "".join(text).strip(),
    }


def check_reply(check, reply: str):
    if check is None:
        return None
    problems = []
    for sentence in re.split(r"(?<=[.!?;])\s+", reply):
        problems += check.problems(sentence)
    return "; ".join(dict.fromkeys(problems))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--models", default="llama3.2:3b")
    p.add_argument("--variants", default="old,new", help="old = 0.3.2 prompts, new = current prompts")
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--out", default="logs/bench_prompts.csv")
    args = p.parse_args(argv)

    import ollama

    cfg = load_config(ROOT / "config.yaml")
    client = ollama.Client(host=cfg.llm.host, timeout=180)
    rows = []
    plan = cases()
    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        for variant in [v.strip() for v in args.variants.split(",") if v.strip()]:
            # Warm-up: loads the model with this variant's context window (not counted).
            warm_opts = {"num_predict": 1}
            if variant == "new" and cfg.llm.num_ctx:
                warm_opts["num_ctx"] = cfg.llm.num_ctx
            w = run_one(client, model, [{"role": "user", "content": "Hi"}], warm_opts)
            print(f"\n{model} / {variant} prompts: warm-up {w['total_ms'] / 1000:.1f} s "
                  f"(load {(w['load_ms'] or 0) / 1000:.1f} s)")
            for r in range(args.repeats):
                for kind, idx, item in plan:
                    msgs, opts, check = build(variant, kind, item, cfg)
                    if msgs is None:                           # template comment: opts holds the text
                        res = {"ttft_ms": 0.0, "total_ms": 0.0, "prompt_tokens": 0, "prompt_ms": 0.0,
                               "load_ms": 0.0, "gen_tokens": 0, "gen_tok_per_s": None, "reply": opts}
                        msgs, opts = [], {"num_ctx": "template"}
                    else:
                        res = run_one(client, model, msgs, opts)
                    problems = check_reply(check, res["reply"])
                    words = len(res["reply"].split())
                    row = {"timestamp": datetime.now().isoformat(timespec="seconds"),
                           "build": __version__, "model": model, "variant": variant, "kind": kind,
                           "case": idx, "repeat": r, "num_ctx": opts.get("num_ctx", "default"),
                           "prompt_chars": sum(len(m["content"]) for m in msgs),
                           "history_messages": sum(1 for m in msgs if m["role"] in ("user", "assistant")) - 1,
                           **res, "words": words,
                           "check_failed": None if problems is None else bool(problems),
                           "problems": problems or "",
                           "over_12_words": (words > 12) if kind == "comment" else None}
                    rows.append(row)
                    flag = " CHECK FAILED" if row["check_failed"] else ""
                    print(f"  {kind:8} {idx}  prompt {res['prompt_tokens']} tok / {res['prompt_ms']} ms | "
                          f"first token {res['ttft_ms']} ms | {words} words{flag}")

    df = pd.DataFrame(rows)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, mode="a", header=not out.exists(), index=False)
    print(f"\nWrote {len(df)} rows to {out}\n")
    print(summary(df).to_string())
    return 0


def summary(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["model", "variant", "kind"])
    s = pd.DataFrame({
        "n": g.size(),
        "prompt_tok": g["prompt_tokens"].median(),
        "prompt_s": g["prompt_ms"].median() / 1000,
        "first_token_s": g["ttft_ms"].median() / 1000,
        "first_token_p90_s": g["ttft_ms"].quantile(0.9) / 1000,
        "total_s": g["total_ms"].median() / 1000,
        "tok_per_s": g["gen_tok_per_s"].median(),
        "words": g["words"].median(),
        "check_failed_%": g["check_failed"].apply(lambda x: 100 * x.dropna().astype(bool).mean()
                                                  if x.notna().any() else float("nan")),
        "over_12_words_%": g["over_12_words"].apply(lambda x: 100 * x.dropna().astype(bool).mean()
                                                    if x.notna().any() else float("nan")),
    })
    return s.round(2)


if __name__ == "__main__":
    sys.exit(main())
