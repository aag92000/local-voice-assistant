"""Streaming chat with a local model through Ollama.

Tokens are produced on a background thread and handed over through a queue,
so the pipeline can wait with timeouts (and speak a filler phrase) instead of
blocking on a network call that might never return.
"""
from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from typing import Iterator, List, Optional, Union

from .config import LlmConfig


@dataclass
class Token:
    text: str


@dataclass
class Done:
    eval_count: Optional[int] = None
    eval_duration_s: Optional[float] = None
    prompt_eval_count: Optional[int] = None      # prompt tokens Ollama had to process (not cached)
    prompt_eval_duration_s: Optional[float] = None
    load_duration_s: Optional[float] = None      # time spent loading the model for this request


def estimate_tokens(text: str) -> int:
    """Rough token count for English text (about 4 characters per token), plus message overhead.
    Used only to keep the prompt inside the context window; the logs record Ollama's exact count."""
    return len(text) // 4 + 4


@dataclass
class Failed:
    error: BaseException


StreamItem = Union[Token, Done, Failed]


class OllamaChat:
    def __init__(self, cfg: LlmConfig):
        import ollama

        self.cfg = cfg
        # httpx timeout: a read timeout also catches a stream that stalls between chunks
        self.client = ollama.Client(host=cfg.host, timeout=cfg.first_token_hard_timeout_s + 5)
        self.history: List[dict] = []

    # ----- health checks ---------------------------------------------------
    def check(self) -> None:
        """Fail early with a helpful message if Ollama isn't running or the model isn't pulled."""
        try:
            models = self.client.list()
        except Exception as exc:
            raise RuntimeError(
                f"Cannot reach Ollama at {self.cfg.host}. Is the Ollama app running? ({exc})"
            ) from exc
        names = {getattr(m, "model", None) or m.get("model") for m in models.models}
        wanted = self.cfg.model if ":" in self.cfg.model else f"{self.cfg.model}:latest"
        if wanted not in names:
            raise RuntimeError(
                f"Model '{self.cfg.model}' not found in Ollama. Run:  ollama pull {self.cfg.model}"
            )

    def options(self, camera: bool = False) -> dict:
        temperature = self.cfg.temperature
        if camera and self.cfg.camera_temperature is not None:
            temperature = self.cfg.camera_temperature
        options = {"temperature": temperature, "num_predict": self.cfg.num_predict}
        if self.cfg.num_ctx:
            options["num_ctx"] = self.cfg.num_ctx
        if self.cfg.seed is not None:
            options["seed"] = self.cfg.seed
        return options

    def warm_up(self) -> None:
        """Load the model into memory so the first real turn isn't slowed by loading. Loaded with the
        same context window as real requests: a different num_ctx would make Ollama reload it."""
        options = {"num_ctx": self.cfg.num_ctx} if self.cfg.num_ctx else None
        self.client.generate(model=self.cfg.model, prompt="", keep_alive=self.cfg.keep_alive, options=options)

    # ----- chat ------------------------------------------------------------
    def prompt_budget(self) -> Optional[int]:
        """Tokens the prompt may use: the context window minus room for the answer and a margin
        for the chat template. None when no context window is set."""
        if not self.cfg.num_ctx:
            return None
        return self.cfg.num_ctx - self.cfg.num_predict - 64

    def _messages(self, user_text: str, context: Optional[str] = None) -> List[dict]:
        keep = self.history[-2 * self.cfg.max_history_turns:] if self.cfg.max_history_turns else []
        prompt = (self.cfg.camera_system_prompt if context and self.cfg.camera_system_prompt
                  else self.cfg.system_prompt)
        system = [{"role": "system", "content": prompt.strip()}]
        # Fresh context (e.g. the camera view) for this turn only: not stored in history, so old views
        # never pile up. It goes in the user turn, AFTER the history: the system prompt and history then
        # stay an unchanged prompt start that Ollama can reuse from its cache when the scene changes.
        # (Ollama reads about 26 prompt tokens/s with 3b on this CPU, so re-reading costs seconds.)
        user = {"role": "user", "content": f"{context}\n\nQuestion: {user_text}" if context else user_text}
        budget = self.prompt_budget()
        if budget is not None:
            # Past the context window, Ollama silently drops the START of the prompt, which holds
            # the system prompt and the camera rules. Drop the oldest history instead.
            fixed = sum(estimate_tokens(m["content"]) for m in (*system, user))
            while keep and fixed + sum(estimate_tokens(m["content"]) for m in keep) > budget:
                keep = keep[2:]
        return [*system, *keep, user]

    def remember(self, user_text: str, reply: str) -> None:
        self.history += [{"role": "user", "content": user_text},
                         {"role": "assistant", "content": reply}]

    def stream(self, user_text: str, cancel: threading.Event,
               context: Optional[str] = None) -> "queue.Queue[StreamItem]":
        """Start generating in the background. Read Token/Done/Failed items from the queue."""
        out: "queue.Queue[StreamItem]" = queue.Queue()
        options = self.options(camera=bool(context))
        messages = self._messages(user_text, context)

        def worker():
            try:
                for chunk in self.client.chat(
                    model=self.cfg.model, messages=messages, stream=True,
                    options=options, keep_alive=self.cfg.keep_alive,
                ):
                    if cancel.is_set():
                        return
                    text = chunk["message"]["content"]
                    if text:
                        out.put(Token(text))
                    if chunk.get("done"):
                        out.put(done_from(chunk))
                        return
                out.put(Done())
            except BaseException as exc:  # noqa: BLE001 - report every failure to the pipeline
                out.put(Failed(exc))

        threading.Thread(target=worker, daemon=True, name="ollama-stream").start()
        return out


def done_from(chunk) -> Done:
    """Ollama's final chunk carries its own timings (in nanoseconds)."""
    def s(key):
        v = chunk.get(key)
        return v / 1e9 if v else None

    return Done(chunk.get("eval_count"), s("eval_duration"), chunk.get("prompt_eval_count"),
                s("prompt_eval_duration"), s("load_duration"))


def iter_tokens(q: "queue.Queue[StreamItem]") -> Iterator[StreamItem]:
    """Convenience for tests and scripts without timeouts."""
    while True:
        item = q.get()
        yield item
        if not isinstance(item, Token):
            return
