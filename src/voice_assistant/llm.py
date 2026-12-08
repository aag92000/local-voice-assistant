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

    def warm_up(self) -> None:
        """Load the model into memory so the first real turn isn't slowed by loading."""
        self.client.generate(model=self.cfg.model, prompt="", keep_alive=self.cfg.keep_alive)

    # ----- chat ------------------------------------------------------------
    def _messages(self, user_text: str, context: Optional[str] = None) -> List[dict]:
        keep = self.history[-2 * self.cfg.max_history_turns:] if self.cfg.max_history_turns else []
        system = [{"role": "system", "content": self.cfg.system_prompt.strip()}]
        if context:
            # Fresh context (e.g. the camera view) for this turn only: it is not stored in history,
            # so old views never pile up or contradict the current one.
            system.append({"role": "system", "content": context})
        return [*system, *keep, {"role": "user", "content": user_text}]

    def remember(self, user_text: str, reply: str) -> None:
        self.history += [{"role": "user", "content": user_text},
                         {"role": "assistant", "content": reply}]

    def stream(self, user_text: str, cancel: threading.Event,
               context: Optional[str] = None) -> "queue.Queue[StreamItem]":
        """Start generating in the background. Read Token/Done/Failed items from the queue."""
        out: "queue.Queue[StreamItem]" = queue.Queue()
        options = {"temperature": self.cfg.temperature, "num_predict": self.cfg.num_predict}
        if self.cfg.seed is not None:
            options["seed"] = self.cfg.seed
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
                        dur = chunk.get("eval_duration")
                        out.put(Done(chunk.get("eval_count"), dur / 1e9 if dur else None))
                        return
                out.put(Done())
            except BaseException as exc:  # noqa: BLE001 - report every failure to the pipeline
                out.put(Failed(exc))

        threading.Thread(target=worker, daemon=True, name="ollama-stream").start()
        return out


def iter_tokens(q: "queue.Queue[StreamItem]") -> Iterator[StreamItem]:
    """Convenience for tests and scripts without timeouts."""
    while True:
        item = q.get()
        yield item
        if not isinstance(item, Token):
            return
