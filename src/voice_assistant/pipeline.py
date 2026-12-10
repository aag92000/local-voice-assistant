"""The turn pipeline:  transcript -> Ollama (streaming) -> sentences -> TTS -> speaker.

Three stages run concurrently so the assistant starts talking after the first sentence:

    main thread      : reads tokens from Ollama, splits them into sentences
    tts thread       : synthesises each sentence as soon as it arrives
    playback thread  : plays audio clips in order while the next one is being synthesised

Resilience (Phase 3) lives here too: every wait has a timeout, and each failure mode
has a defined, spoken fallback instead of silence or a crash.
"""
from __future__ import annotations

import queue
import threading
import time
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .config import Config
from .latency import TurnTimer
from .llm import Done, Failed, Token
from .text_utils import SentenceSplitter

_SENTINEL = object()


class _Ungrounded(Exception):
    """A sentence mentioned objects the camera did not detect."""

    def __init__(self, problems):
        super().__init__("; ".join(problems))
        self.problems = problems


class BusyFlag:
    """Set while speech recognition or the language model is working. On a CPU-only PC the
    camera detector watches it and slows down, so the answer gets the processor."""

    def __init__(self):
        self._lock = threading.Lock()
        self._count = 0

    @property
    def busy(self) -> bool:
        return self._count > 0

    @contextmanager
    def hold(self):
        with self._lock:
            self._count += 1
        try:
            yield
        finally:
            with self._lock:
                self._count -= 1


@dataclass
class SpeechItem:
    text: str
    is_filler: bool = False


@dataclass
class AudioItem:
    audio: np.ndarray
    sample_rate: int
    is_filler: bool = False
    text: str = ""


class Assistant:
    def __init__(self, cfg: Config, stt, llm, tts, tts_fallback, speaker, verbose: bool = True):
        self.cfg = cfg
        self.stt = stt
        self.llm = llm
        self.tts = tts
        self.tts_fallback = tts_fallback
        self.speaker = speaker
        self.verbose = verbose
        self._stt_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stt")
        # Shared with the camera detector, which slows down while this is set (see BusyFlag).
        self.busy = BusyFlag()
        # Optional callable returning extra context for each turn, e.g. the current camera view.
        # If it has a `last_frame_time` attribute, the age of that picture is logged too.
        self.context_provider = None
        # Optional callable(sentence, timer) that shows reply text as soon as each sentence is
        # ready; called with None after the last sentence. It marks text_shown / reply_shown.
        self.on_text = None

    # ------------------------------------------------------------------ STT
    def transcribe(self, audio: np.ndarray, timer: TurnTimer) -> Optional[str]:
        with self.busy.hold():
            return self._transcribe(audio, timer)

    def _transcribe(self, audio: np.ndarray, timer: TurnTimer) -> Optional[str]:
        """Transcribe with a timeout. Returns None (and speaks a prompt) if nothing usable was heard."""
        future = self._stt_pool.submit(self.stt.transcribe, audio)
        try:
            text = future.result(timeout=self.cfg.stt.timeout_s)
        except FutureTimeout:
            timer.event("stt_timeout")
            # The stuck call can't be killed; give future turns a fresh worker.
            self._stt_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stt")
            text = ""
        except Exception as exc:  # noqa: BLE001
            timer.event("stt_error")
            self._log(f"[stt] error: {exc}")
            text = ""
        timer.mark("stt_done")
        text = text.strip()
        timer.transcript = text
        if len(text) < 2:
            if "stt_timeout" not in timer.events and "stt_error" not in timer.events:
                timer.event("stt_empty")
            self.say(self.cfg.fallback_phrases.stt_empty, timer)
            return None
        return text

    # ------------------------------------------------------------- one turn
    def respond(self, user_text: str, timer: TurnTimer, check=None) -> str:
        """Answer out loud. `check(sentence) -> problems` (see grounding.py), if given or provided
        by the context provider, must pass for every sentence before it is shown or spoken."""
        with self.busy.hold():
            return self._respond(user_text, timer, check)

    def _respond(self, user_text: str, timer: TurnTimer, check=None) -> str:
        cfg, phrases = self.cfg.llm, self.cfg.fallback_phrases
        speech_q: "queue.Queue" = queue.Queue()
        audio_q: "queue.Queue" = queue.Queue()
        tts_thread = threading.Thread(target=self._tts_worker, args=(speech_q, audio_q, timer), daemon=True)
        play_thread = threading.Thread(target=self._playback_worker, args=(audio_q, timer), daemon=True)
        tts_thread.start()
        play_thread.start()

        context = None
        from .grounding import is_visual_question

        # The camera view and its rules go only with questions about the camera (comments pass a check
        # and no provider). Otherwise the rules leak: "capital of France?" got "I can see the Eiffel Tower".
        about_camera = check is not None or is_visual_question(user_text)
        if self.context_provider is not None and about_camera:
            try:
                context = self.context_provider()
                timer.mark("context_ready")
                timer.context_frame_time = getattr(self.context_provider, "last_frame_time", None)
            except Exception as exc:  # noqa: BLE001 - missing context must not block an answer
                timer.event("context_error")
                self._log(f"[context] unavailable: {exc}")
        if check is None and context and hasattr(self.context_provider, "make_check"):
            check = self.context_provider.make_check()     # every answer about the camera is checked

        reply_parts: list = []
        spoken: set = set()
        sentences_sent = 0
        filler_spoken = False
        prompt = user_text
        attempts = 2 if check is not None else 1      # one retry when an answer is not grounded

        def send(sentence: str) -> None:
            nonlocal sentences_sent
            if check is not None:
                problems = check(sentence)
                if problems:
                    raise _Ungrounded(problems)    # nothing of this sentence is shown or spoken
            if sentence in spoken:                 # already said before a retry
                return
            if sentences_sent == 0:
                timer.mark("first_sentence")
            self._show_text(sentence, timer)          # text first: it is ready before the audio
            speech_q.put(SpeechItem(sentence))
            spoken.add(sentence)
            sentences_sent += 1

        try:
            for attempt in range(attempts):
                cancel = threading.Event()
                timer.mark("llm_request")
                started = time.perf_counter()
                tokens_q = (self.llm.stream(prompt, cancel, context) if context
                            else self.llm.stream(prompt, cancel))
                splitter = SentenceSplitter()
                parts: list = []
                got_first_token = False
                try:
                    while True:
                        # Choose how long to wait for the next item, depending on where we are.
                        if not got_first_token:
                            waited = time.perf_counter() - started
                            if not filler_spoken:
                                wait = max(0.0, cfg.first_token_soft_timeout_s - waited)
                            else:
                                wait = max(0.0, cfg.first_token_hard_timeout_s - waited)
                        else:
                            wait = cfg.inter_token_timeout_s

                        try:
                            item = tokens_q.get(timeout=wait)
                        except queue.Empty:
                            if not got_first_token and not filler_spoken:
                                filler_spoken = True
                                timer.event("filler_spoken")
                                speech_q.put(SpeechItem(phrases.filler, is_filler=True))
                                continue
                            cancel.set()
                            if not got_first_token:
                                timer.event("llm_timeout")
                                speech_q.put(SpeechItem(phrases.llm_failed, is_filler=True))
                            else:
                                timer.event("llm_stalled")
                                for s in splitter.flush():
                                    send(s)
                                speech_q.put(SpeechItem(phrases.llm_stalled, is_filler=True))
                            break

                        if isinstance(item, Token):
                            if not got_first_token:
                                got_first_token = True
                                timer.mark("llm_first_token")
                            parts.append(item.text)
                            for s in splitter.feed(item.text):
                                send(s)
                        elif isinstance(item, Done):
                            timer.mark("llm_done", overwrite=True)
                            timer.llm_tokens = item.eval_count
                            timer.llm_eval_s = item.eval_duration_s
                            timer.llm_prompt_tokens = getattr(item, "prompt_eval_count", None)
                            timer.llm_prompt_s = getattr(item, "prompt_eval_duration_s", None)
                            timer.llm_load_s = getattr(item, "load_duration_s", None)
                            for s in splitter.flush():
                                send(s)
                            break
                        elif isinstance(item, Failed):
                            timer.event("llm_error")
                            self._log(f"[llm] error: {item.error}")
                            for s in splitter.flush():
                                send(s)
                            speech_q.put(SpeechItem(phrases.llm_failed if not parts else phrases.llm_stalled,
                                                    is_filler=True))
                            break
                    reply_parts = parts
                    break                                     # finished (or failed) without inventing
                except _Ungrounded as ungrounded:
                    cancel.set()
                    problems = "; ".join(ungrounded.problems)
                    if attempt + 1 < attempts:
                        timer.event("hallucination_retry")
                        self._log(f"[grounding] answer mentioned {problems}; asking again")
                        prompt = (f"{user_text}\n\n(Wrong: {problems}. The camera sees only "
                                  f"{check.allowed_text()}. Answer again with only these.)")
                    else:
                        timer.event("hallucination_blocked")
                        self._log(f"[grounding] answer still mentioned {problems}; discarded")
                        speech_q.put(SpeechItem(phrases.hallucinated, is_filler=True))
                        reply_parts = []
        except KeyboardInterrupt:
            self.speaker.stop()
            raise
        finally:
            if sentences_sent:
                self._show_text(None, timer)
            speech_q.put(_SENTINEL)

        tts_thread.join()
        play_thread.join()
        timer.mark("turn_end")
        reply = "".join(reply_parts).strip()
        timer.reply = reply
        if reply and "llm_error" not in timer.events:
            self.llm.remember(user_text, reply)
        return reply

    def _show_text(self, sentence: Optional[str], timer: TurnTimer) -> None:
        if self.on_text is None:
            return
        try:
            self.on_text(sentence, timer)
        except Exception as exc:  # noqa: BLE001 - a display problem must not stop the answer
            self._log(f"[display] {exc}")

    def announce(self, text: str, timer: TurnTimer, speak: Optional[str] = None) -> None:
        """Show a ready-made comment (template scene comments; no model involved) and speak `speak`,
        which defaults to the whole text; "" shows it without speaking. Marks the same points as a
        model reply, so the latency logs stay comparable."""
        timer.mark("first_sentence")
        self._show_text(text, timer)
        self._show_text(None, timer)
        timer.reply = text
        speak = text if speak is None else speak
        if not speak:
            timer.event("text_only")
            # The iPad confirms the text is on screen a moment later; wait for that (up to 1.5 s) so
            # the log can time text-only comments too. Spoken comments get it while the voice plays.
            if self.on_text is not None:
                deadline = time.perf_counter() + 1.5
                while "text_shown" not in timer.marks and time.perf_counter() < deadline:
                    time.sleep(0.02)
            return
        audio, sr = self._synthesize(speak, timer)
        timer.mark("tts_first_audio")
        # The text already went to the screen through on_text: send the audio without it, or the
        # iPad shows the comment twice (as with answers, only fallback phrases carry their text).
        shown_text = "" if self.on_text is not None else text
        try:
            self.speaker.play(audio, sr, on_start=lambda: timer.mark("playback_start"), text=shown_text)
        except Exception as exc:  # noqa: BLE001
            timer.event("playback_error")
            self._log(f"[audio] playback failed ({exc.__class__.__name__}: {exc})")
            print(f"Assistant (text only): {speak}")

    def say(self, text: str, timer: Optional[TurnTimer] = None) -> None:
        """Speak a fixed phrase (fallback messages, greetings)."""
        audio, sr = self._synthesize(text, timer)
        on_start = (lambda: timer.mark("playback_start")) if timer is not None else None
        try:
            self.speaker.play(audio, sr, on_start=on_start, text=text)
        except Exception as exc:  # noqa: BLE001
            if timer is not None:
                timer.event("playback_error")
            self._log(f"[audio] playback failed ({exc.__class__.__name__}: {exc})")
            print(f"Assistant (text only): {text}")

    # -------------------------------------------------------------- workers
    def _synthesize(self, text: str, timer: Optional[TurnTimer]):
        try:
            return self.tts.synthesize(text)
        except Exception as exc:  # noqa: BLE001
            if timer is not None:
                timer.event("tts_fallback")
            self._log(f"[tts] {self.tts.name} failed ({exc}); using fallback")
            if self.tts_fallback is not None:
                try:
                    return self.tts_fallback.synthesize(text)
                except Exception as exc2:  # noqa: BLE001
                    self._log(f"[tts] fallback failed too ({exc2})")
            if timer is not None:
                timer.event("tts_failed")
            print(f"Assistant (text only): {text}")
            return np.zeros(0, dtype=np.float32), 16000

    def _tts_worker(self, speech_q, audio_q, timer: TurnTimer) -> None:
        first_real = True
        while True:
            item = speech_q.get()
            if item is _SENTINEL:
                audio_q.put(_SENTINEL)
                return
            audio, sr = self._synthesize(item.text, timer)
            if not item.is_filler and first_real:
                timer.mark("tts_first_audio")
                first_real = False
            audio_q.put(AudioItem(audio, sr, item.is_filler, item.text))

    def _playback_worker(self, audio_q, timer: TurnTimer) -> None:
        while True:
            item = audio_q.get()
            if item is _SENTINEL:
                return
            try:
                self._play_item(item, timer)
            except Exception as exc:  # noqa: BLE001 - a broken speaker must not kill the turn
                if "playback_error" not in timer.events:
                    timer.event("playback_error")
                    self._log(f"[audio] playback failed ({exc.__class__.__name__}: {exc}). "
                              f"Replies are still printed. Check the output device in config.yaml "
                              f"(python -m voice_assistant --list-devices).")

    def _play_item(self, item: "AudioItem", timer: TurnTimer) -> None:
        def started() -> None:
            # The first sound the user hears - filler or real answer - is what they perceive.
            # For a remote client this fires when the client reports playback has begun.
            timer.mark("playback_start")
            if not item.is_filler:
                timer.mark("answer_playback")

        # Answer text already went to the screen through on_text; send only fallback phrases' text.
        text = item.text if (item.is_filler or self.on_text is None) else ""
        self.speaker.play(item.audio, item.sample_rate, on_start=started, text=text)

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg)
