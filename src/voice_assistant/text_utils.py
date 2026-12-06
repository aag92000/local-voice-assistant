"""Turn a stream of LLM tokens into speakable sentences."""
from __future__ import annotations

import re
from typing import Iterable, Iterator, List

# Abbreviations that end in a full stop but don't end a sentence.
_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e",
    "approx", "no", "fig", "inc", "ltd", "co", "dept", "est",
}

_MIN_CHARS = 12  # avoid sending tiny fragments like "Yes." on their own... unless the reply ends


def clean_for_speech(text: str) -> str:
    """Strip markdown and symbols that TTS engines read out badly."""
    text = re.sub(r"```.*?```", " ", text, flags=re.S)       # code blocks
    text = re.sub(r"`([^`]*)`", r"\1", text)                   # inline code
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)       # links
    text = re.sub(r"^\s*#{1,6}\s*", "", text, flags=re.M)      # headings
    text = re.sub(r"^\s*[-*•]\s+", "", text, flags=re.M)       # bullets
    text = re.sub(r"^\s*\d+[.)]\s+", "", text, flags=re.M)     # numbered lists
    text = re.sub(r"[*_~#>|]", "", text)                        # emphasis etc.
    text = re.sub(r"[\U0001F300-\U0001FAFF☀-➿]", "", text)  # emojis
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _is_sentence_end(buffer: str, idx: int) -> bool:
    ch = buffer[idx]
    if ch in "!?\n":
        return True
    if ch in ".:;":
        # need a following whitespace to be sure (e.g. not "3.14" or "e.g.")
        if idx + 1 >= len(buffer) or not buffer[idx + 1].isspace():
            return False
        if ch == ".":
            word = re.findall(r"([A-Za-z.]+)$", buffer[:idx])
            if word and word[0].lower().rstrip(".") in _ABBREVIATIONS:
                return False
            if re.search(r"\b[A-Z]$", buffer[:idx]):  # initials like "J. Smith"
                return False
        return True
    return False


class SentenceSplitter:
    """Feed tokens in, get complete sentences out as soon as they are ready."""

    def __init__(self, min_chars: int = _MIN_CHARS):
        self.buffer = ""
        self.min_chars = min_chars

    def feed(self, token: str) -> List[str]:
        self.buffer += token
        out: List[str] = []
        start = 0
        i = 0
        while i < len(self.buffer):
            if _is_sentence_end(self.buffer, i):
                candidate = self.buffer[start:i + 1]
                if len(candidate.strip()) >= self.min_chars:
                    cleaned = clean_for_speech(candidate)
                    if cleaned:
                        out.append(cleaned)
                    start = i + 1
            i += 1
        self.buffer = self.buffer[start:]
        return out

    def flush(self) -> List[str]:
        cleaned = clean_for_speech(self.buffer)
        self.buffer = ""
        return [cleaned] if cleaned else []


def split_stream(tokens: Iterable[str]) -> Iterator[str]:
    splitter = SentenceSplitter()
    for tok in tokens:
        yield from splitter.feed(tok)
    yield from splitter.flush()
