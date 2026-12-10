"""Grounding check: does a sentence about the camera mention only what YOLO actually detected?

YOLO recognises the 80 COCO classes. The language model only ever sees a list of detected
classes and counts, so any object it mentions must be (a) a COCO class (b) present in that
list, and (c) said in the right number. Anything else is invented.

A sentence is checked word by word against:
  - the COCO class names, with plurals and everyday synonyms ("someone" -> person,
    "phone" -> cell phone, "sofa" -> couch);
  - a list of common things YOLO cannot detect at all (doors, walls, windows, furniture...);
  - number words in front of a class ("two", "a second", "both") against the detected count.
Mentions inside a negation ("no dog", "can't see any furniture") are not claims and are skipped.

This is deliberately simple and transparent: a vocabulary check, not a language model judging
another language model. It catches the common failures seen in the logs; a noun outside both
lists (and not a COCO class) is not caught, which is why the prompt rules come first.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
]

# Everyday words for COCO classes (singular forms; plurals are handled automatically).
SYNONYMS: Dict[str, str] = {
    "people": "person", "someone": "person", "somebody": "person", "man": "person", "men": "person",
    "woman": "person", "women": "person", "guy": "person", "lady": "person", "boy": "person",
    "girl": "person", "child": "person", "children": "person", "kid": "person", "individual": "person",
    "adult": "person", "figure": "person", "visitor": "person",
    "phone": "cell phone", "mobile": "cell phone", "smartphone": "cell phone", "cellphone": "cell phone",
    "computer": "laptop", "notebook": "laptop", "television": "tv", "monitor": "tv",
    "sofa": "couch", "settee": "couch", "table": "dining table", "desk": "dining table",
    "plant": "potted plant", "houseplant": "potted plant", "mug": "cup", "glass": "wine glass",
    "bag": "handbag", "purse": "handbag", "rucksack": "backpack", "fridge": "refrigerator",
    "bike": "bicycle", "motorbike": "motorcycle", "plane": "airplane", "ball": "sports ball",
    "teddy": "teddy bear", "hairdryer": "hair drier", "controller": "remote", "doughnut": "donut",
    "puppy": "dog", "kitten": "cat", "seat": "chair", "stool": "chair", "armchair": "chair",
}

# Common things in a room that YOLO cannot detect at all: mentioning one is always invented.
UNDETECTABLE = {
    "door", "doorway", "wall", "window", "floor", "ceiling", "furniture", "decor", "decoration",
    "curtain", "blind", "rug", "carpet", "lamp", "light", "shelf", "shelves", "bookshelf", "cabinet",
    "cupboard", "drawer", "wardrobe", "picture", "painting", "poster", "photo", "mirror", "box",
    "paper", "document", "pen", "pencil", "notepad", "hat", "cap", "shirt", "jacket", "coat",
    "glasses", "spectacles", "headphones", "earphones", "cushion", "pillow", "blanket", "plate",
    "pan", "kettle", "fan", "heater", "radiator", "stairs", "staircase", "plug", "cable", "wire",
    "charger", "speaker", "router", "printer", "tablet", "ipad", "camera", "tripod", "towel",
    "basket", "bin", "jar", "candle", "flower", "flowers", "tree", "trees", "sky", "grass",
}
# "camera" is allowed as a word about the assistant itself, not as a seen object.
UNDETECTABLE.discard("camera")

NUMBERS = {"one": 1, "single": 1, "lone": 1, "two": 2, "second": 2, "both": 2, "pair": 2, "couple": 2,
           "three": 3, "third": 3, "four": 4, "fourth": 4, "five": 5, "six": 6, "seven": 7,
           "eight": 8, "nine": 9, "ten": 10, "zero": 0}
NEGATIONS = {"no", "not", "none", "without", "nor", "never", "nobody", "nothing", "any", "cannot",
             "cant", "can't", "dont", "don't", "isnt", "isn't", "arent", "aren't", "devoid", "neither",
             "fewer", "lost"}
DEPARTED = {"longer", "left", "gone", "disappeared", "removed", "vanished", "departed"}
_MULTI = sorted((c for c in COCO_CLASSES if " " in c), key=len, reverse=True)
_SINGLE = {c for c in COCO_CLASSES if " " not in c}


def _singular(word: str) -> str:
    for cand in (word, word[:-1] if word.endswith("s") else None,
                 word[:-2] if word.endswith("es") else None,
                 word[:-3] + "y" if word.endswith("ies") else None):
        if cand and (cand in _SINGLE or cand in SYNONYMS or cand in UNDETECTABLE):
            return cand
    return word


@dataclass
class Mention:
    word: str
    cls: Optional[str]          # COCO class, or None for an undetectable object
    count: Optional[int]        # a number said in front of it, if any
    plural: bool = False
    phrase: str = ""            # the words as written, for the feedback message
    relative: bool = False      # "another cup", "more cups": at least one must be in view now


_BARE = {w: n for w, n in NUMBERS.items() if w in ("zero", "one", "two", "three", "four", "five", "six",
                                                   "seven", "eight", "nine", "ten")}


def _bare_count(words: List[str], i: int) -> Optional[int]:
    """A number with no object after it, followed by "now": "there are two now"."""
    w = words[i]
    if i + 1 >= len(words) or words[i + 1] != "now":
        return None
    if any(x in NEGATIONS for x in words[max(0, i - 4):i]):
        return None
    if w.isdigit():
        return int(w)
    return _BARE.get(w)


def find_mentions(sentence: str) -> List[Mention]:
    text = sentence.lower().replace("’", "'")
    for name in _MULTI:                                    # "cell phone" before "phone"
        text = re.sub(rf"\b{name}(e?s)?\b", name.replace(" ", "_"), text)
    words = re.findall(r"[a-z0-9_']+", text)
    mentions: List[Mention] = []
    for i, raw in enumerate(words):
        bare = _bare_count(words, i)
        if bare is not None:
            classes = {m.cls for m in mentions if m.cls}
            if len(classes) == 1:                          # "1 more cup appeared; there are two now"
                cls = classes.pop()
                mentions.append(Mention(cls, cls, bare, phrase=f"{raw} now"))
            continue
        window = words[max(0, i - 4):i]
        if any(w in NEGATIONS for w in window):
            continue                                       # "no dog", "can't see any furniture"
        word = raw.replace("_", " ")
        base = word if " " in word else _singular(word)
        cls = word if word in COCO_CLASSES else (base if base in _SINGLE else SYNONYMS.get(base))
        if cls is None and base not in UNDETECTABLE:
            continue
        prev = words[i - 1] if i else ""
        count = int(prev) if prev.isdigit() else NUMBERS.get(prev)   # "1 person" as well as "one person"
        relative = prev in ("another", "more") and cls is not None
        if count is not None and set(words[i + 1:i + 7]) & DEPARTED:
            count = None                                   # "1 cup no longer in view": how many left
        if relative:
            count = None                                   # relative: judged by the counts themselves
        plural = base != word or word in ("people", "men", "women", "children")
        phrase = f"{prev} {word}" if count is not None or relative else word
        mentions.append(Mention(word, cls, count, plural, phrase, relative))
    return mentions


@dataclass
class GroundingCheck:
    """Per-turn check. `counts` is what the camera sees; `also_allowed` are classes that may be
    named without being in view (e.g. something that just left the scene)."""
    counts: Dict[str, int]
    also_allowed: Iterable[str] = field(default_factory=set)
    names_present: Iterable[str] = field(default_factory=set)   # people recognised in view now
    names_known: Iterable[str] = field(default_factory=set)     # everyone enrolled

    def problems(self, sentence: str) -> List[str]:
        allowed = set(self.counts) | set(self.also_allowed)
        found: List[str] = []
        present = {n.lower() for n in self.names_present}
        for name in self.names_known:                    # "I can see Mum" when Mum isn't recognised
            if name.lower() not in present and re.search(rf"\b{re.escape(name)}\b", sentence, re.IGNORECASE):
                found.append(f"'{name}' (not recognised in view)")
        for m in find_mentions(sentence):
            if m.cls is None:
                found.append(f"'{m.word}' (the camera cannot detect that)")
            elif m.cls not in allowed:
                found.append(f"'{m.word}' (no {m.cls} was detected)")
            elif m.relative and self.counts.get(m.cls, 0) == 0:
                # "Another person has appeared" while nobody is in view.
                found.append(f"'{m.phrase or m.word}' (the camera sees 0 {m.cls})")
            elif m.count is not None and m.count != self.counts.get(m.cls, 0):
                # Also catches "there is one cell phone now" when the phone has just gone (0 now).
                found.append(f"'{m.phrase}' (the camera sees {self.counts.get(m.cls, 0)} {m.cls})")
        return list(dict.fromkeys(found))

    def __call__(self, sentence: str) -> List[str]:
        return self.problems(sentence)

    def allowed_text(self) -> str:
        if not self.counts:
            return "nothing recognisable"
        text = ", ".join(f"{n} x {c}" for c, n in sorted(self.counts.items()))
        if self.names_present:
            text += " (recognised: " + ", ".join(sorted(self.names_present)) + ")"
        return text


# Words that on their own make a question about the camera.
VISUAL_QUESTION = re.compile(
    r"\b(see|seeing|seen|look|looking|camera|view|visible|show me|watch|watching|spot|notice|"
    r"scene|surroundings|what is around|what's around|describe the room|this room|"
    r"in front|in the room|in here|around (?:me|here|you)|anyone|anybody|nobody|who is here|who's here|"
    r"what is here|what's here|what is there|what's there)\b",
    re.IGNORECASE)
# With an object the detector knows ("how many cups", "is there a dog", "what is the person doing").
OBJECT_QUESTION = re.compile(
    r"\b(how many|is there|are there|any|where|doing|holding|wearing|here|there|now|still)\b", re.IGNORECASE)


def is_visual_question(text: str) -> bool:
    """Is this question about what the camera sees? Only those get the camera view, the camera rules
    and the check. "What is the capital of France?" must not: in 0.3.6 it was answered with
    "I can see the Eiffel Tower". A question counts if it uses a seeing word, or names an object
    the detector knows together with a word like "how many", "is there" or "doing"."""
    if VISUAL_QUESTION.search(text):
        return True
    if OBJECT_QUESTION.search(text):
        return any(m.cls is not None for m in find_mentions(text))
    return False
