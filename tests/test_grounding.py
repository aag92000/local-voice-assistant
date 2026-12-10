"""Suppressing invented objects: prompt rules, temperature 0, sentence check, retry, fallback.
The failing sentences are the real ones from the 2026-12-08 logs."""
import pytest

from test_pipeline import FakeLLM, FakeSpeaker, FakeTTS, tokens
from voice_assistant.config import Config, load_config
from voice_assistant.grounding import GroundingCheck, find_mentions, is_visual_question
from voice_assistant.latency import TurnTimer
from voice_assistant.llm import Done
from voice_assistant.pipeline import Assistant
from voice_assistant.watch import commentary_llm_config


# ------------------------------------------------------------------ the check itself
@pytest.mark.parametrize("sentence,counts,also,problem", [
    ("The laptop now has a second mouse sitting next to it.", {"laptop": 1, "mouse": 1}, set(), "second mouse"),
    ("You're still looking at the person, but now they're standing in front of a door.", {"person": 1}, set(), "door"),
    ("The person is sitting in a chair, facing the camera.", {"person": 1}, set(), "chair"),
    ("There are two cups and a bottle.", {"cup": 1, "bottle": 1}, set(), "two cups"),
    ("A cat is sleeping by the window.", {"cat": 1}, set(), "window"),
])
def test_invented_objects_are_caught(sentence, counts, also, problem):
    problems = GroundingCheck(counts, also).problems(sentence)
    assert problems and problem in problems[0]


@pytest.mark.parametrize("sentence,counts,also", [
    ("The room is empty except for the single laptop sitting in the centre.", {"laptop": 1}, {"person"}),
    ("The room has lost one bottle, but the laptop remains in the centre.", {"laptop": 1}, {"bottle"}),
    ("The empty room is now completely bare and devoid of any furniture or decor.", {}, {"person"}),
    ("I can see two people and a cell phone on the left.", {"person": 2, "cell phone": 1}, set()),
    ("Someone has just joined you.", {"person": 2}, set()),
    ("I can't see any dog here.", {"person": 1}, set()),
    ("I can see one person in the centre, but I can't tell what they're doing.", {"person": 1}, set()),
    ("A person is on the left with a dog.", {"person": 1, "dog": 1}, set()),
])
def test_grounded_sentences_pass(sentence, counts, also):
    assert GroundingCheck(counts, also).problems(sentence) == []


def test_synonyms_and_multiword_classes():
    kinds = {m.cls for m in find_mentions("A man with his phone sat on the sofa by a potted plant and a teddy bear.")}
    assert kinds == {"person", "cell phone", "couch", "potted plant", "teddy bear"}


def test_only_camera_questions_are_checked():
    assert is_visual_question("What do you see?") and is_visual_question("How many people are there?")
    assert not is_visual_question("Should I take an umbrella tomorrow?")
    for q in ("What can you see?", "How many cups are there?", "What is the person doing?",
              "Is there a dog in the room?", "Is anyone here?", "What's in front of me?", "Is the laptop still there?"):
        assert is_visual_question(q), q
    for q in ("What is the capital of France?", "Give me one tip for sleeping better.",
              "How far away is the moon?", "What time does the train leave?", "What's the weather like?",
              "How many days are in a leap year?", "Who wrote Hamlet?"):
        assert not is_visual_question(q), q


# ------------------------------------------------------------------ retry and fallback
class ScriptedLLM(FakeLLM):
    """Returns a different scripted answer on each call, and records every prompt."""

    def __init__(self, answers):
        super().__init__([])
        self.answers, self.prompts = list(answers), []

    def stream(self, user_text, cancel, context=None):
        self.prompts.append(user_text)
        self.script = tokens(self.answers.pop(0)) + [(0, Done(5, 0.1))]
        return super().stream(user_text, cancel, context)


def assistant_with(answers):
    cfg = Config()
    llm = ScriptedLLM(answers)
    a = Assistant(cfg, None, llm, FakeTTS(), None, FakeSpeaker(), verbose=False)
    t = TurnTimer(turn=1)
    t.mark("speech_end")
    return a, llm, t


CHECK = GroundingCheck({"laptop": 1, "mouse": 1})


def test_grounded_answer_is_spoken_once_without_retry():
    a, llm, t = assistant_with(["A mouse has appeared next to the laptop."])
    assert a.respond("q", t, check=CHECK) == "A mouse has appeared next to the laptop."
    assert len(llm.prompts) == 1 and "hallucination_retry" not in t.events


def test_invented_object_triggers_one_retry_and_is_never_spoken():
    a, llm, t = assistant_with(["The laptop now has a second mouse sitting next to it.",
                                "A mouse has appeared next to the laptop."])
    reply = a.respond("q", t, check=CHECK)
    assert reply == "A mouse has appeared next to the laptop."
    assert a.tts.spoken == ["A mouse has appeared next to the laptop."]      # the bad sentence was not said
    assert t.events == ["hallucination_retry"]
    assert "second mouse" in llm.prompts[1] and "1 x laptop, 1 x mouse" in llm.prompts[1]


def test_second_invention_gives_the_try_again_message():
    a, llm, t = assistant_with(["There is a second mouse by the door.", "Two mice sit by the window."])
    reply = a.respond("q", t, check=CHECK)
    assert reply == "" and a.llm.history == []                                # nothing remembered
    assert a.tts.spoken == [a.cfg.fallback_phrases.hallucinated]
    assert "try again" in a.cfg.fallback_phrases.hallucinated
    assert t.events == ["hallucination_retry", "hallucination_blocked"]


def test_grounded_first_sentence_is_not_repeated_after_a_retry():
    a, llm, t = assistant_with(["I can see a laptop. There is also a door.",
                                "I can see a laptop. There is also a mouse."])
    a.respond("q", t, check=CHECK)
    assert a.tts.spoken == ["I can see a laptop.", "There is also a mouse."]


def test_questions_not_about_the_camera_are_not_checked():
    class Ctx:
        last_frame_time = None

        def __call__(self):
            return "camera context"

        def make_check(self):
            return CHECK

    a, llm, t = assistant_with(["Yes, take an umbrella; rain is likely."])
    a.context_provider = Ctx()
    assert a.respond("Should I take an umbrella tomorrow?", t) == "Yes, take an umbrella; rain is likely."
    assert t.events == []


# ------------------------------------------------------------------ prompt rules and temperature
def test_temperature_zero_and_prompt_rules():
    cfg = load_config("config.yaml")
    assert cfg.vision.llm_temperature == 0
    c = commentary_llm_config(cfg)
    assert c.temperature == 0
    for rule in ("Name only the objects and counts given", "no actions, poses, positions, rooms"):
        assert rule in c.system_prompt


def test_scene_questions_count_as_camera_questions():
    from voice_assistant.grounding import is_visual_question
    for q in ["describe the scene for me", "What's in the scene?", "tell me what is around",
              "describe my surroundings", "what is in this room"]:
        assert is_visual_question(q), q
    assert not is_visual_question("What is the capital of France?")
