"""0.3.3: shorter prompts, a fixed 2048-token context window, and Ollama's prompt timings in the logs."""
from pathlib import Path

from voice_assistant.config import LlmConfig, load_config
from voice_assistant.grounding import GroundingCheck
from voice_assistant.llm import Done, OllamaChat, done_from, estimate_tokens
from voice_assistant.watch import commentary_llm_config

ROOT = Path(__file__).resolve().parents[1]


def chat(cfg: LlmConfig) -> OllamaChat:
    c = OllamaChat.__new__(OllamaChat)          # no Ollama client needed for prompt building
    c.cfg, c.history = cfg, []
    return c


def test_every_request_uses_the_same_context_window():
    cfg = load_config(ROOT / "config.yaml")
    assert cfg.llm.num_ctx == 2048
    # A different num_ctx between the question model and the comment model would make Ollama reload.
    assert chat(cfg.llm).options()["num_ctx"] == chat(commentary_llm_config(cfg)).options()["num_ctx"] == 2048


def test_warm_up_loads_the_model_with_the_same_context_window():
    calls = {}

    class Client:
        def generate(self, **kw):
            calls.update(kw)

    c = chat(LlmConfig(num_ctx=2048))
    c.client = Client()
    c.warm_up()
    assert calls["options"] == {"num_ctx": 2048}


def test_history_is_trimmed_to_fit_and_the_system_prompt_is_kept():
    c = chat(LlmConfig(num_ctx=512, num_predict=120, max_history_turns=10, system_prompt="SYSTEM RULES"))
    for i in range(10):
        c.remember(f"question {i} " + "x" * 200, f"answer {i} " + "y" * 200)
    msgs = c._messages("latest question", context="CAMERA RULES")
    assert msgs[0]["content"] == "SYSTEM RULES"
    assert msgs[-1]["content"] == "CAMERA RULES\n\nQuestion: latest question"
    assert sum(estimate_tokens(m["content"]) for m in msgs) <= c.prompt_budget()
    kept = [m["content"] for m in msgs[1:-1]]
    assert kept and kept[-1].startswith("answer 9")       # the newest history is what stays


def test_short_history_is_not_trimmed():
    c = chat(LlmConfig(num_ctx=2048, max_history_turns=3))
    for i in range(5):
        c.remember(f"q{i}", f"a{i}")
    msgs = c._messages("now")
    assert [m["content"] for m in msgs[1:-1]] == ["q2", "a2", "q3", "a3", "q4", "a4"]


def test_prompts_are_short():
    cfg = load_config(ROOT / "config.yaml")
    assert estimate_tokens(cfg.llm.system_prompt) < 40
    assert estimate_tokens(commentary_llm_config(cfg).system_prompt) < 80


def test_ollama_prompt_timings_are_read_from_the_final_chunk():
    d = done_from({"done": True, "eval_count": 12, "eval_duration": 1_500_000_000, "prompt_eval_count": 90,
                   "prompt_eval_duration": 2_000_000_000, "load_duration": 50_000_000})
    assert (d.eval_count, d.prompt_eval_count) == (12, 90)
    assert (d.eval_duration_s, d.prompt_eval_duration_s, d.load_duration_s) == (1.5, 2.0, 0.05)
    assert Done().prompt_eval_count is None


def test_check_reads_digit_counts_and_another_with_nothing_in_view():
    gone = GroundingCheck(counts={}, also_allowed={"person"})
    assert gone.problems("There is 1 person now.")                    # digits, not only words
    assert gone.problems("Another person has appeared.")              # nobody is in view
    assert not gone.problems("1 person no longer in view.")          # how many left, not how many now
    two = GroundingCheck(counts={"cup": 2})
    assert not two.problems("Another cup appeared; there are 2 cups now.")
    assert two.problems("There are 3 cups.")


def test_prompt_start_is_unchanged_when_the_scene_changes():
    """System prompt + history are the same for two views: Ollama can reuse them from its cache."""
    c = chat(LlmConfig(num_ctx=2048))
    c.remember("What do you see?", "One cup.")
    a = c._messages("And now?", context="The camera currently sees: 1 cup (left).")
    b = c._messages("And now?", context="The camera currently sees: 2 cups (left).")
    assert a[:-1] == b[:-1] and a[-1] != b[-1]


def test_comment_prompt_has_no_example_to_copy():
    cfg = load_config(ROOT / "config.yaml")
    prompt = commentary_llm_config(cfg).system_prompt
    assert "Example" not in prompt and "(2 now)" not in prompt


def test_check_ties_a_bare_count_to_the_one_object_named():
    assert GroundingCheck(counts={"cup": 1, "person": 1}).problems("1 more cup appeared; there are two now.")
    assert not GroundingCheck(counts={"cup": 2}).problems("Another cup appeared; there are two now.")
    # Two objects named: "two now" is ambiguous, so it is not judged.
    assert not GroundingCheck(counts={"cell phone": 1, "laptop": 1}).problems(
        "A cell phone and a laptop appeared; there are two now.")
    # "no longer" several words after the object still means it left.
    assert not GroundingCheck(counts={"laptop": 1}, also_allowed={"cup", "cell phone"}).problems(
        "1 cell phone and 2 cups are no longer visible.")
