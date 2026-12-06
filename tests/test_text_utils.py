from voice_assistant.text_utils import SentenceSplitter, clean_for_speech, split_stream


def stream(text, size=3):
    return [text[i:i + size] for i in range(0, len(text), size)]


def test_splits_sentences_as_tokens_arrive():
    out = list(split_stream(stream("The sky is blue today. It may rain later! Do you need an umbrella?")))
    assert out == ["The sky is blue today.", "It may rain later!", "Do you need an umbrella?"]


def test_first_sentence_released_before_stream_ends():
    s = SentenceSplitter()
    released = []
    for tok in stream("Bristol is in the south west. It has two universities"):
        released += s.feed(tok)
    assert released == ["Bristol is in the south west."]
    assert s.flush() == ["It has two universities"]


def test_does_not_split_decimals_or_abbreviations():
    text = "Pi is roughly 3.14 and e.g. Dr. Smith agrees with that. Next one here."
    assert list(split_stream(stream(text))) == [
        "Pi is roughly 3.14 and e.g. Dr. Smith agrees with that.",
        "Next one here.",
    ]


def test_short_fragments_are_merged():
    assert list(split_stream(stream("Yes. That is correct, it works."))) == ["Yes. That is correct, it works."]


def test_markdown_is_removed_for_speech():
    assert clean_for_speech("**Bold** and `code` with a [link](http://x.y) 😀") == "Bold and code with a link"
    assert clean_for_speech("- first item\n- second item") == "first item second item"
