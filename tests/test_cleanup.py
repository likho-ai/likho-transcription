"""Tests for transcript cleanup."""

import pytest

from likho_engine.cleanup import collapse_repeats, echoes_hotwords, is_invented


@pytest.mark.parametrize(
    "text",
    [
        "सब्सक्राइब कर दो",
        "चैनल को सबस्क्राइब करें",
        "Thanks for watching!",
        "thank you for watching",
        "देखने के लिए धन्यवाद",
        "लाइक और शेयर करें",
    ],
)
def test_video_outros_are_invented(text: str) -> None:
    assert is_invented(text)


@pytest.mark.parametrize(
    "text",
    [
        "धन्यवाद",
        "ठीक है जी आपका ऑर्डर कल तक पहुँच जाएगा",
        "आपने जो प्लान लिया था उसका subscription renew करना है क्या आप बताइए अभी कितने दिन की दवाई बची है",
    ],
)
def test_real_call_lines_are_kept(text: str) -> None:
    assert not is_invented(text)


def test_a_line_the_model_rates_as_silence_is_invented() -> None:
    assert is_invented("हाँ", no_speech_prob=0.8, avg_logprob=-1.4)
    assert not is_invented("हाँ", no_speech_prob=0.8, avg_logprob=-0.3), "confident text is kept"
    assert not is_invented("हाँ", no_speech_prob=0.3, avg_logprob=-1.4), "probably speech is kept"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # a looping phrase is cut to one occurrence
        (
            "hello, theek hai ji, theek hai ji, theek hai ji, theek hai ji, to",
            "hello, theek hai ji, to",
        ),
        # a phrase said twice is natural speech and stays
        ("theek hai theek hai bhai", "theek hai theek hai bhai"),
        # single words: three in a row stay, more are cut to two
        ("ji ji ji", "ji ji ji"),
        ("ji ji ji ji ji ji ji", "ji ji"),
        # nothing to do
        ("aap kaise hain", "aap kaise hain"),
        # Devanagari, with the danda counted as punctuation
        ("ठीक है। ठीक है। ठीक है। ठीक है। अच्छा", "ठीक है। अच्छा"),
        ("जी जी जी जी जी", "जी जी"),
        ("", ""),
    ],
)
def test_collapse_repeats(text: str, expected: str) -> None:
    assert collapse_repeats(text) == expected


HOTWORDS = "हल्दी प्लस, ओटीपी, पिनकोड, लैंडमार्क"


def test_a_long_stretch_of_glossary_words_alone_is_the_prompt_repeated() -> None:
    assert echoes_hotwords("प्लस प्लस", HOTWORDS, 8.5)
    assert echoes_hotwords("पिनकोड, लैंडमार्क, लैंडमार्क, पिनकोड", HOTWORDS, 6.0)


def test_a_short_answer_or_a_sentence_with_other_words_is_kept() -> None:
    assert not echoes_hotwords("ओटीपी", HOTWORDS, 3.0), "a short answer"
    assert not echoes_hotwords("पिनकोड बताइए", HOTWORDS, 8.0), "other words are speech"
    assert not echoes_hotwords("प्लस प्लस", None, 8.0), "no hotwords, nothing to echo"


def test_one_name_alone_in_a_long_chunk_is_a_real_answer() -> None:
    assert not echoes_hotwords("ओटीपी", HOTWORDS, 7.0)
    assert not echoes_hotwords("हल्दी प्लस", HOTWORDS, 7.0), "a two-word name said once"
    assert echoes_hotwords("हल्दी प्लस हल्दी प्लस", HOTWORDS, 7.0), "the same name over and over"
    assert echoes_hotwords("ओटीपी पिनकोड", HOTWORDS, 7.0), "a list of names"
