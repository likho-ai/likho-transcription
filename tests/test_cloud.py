"""The OpenAI speech engine and its place in the registry, with no network."""

import io
import wave
from typing import Any

import numpy as np
import pytest

from likho_engine.chunking import Chunk
from likho_engine.cloud import (
    CLOUD_MODELS,
    DEVANAGARI_HINT,
    CloudEngine,
    has_arabic_letters,
    has_non_roman_letters,
    mostly_arabic_script,
    wav_bytes,
)
from likho_engine.config import SAMPLE_RATE, EngineSettings
from likho_engine.engine import ChunkPlan, StopRequested
from likho_engine.transcript import _roman_only
from likho_transcription.errors import JobError
from likho_transcription.runner import EngineProvider
from likho_transcription.settings import Settings


class FakeApi:
    def __init__(self, answers: list[str]) -> None:
        self.answers = answers
        self.calls: list[tuple[int, dict[str, str]]] = []

    def __call__(self, url: str, audio: bytes, fields: dict[str, str]) -> dict[str, Any]:
        self.calls.append((len(audio), fields))
        return {"text": self.answers.pop(0)}


def _engine(api: FakeApi) -> CloudEngine:
    return CloudEngine(EngineSettings(), model="gpt-4o-transcribe", api_key="k", post=api)


def _plan(*spans: tuple[float, float]) -> ChunkPlan:
    return ChunkPlan(tuple(Chunk(a, b) for a, b in spans), spans[-1][1])


def test_wav_bytes_is_a_16k_mono_wav() -> None:
    data = wav_bytes(np.zeros(SAMPLE_RATE, dtype=np.float32))
    with wave.open(io.BytesIO(data)) as w:
        assert (w.getnchannels(), w.getframerate(), w.getnframes()) == (1, SAMPLE_RATE, SAMPLE_RATE)


def test_each_chunk_becomes_one_line_with_its_times_language_and_prompt() -> None:
    api = FakeApi(["नमस्ते जी", "हाँ बोलिए"])
    audio = np.zeros(SAMPLE_RATE * 10, dtype=np.float32)
    lines = list(_engine(api).decode(audio, _plan((0.0, 4.0), (5.0, 9.0)), "hi", "हकीम सुलेमान, यूनानी"))
    assert [(x.start, x.end, x.text) for x in lines] == [(0.0, 4.0, "नमस्ते जी"), (5.0, 9.0, "हाँ बोलिए")]
    fields = api.calls[0][1]
    assert fields["model"] == "gpt-4o-transcribe" and fields["language"] == "hi"
    assert fields["prompt"] == "हकीम सुलेमान, यूनानी"


def test_an_empty_answer_and_an_echoed_prompt_are_left_out() -> None:
    api = FakeApi(["", "हकीम सुलेमान, यूनानी", "ठीक है"])
    audio = np.zeros(SAMPLE_RATE * 20, dtype=np.float32)
    plan = _plan((0.0, 3.0), (3.0, 10.0), (10.0, 13.0))  # the echo guard looks at stretches over five seconds
    lines = list(_engine(api).decode(audio, plan, "hi", "हकीम सुलेमान, यूनानी"))
    assert [x.text for x in lines] == ["ठीक है"]


def test_a_stop_is_honoured_before_the_next_chunk_is_sent() -> None:
    api = FakeApi(["एक", "दो"])
    audio = np.zeros(SAMPLE_RATE * 10, dtype=np.float32)
    with pytest.raises(StopRequested):
        list(_engine(api).decode(audio, _plan((0.0, 3.0), (3.0, 6.0)), "hi", None, should_stop=lambda: True))
    assert api.calls == []


def test_the_prompt_is_the_first_forty_terms() -> None:
    engine = _engine(FakeApi([]))
    assert engine.fit_hotwords([f"t{i}" for i in range(100)]) == ", ".join(f"t{i}" for i in range(40))
    assert engine.fit_hotwords([]) is None


def test_a_chunk_answered_in_urdu_script_is_asked_for_again_with_the_devanagari_hint() -> None:
    api = FakeApi(["جی ہیلو حکیم سلیمان کا ان کے ساتھ بات", "जी हैलो हकीम सुलेमान का उनके साथ बात"])
    audio = np.zeros(SAMPLE_RATE * 6, dtype=np.float32)
    lines = list(_engine(api).decode(audio, _plan((0.0, 4.0)), "hi", "हकीम"))
    assert [x.text for x in lines] == ["जी हैलो हकीम सुलेमान का उनके साथ बात"]
    assert api.calls[1][1]["prompt"] == DEVANAGARI_HINT + "हकीम"
    assert not mostly_arabic_script(lines[0].text)


def test_a_chunk_still_in_urdu_script_is_rewritten_in_devanagari_by_a_text_model() -> None:
    urdu = "جی ہیلو حکیم سلیمان"
    api = FakeApi([urdu, urdu])
    asked: list[str] = []

    def convert(text: str) -> str:
        asked.append(text)
        return "जी हैलो हकीम सुलेमान"

    engine = CloudEngine(EngineSettings(), model="gpt-4o-mini-transcribe", api_key="k", post=api, convert=convert)
    lines = list(engine.decode(np.zeros(SAMPLE_RATE * 6, dtype=np.float32), _plan((0.0, 4.0)), "hi", None))
    assert [x.text for x in lines] == ["जी हैलो हकीम सुलेमान"] and asked == [urdu]


def test_a_failed_rewrite_keeps_the_line_and_does_not_stop_the_call() -> None:
    api = FakeApi(["جی ہیلو", "جی ہیلو"])

    def convert(text: str) -> str:
        raise RuntimeError("down")

    engine = CloudEngine(EngineSettings(), model="gpt-4o-mini-transcribe", api_key="k", post=api, convert=convert)
    lines = list(engine.decode(np.zeros(SAMPLE_RATE * 6, dtype=np.float32), _plan((0.0, 4.0)), "hi", None))
    assert [x.text for x in lines] == ["جی ہیلو"]


def test_devanagari_and_english_are_not_arabic_script() -> None:
    assert not mostly_arabic_script("जी हाँ sir ठीक है")
    assert not mostly_arabic_script("")
    assert mostly_arabic_script("جی ہاں ٹھیک ہے")


class TestRegistry:
    def test_without_a_key_the_openai_models_are_not_offered_and_cannot_load(self) -> None:
        provider = EngineProvider(Settings())
        assert not any(i.startswith("openai/") for i in provider.registry_ids())
        assert not provider.can_load("openai/gpt-4o-transcribe")

    def test_with_a_key_they_are_offered_and_load(self) -> None:
        provider = EngineProvider(Settings(openai_api_key="k"))
        assert [f"openai/{m}" for m in CLOUD_MODELS] == [i for i in provider.registry_ids() if i.startswith("openai/")]
        assert provider.can_load("openai/gpt-4o-transcribe")
        assert not provider.can_load("openai/gpt-5-imaginary")

    async def test_asking_for_one_without_a_key_is_a_clear_error(self) -> None:
        with pytest.raises(JobError) as error:
            await EngineProvider(Settings()).get("openai/gpt-4o-transcribe")
        assert error.value.code == "model_unavailable" and "OPENAI_API_KEY" in str(error.value)

    async def test_it_returns_the_cloud_engine_under_its_registry_id(self) -> None:
        engine, registry_id = await EngineProvider(Settings(openai_api_key="k")).get("openai/gpt-4o-mini-transcribe")
        assert isinstance(engine, CloudEngine) and registry_id == "openai/gpt-4o-mini-transcribe"


def test_has_non_roman_letters() -> None:
    assert has_non_roman_letters("jaldi aao جی")
    assert has_non_roman_letters("जी")
    assert not has_non_roman_letters("ji haan, theek hai 12?")


def test_a_hinglish_line_with_other_letters_is_romanized_by_an_engine_that_can() -> None:
    engine = CloudEngine(
        EngineSettings(), model="gpt-4o-mini-transcribe", api_key="k", romanize=lambda t: "ji hello hakim"
    )
    assert _roman_only(engine, "جی ہیلو حکیم", "جی ہیلو حکیم") == "ji hello hakim"
    # a clean line is left alone, and a failed or still non-Roman answer keeps the line
    assert _roman_only(engine, "जी", "ji") == "ji"
    bad = CloudEngine(EngineSettings(), model="m", api_key="k", romanize=lambda t: "جی")
    assert _roman_only(bad, "جی", "جی") == "جی"
    assert _roman_only(object(), "जी", "जी") == "जी"  # type: ignore[arg-type]


def test_the_language_mix_is_the_share_of_chunks_written_in_urdu_script() -> None:
    urdu = "جی ہیلو حکیم"
    api = FakeApi(["जी हाँ", urdu, urdu, "ठीक है"])  # chunk 2 and 3 are retried: the second answers are Urdu too
    api.answers = ["जी हाँ", urdu, urdu, "ठीक है"]
    engine = CloudEngine(EngineSettings(), model="m", api_key="k", post=api, convert=lambda t: "जी हैलो हकीम")
    audio = np.zeros(SAMPLE_RATE * 20, dtype=np.float32)
    list(engine.decode(audio, _plan((0.0, 3.0), (3.0, 6.0), (6.0, 9.0)), "hi", None))
    mix = engine.refine_detection(engine.detect(audio))
    assert mix.candidates == (("hi", 0.667), ("ur", 0.333)) and mix.language == "hi"


def test_without_any_chunk_the_first_detection_stands() -> None:
    engine = _engine(FakeApi([]))
    first = engine.detect(np.zeros(10, dtype=np.float32))
    assert engine.refine_detection(first) == first


def test_one_urdu_word_in_a_devanagari_line_is_rewritten_too() -> None:
    mixed = "हाँ जी बिल्कुल आप बताइए دهان मैं सुन रहा हूँ"
    assert has_arabic_letters(mixed) and not mostly_arabic_script(mixed)
    api = FakeApi([mixed, mixed])
    engine = CloudEngine(
        EngineSettings(), model="m", api_key="k", post=api, convert=lambda t: "हाँ जी बिल्कुल आप बताइए दहान मैं सुन रहा हूँ"
    )
    lines = list(engine.decode(np.zeros(SAMPLE_RATE * 6, dtype=np.float32), _plan((0.0, 4.0)), "hi", None))
    assert [x.text for x in lines] == ["हाँ जी बिल्कुल आप बताइए दहान मैं सुन रहा हूँ"]
