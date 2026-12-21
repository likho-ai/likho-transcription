"""Model loading, language detection and decoding.

The engine writes what was said in the script the model decodes in (Devanagari for Hindi).
It knows nothing about Hinglish: turning that text into Roman letters is the caller's job
(see transcript.py), so the same engine serves the command line and the service.
"""

import logging
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import ctranslate2
import numpy as np
from faster_whisper import BatchedInferencePipeline, WhisperModel
from faster_whisper.tokenizer import Tokenizer

from likho_engine.audio import duration_seconds
from likho_engine.chunking import Chunk, halve, loudness, plan_chunks
from likho_engine.cleanup import echoes_hotwords, is_invented, is_stock_line
from likho_engine.config import LANGUAGE_CANDIDATES, SAMPLE_RATE, EngineSettings

log = logging.getLogger(__name__)

# Whisper detects the language from the first 30 s of audio.
DETECTION_SECONDS = 30
# CTranslate2 stops generating after 224 tokens (half the decoder's 448 positions, like
# OpenAI's sample_len) whatever max_length or max_new_tokens say. That is about 13 s of
# fast Hindi in Devanagari, and the audio after the cut-off is silently dropped.
MAX_OUTPUT_TOKENS = 224
# Hotwords share the decoder's 448 positions with the text. faster-whisper cuts a longer prompt at
# 223 tokens, mid-word and silently. The text gets 448 minus the prompt (hotwords plus about 6 control
# tokens) but never more than MAX_OUTPUT_TOKENS, so up to 218 hotword tokens cost the text nothing;
# 210 keeps a margin. Devanagari costs 6 to 20 tokens a name, so this holds about eighteen names.
HOTWORD_TOKENS = 210
# A chunk shorter than this that still overflows the decoder is a repetition loop, not speech.
MIN_SPLIT_SECONDS = 2.0
# Whisper sometimes ends a chunk after its first words ("sukoon sukoon") and never writes the rest
# ("hello? hello? hello?" for six more seconds). Speech is 2 to 3 words a second, so a chunk this long
# that came back with fewer words than this a second is decoded again in two halves.
SPARSE_CHUNK_SECONDS = 6.0
MIN_WORDS_PER_SECOND = 0.5


class SpeechEngine(Protocol):
    """What transcribe() needs of an engine: the local Whisper Engine and the OpenAI CloudEngine both have it."""

    settings: EngineSettings
    compute_type: str

    def detect(self, audio: np.ndarray) -> "Detection": ...

    def plan(self, audio: np.ndarray) -> "ChunkPlan": ...

    def fit_hotwords(self, terms: Sequence[str], max_tokens: int = ...) -> str | None: ...

    def decode(
        self,
        audio: np.ndarray,
        plan: "ChunkPlan",
        language: str,
        hotwords: str | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> Iterator["Line"]: ...


class StopRequested(Exception):  # noqa: N818 - a signal, not an error
    """Raised inside decode() when the caller asked to stop (a cancelled job)."""


@dataclass(frozen=True)
class Detection:
    """What the model thinks is spoken at the start of the recording."""

    language: str
    probability: float
    # The best guesses, most likely first: (("hi", 0.91), ("ur", 0.07), ...). Includes `language`.
    candidates: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True)
class Line:
    """One decoded stretch of speech, as the model wrote it."""

    start: float
    end: float
    text: str


@dataclass(frozen=True)
class ChunkPlan:
    chunks: tuple[Chunk, ...]
    audio_seconds: float

    @property
    def speech_seconds(self) -> float:
        return sum(chunk.seconds for chunk in self.chunks)

    @property
    def silence_skipped_seconds(self) -> float:
        return max(0.0, self.audio_seconds - self.speech_seconds)


class SpeechModel(Protocol):
    """The part of faster_whisper.WhisperModel this module uses (lets tests pass a fake)."""

    def transcribe(self, audio: Any, **kwargs: Any) -> tuple[Any, Any]: ...


class SpeechPipeline(Protocol):
    """The part of faster_whisper.BatchedInferencePipeline this module uses."""

    def transcribe(self, audio: Any, **kwargs: Any) -> tuple[Any, Any]: ...


def resolve_device(device: str, compute_type: str) -> tuple[str, str]:
    """Turn "auto" choices into concrete values.

    float16 is only supported on GPU; int8 is the fastest option on CPU.
    """
    if device == "auto":
        device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    if compute_type == "auto":
        compute_type = "float16" if device == "cuda" else "int8"
    return device, compute_type


def load_model(settings: EngineSettings) -> tuple[WhisperModel, str, str]:
    """Load the Whisper model described by settings; returns (model, device, compute_type)."""
    device, compute_type = resolve_device(settings.device, settings.compute_type)
    log.info("Loading '%s' on %s (%s)...", settings.model_size, device, compute_type)
    started = time.perf_counter()
    model = WhisperModel(
        settings.model_size,
        device=device,
        compute_type=compute_type,
        cpu_threads=settings.cpu_threads,
    )
    log.info("Model loaded in %.1fs", time.perf_counter() - started)
    return model, device, compute_type


def token_budget(model: Any, hotwords: str | None) -> int | None:
    """How many text tokens the decoder may emit per chunk; None for a stand-in model without a tokenizer.

    The decoder's 448 positions are shared with the prompt (hotwords and control tokens),
    and generation stops at MAX_OUTPUT_TOKENS anyway. Whisper normally stops by itself
    with an end token, so a chunk that fills the whole budget was cut off, and the audio
    after the cut was never written down.
    """
    hf_tokenizer = getattr(model, "hf_tokenizer", None)
    if hf_tokenizer is None:
        return None
    tokenizer = Tokenizer(hf_tokenizer, True, task="transcribe", language="hi")
    prompt = model.get_prompt(tokenizer, [], without_timestamps=True, hotwords=hotwords)
    return min(MAX_OUTPUT_TOKENS, int(model.max_length) - len(prompt))


class Engine:
    """Loads a Whisper model once and decodes recordings with it.

        engine = Engine(EngineSettings())
        audio = load_audio(Path("call.wav"))
        detection = engine.detect(audio)
        plan = engine.plan(audio)
        for line in engine.decode(audio, plan, language="hi"):
            ...

    A model and pipeline can be injected (tests do this to avoid loading 1.6 GB of weights).
    """

    def __init__(
        self,
        settings: EngineSettings,
        *,
        model: SpeechModel | None = None,
        pipeline: SpeechPipeline | None = None,
    ) -> None:
        self.settings = settings
        if model is None:
            model, self.device, self.compute_type = load_model(settings)
        else:
            self.device, self.compute_type = resolve_device(settings.device, settings.compute_type)
        self.model = model
        # The batched pipeline decodes each chunk on its own; chunking.py chooses the chunks.
        self.pipeline = pipeline if pipeline is not None else BatchedInferencePipeline(model=model)
        self._budgets: dict[str | None, int | None] = {}

    def detect(self, audio: np.ndarray) -> Detection:
        """The model's language guess for the start of the audio, with the runners-up.

        Nothing is decoded: transcribe() only runs the encoder until segments are read.
        """
        head = audio[: DETECTION_SECONDS * SAMPLE_RATE]
        _, info = self.model.transcribe(head, language=None)
        ranked = getattr(info, "all_language_probs", None) or [(info.language, info.language_probability)]
        candidates = tuple((str(code), float(prob)) for code, prob in ranked[:LANGUAGE_CANDIDATES])
        return Detection(str(info.language), float(info.language_probability), candidates)

    def plan(self, audio: np.ndarray) -> ChunkPlan:
        """Decide which stretches of the recording are decoded, and where they are cut."""
        chunks = plan_chunks(
            audio,
            self.settings.chunk_seconds,
            self.settings.speech_threshold,
            self.settings.skip_silence_seconds,
            min_speech_seconds=self.settings.min_speech_seconds,
        )
        return ChunkPlan(tuple(chunks), duration_seconds(audio))

    def decode(
        self,
        audio: np.ndarray,
        plan: ChunkPlan,
        language: str,
        hotwords: str | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> Iterator[Line]:
        """The lines of the recording, in order, as they are decoded.

        should_stop is asked before each line is handed over; when it answers True the
        generator raises StopRequested.
        """
        loud = loudness(audio)
        for raw in self._decode(audio, loud, list(plan.chunks), language, hotwords):
            if should_stop is not None and should_stop():
                raise StopRequested
            for kept in self._kept(audio, loud, raw, language, hotwords):
                yield Line(float(kept.start), float(kept.end), kept.text.strip())

    def _kept(
        self, audio: np.ndarray, loud: np.ndarray, raw: Any, language: str, hotwords: str | None, again: bool = True
    ) -> Iterator[Any]:
        """The segments to keep for one decoded chunk: itself, or what a second try heard there.

        A chunk that came back as the hotword prompt repeated is speech the prompt talked over: on
        weak audio the model writes the glossary's names instead of the words (measured: 40% of
        the speech of a batch of calls). It is decoded once more without the prompt. A chunk that
        came back as a video outro is decoded once more in two halves. What the second try writes
        is checked the same way, against the same names, and is left out if it fails again.
        """
        text = raw.text.strip()
        if not text:
            return
        seconds = raw.end - raw.start
        echo = echoes_hotwords(text, hotwords, seconds)
        invented = is_invented(text, getattr(raw, "no_speech_prob", 0.0), getattr(raw, "avg_logprob", 0.0))
        if not echo and not invented:
            yield raw
            return
        chunk = Chunk(float(raw.start), float(raw.end))
        retry: list[Chunk] = []
        if again and echo:
            log.info("[%.1fs -> %.1fs] the hotword prompt repeated; decoding it without the prompt", raw.start, raw.end)
            retry = [chunk]
        elif again and is_stock_line(text) and seconds >= SPARSE_CHUNK_SECONDS:
            log.info("[%.1fs -> %.1fs] a video outro over a long chunk; decoding it in two parts", raw.start, raw.end)
            retry = halve(chunk, loud)
        if retry:
            for second in self._decode(audio, loud, retry, language, None, split_sparse=False):
                yield from self._kept(audio, loud, second, language, hotwords, again=False)
            return
        reason = "the hotword prompt repeated" if echo else "invented"
        log.info("[%.1fs -> %.1fs] left out as %s: %s", raw.start, raw.end, reason, text)

    def _decode(
        self,
        audio: np.ndarray,
        loud: np.ndarray,
        chunks: list[Chunk],
        language: str,
        hotwords: str | None,
        split_sparse: bool = True,
    ) -> Iterator[Any]:
        """Raw faster-whisper segments for the chunks, in order.

        A chunk that fills the whole token budget was cut off by the decoder, so it is
        decoded again as two halves (and those again, if needed) until every word is in.
        A chunk with far too few words is decoded again as two halves once (split_sparse),
        not again and again: near-silent halves make Whisper invent text.
        """
        if not chunks:
            return
        raw_segments, _ = self.pipeline.transcribe(
            audio,
            language=language,
            beam_size=self.settings.beam_size,
            batch_size=self.settings.batch_size,
            hotwords=hotwords,
            clip_timestamps=[{"start": chunk.start, "end": chunk.end} for chunk in chunks],
        )
        for raw in raw_segments:
            if self.ran_out_of_tokens(raw, hotwords) and raw.end - raw.start >= MIN_SPLIT_SECONDS:
                log.warning(
                    "[%.1fs -> %.1fs] filled the decoder's token budget; decoding it in two parts", raw.start, raw.end
                )
                yield from self._decode(
                    audio, loud, halve(Chunk(raw.start, raw.end), loud), language, hotwords, split_sparse
                )
            elif split_sparse and self.stopped_early(raw) and not self._dropped(raw, hotwords):
                # A prompt echo or an invented line is left as it is so decode() drops it: halved,
                # each half is too short to be recognised as an echo and the echo would stay.
                log.warning(
                    "[%.1fs -> %.1fs] only %d words for the whole chunk; decoding it in two parts",
                    raw.start,
                    raw.end,
                    len(raw.text.split()),
                )
                yield from self._decode(
                    audio, loud, halve(Chunk(raw.start, raw.end), loud), language, hotwords, split_sparse=False
                )
            else:
                yield raw

    def fit_hotwords(self, terms: Sequence[str], max_tokens: int = HOTWORD_TOKENS) -> str | None:
        """The glossary names as one hotword prompt, keeping whole names, in order, while they fit.

        The names left out are logged: past the limit faster-whisper would cut the prompt
        mid-name, without a word, and leave less room for the text.
        """
        terms = [term for term in terms if term.strip()]
        hf_tokenizer = getattr(self.model, "hf_tokenizer", None)
        if not terms or hf_tokenizer is None:
            return ", ".join(terms) or None
        kept: list[str] = []
        for term in terms:
            prompt = " " + ", ".join([*kept, term])
            if len(hf_tokenizer.encode(prompt, add_special_tokens=False).ids) > max_tokens:
                break
            kept.append(term)
        if len(kept) < len(terms):
            log.warning(
                "%d of %d glossary names fit the %d-token hotword prompt; left out: %s",
                len(kept),
                len(terms),
                max_tokens,
                ", ".join(terms[len(kept) :]),
            )
        return ", ".join(kept) or None

    def budget(self, hotwords: str | None) -> int | None:
        """The token budget for one chunk with these hotwords (cached per hotword string)."""
        if hotwords not in self._budgets:
            self._budgets[hotwords] = token_budget(self.model, hotwords)
        return self._budgets[hotwords]

    @staticmethod
    def _dropped(raw: Any, hotwords: str | None) -> bool:
        """True for a segment decode() leaves out: invented, or the hotword prompt repeated back."""
        text = raw.text.strip()
        return is_invented(
            text, getattr(raw, "no_speech_prob", 0.0), getattr(raw, "avg_logprob", 0.0)
        ) or echoes_hotwords(text, hotwords, raw.end - raw.start)

    @staticmethod
    def stopped_early(raw: Any) -> bool:
        """True when a long chunk came back with far too few words for its length: Whisper stopped before its end.

        An empty chunk is Whisper hearing no speech (noise, hold music), not stopping early.
        """
        seconds = raw.end - raw.start
        words = len(raw.text.split())
        return seconds >= SPARSE_CHUNK_SECONDS and 0 < words < MIN_WORDS_PER_SECOND * seconds

    def ran_out_of_tokens(self, raw: Any, hotwords: str | None = None) -> bool:
        """True when a chunk's text stopped at the token limit (measured: 224 tokens, 223 with a shorter max_length)."""
        budget = self.budget(hotwords)
        return budget is not None and len(raw.tokens) >= budget - 1
