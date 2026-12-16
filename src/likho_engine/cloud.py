"""A speech engine that sends each stretch of speech to OpenAI's speech-to-text API.

It has the same face as Engine (detect, plan, fit_hotwords, decode), so the rest of the service
does not know the difference. Silence is found and the recording is cut into short chunks here,
on this machine; only the chunks with speech are sent, one by one, and each answer becomes one
line with that chunk's start and end. The audio of a call therefore leaves this machine: use it
only when the company has agreed, and choose it on purpose (it is a model in the registry, never
a default that is picked by itself).
"""

import io
import json
import logging
import time
import unicodedata
import urllib.error
import urllib.request
import uuid
import wave
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np

from likho_engine.audio import duration_seconds
from likho_engine.chunking import plan_chunks
from likho_engine.cleanup import echoes_hotwords
from likho_engine.config import SAMPLE_RATE, EngineSettings
from likho_engine.engine import ChunkPlan, Detection, Line, StopRequested

log = logging.getLogger(__name__)

# The models this engine can name, as "openai/<name>" in the registry.
CLOUD_MODELS = ("gpt-4o-transcribe", "gpt-4o-mini-transcribe")
MAX_HOTWORDS = 40  # the prompt is short; a long one only invites echoes
# The Hinglish layer is built from Devanagari. On Urdu-sounding speech the model sometimes answers in Arabic script;
# a chunk like that is asked for again with this hint in front of the vocabulary prompt.
DEVANAGARI_HINT = "यह हिंदी फ़ोन कॉल है। कृपया देवनागरी लिपि में लिखें। "

Post = Callable[[str, bytes, dict[str, str]], dict[str, Any]]
Convert = Callable[[str], str]

CONVERT_MODEL = "gpt-4o-mini"
ROMANIZE_PROMPT = (
    "Write the text in Hinglish: Roman (Latin) letters only, the way people type Hindi/Urdu in a chat, for example "
    "'aap kaise hain, dawai li kya'. Keep every word and the same order; do not translate, correct, shorten or add "
    "anything. Answer with the rewritten text only."
)
CONVERT_PROMPT = (
    "Rewrite the text in Devanagari script. Only the script changes: keep every word as it is, the same Hindi/Urdu "
    "words and the same order. Do not translate, correct, shorten or add anything. English words may be written in "
    "Devanagari as people say them. Answer with the rewritten text only."
)


def has_non_roman_letters(text: str) -> bool:
    """Any letter outside the Latin alphabet (Urdu, Devanagari, ...): not Hinglish yet."""
    return any(c.isalpha() and "LATIN" not in unicodedata.name(c, "") for c in text)


def has_arabic_letters(text: str) -> bool:
    """Any Arabic-script (Urdu) letter, even one word in a Devanagari line: the Hinglish rules do not read it."""
    return any("\u0600" <= c <= "\u06ff" or "\u0750" <= c <= "\u077f" for c in text if c.isalpha())


def mostly_arabic_script(text: str) -> bool:
    """More than a third of the letters are Arabic-script (Urdu): the Devanagari layer needs another try."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    arabic = sum(1 for c in letters if "\u0600" <= c <= "\u06ff" or "\u0750" <= c <= "\u077f")
    return arabic / len(letters) > 0.34


def wav_bytes(samples: np.ndarray) -> bytes:
    """16 kHz mono float samples as a WAV file."""
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(SAMPLE_RATE)
        out.writeframes(pcm)
    return buffer.getvalue()


def _multipart(fields: dict[str, str], audio: bytes) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
        for name, value in fields.items()
    ]
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="chunk.wav"\r\n'
        "Content-Type: audio/wav\r\n\r\n".encode()
        + audio
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


class CloudEngine:
    device = "cloud"
    compute_type = "cloud"

    def __init__(
        self,
        settings: EngineSettings,
        *,
        model: str,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 120.0,
        post: Post | None = None,
        convert: Convert | None = None,
        romanize: Convert | None = None,
    ) -> None:
        self.settings = settings
        self.model = model
        self._api_key = api_key
        self._url = base_url.rstrip("/") + "/audio/transcriptions"
        self._timeout = timeout
        self._post = post or self._http_post
        self._chat_url = base_url.rstrip("/") + "/chat/completions"
        self._convert = convert or self._http_convert
        self._romanizer = romanize or self._http_romanize
        self._chunks_seen = 0  # speech chunks of the call being decoded
        self._urdu_chunks = 0  # ... of which the model wrote in Urdu script

    # --- what transcribe() asks of an engine -------------------------------------------------------

    def detect(self, audio: np.ndarray) -> Detection:
        """The language is not guessed here (that would cost a call): Hindi, the language of these calls.

        The decode policy of the workspace (likho-language) still decides what the line is decoded as. After the
        call is decoded, refine_detection() replaces this with the real mix.
        """
        return Detection("hi", 1.0, (("hi", 1.0),))

    def refine_detection(self, first: Detection) -> Detection:
        """The language mix of the call just decoded: the share of its speech chunks that the model wrote in
        Urdu script (Urdu-sounding speech) against Devanagari (Hindi). Calls here mix the two; this lets the
        screen show both with their share instead of a fixed Hindi 1.00."""
        total = self._chunks_seen
        if total == 0:
            return first
        urdu = self._urdu_chunks / total
        ranked = sorted((("hi", 1.0 - urdu), ("ur", urdu)), key=lambda c: -c[1])
        shown = tuple((code, round(p, 3)) for code, p in ranked if p > 0)
        return Detection(shown[0][0], shown[0][1], shown)

    def plan(self, audio: np.ndarray) -> ChunkPlan:
        chunks = plan_chunks(
            audio,
            self.settings.chunk_seconds,
            self.settings.speech_threshold,
            self.settings.skip_silence_seconds,
            min_speech_seconds=self.settings.min_speech_seconds,
        )
        return ChunkPlan(tuple(chunks), duration_seconds(audio))

    def fit_hotwords(self, terms: Sequence[str], max_tokens: int = 0) -> str | None:
        words = [t.strip() for t in terms if t.strip()][:MAX_HOTWORDS]
        return ", ".join(words) if words else None

    def decode(
        self,
        audio: np.ndarray,
        plan: ChunkPlan,
        language: str,
        hotwords: str | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> Iterator[Line]:
        self._chunks_seen = self._urdu_chunks = 0
        for chunk in plan.chunks:
            if should_stop is not None and should_stop():
                raise StopRequested
            samples = audio[int(chunk.start * SAMPLE_RATE) : int(chunk.end * SAMPLE_RATE)]
            if len(samples) == 0:
                continue
            fields = {"model": self.model, "language": language, "response_format": "json"}
            if hotwords:
                fields["prompt"] = hotwords
            audio_file = wav_bytes(samples)
            text = str(self._post(self._url, audio_file, fields).get("text") or "").strip()
            self._chunks_seen += 1
            if mostly_arabic_script(text):
                self._urdu_chunks += 1
            if has_arabic_letters(text):
                retry = {**fields, "prompt": DEVANAGARI_HINT + (hotwords or "")}
                again = str(self._post(self._url, audio_file, retry).get("text") or "").strip()
                if again and not has_arabic_letters(again):
                    text = again
                else:
                    # Still Urdu script: only the script is changed, by a small text model (no audio goes again).
                    try:
                        converted = self._convert(text).strip()
                    except Exception:
                        log.exception("[%.1fs -> %.1fs] could not be rewritten in Devanagari", chunk.start, chunk.end)
                        converted = ""
                    if converted and not has_arabic_letters(converted):
                        text = converted
                    else:
                        log.warning("[%.1fs -> %.1fs] stays in Arabic script", chunk.start, chunk.end)
            if not text:
                continue
            if echoes_hotwords(text, hotwords, chunk.end - chunk.start):
                log.info("[%.1fs -> %.1fs] left out as the prompt repeated: %s", chunk.start, chunk.end, text)
                continue
            yield Line(float(chunk.start), float(chunk.end), text)

    def romanize(self, text: str) -> str:
        """The text in Hinglish (Roman letters), for a line whose Hinglish layer still has other letters."""
        return self._romanizer(text)

    def _http_convert(self, text: str) -> str:
        return self._chat(CONVERT_PROMPT, text)

    def _http_romanize(self, text: str) -> str:
        return self._chat(ROMANIZE_PROMPT, text)

    def _chat(self, instruction: str, text: str) -> str:
        body = json.dumps(
            {
                "model": CONVERT_MODEL,
                "temperature": 0,
                "messages": [{"role": "system", "content": instruction}, {"role": "user", "content": text}],
            }
        ).encode()
        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}
        request = urllib.request.Request(self._chat_url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(request, timeout=self._timeout) as response:
            reply = json.loads(response.read().decode("utf-8"))
        return str(reply["choices"][0]["message"]["content"] or "")

    # --- the API ---------------------------------------------------------------------------------

    def _http_post(self, url: str, audio: bytes, fields: dict[str, str]) -> dict[str, Any]:
        body, content_type = _multipart(fields, audio)
        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": content_type}
        for attempt in range(5):
            request = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=self._timeout) as response:
                    return dict(json.loads(response.read().decode("utf-8")))
            except urllib.error.HTTPError as error:
                detail = error.read().decode("utf-8", "replace")[:200]
                if error.code in (429, 500, 502, 503, 504) and attempt < 4:
                    time.sleep(2 * (attempt + 1))
                    continue
                raise RuntimeError(f"OpenAI speech-to-text answered {error.code}: {detail}") from error
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                if attempt < 4:
                    time.sleep(2 * (attempt + 1))
                    continue
                raise RuntimeError(f"OpenAI speech-to-text could not be reached: {error}") from error
        raise RuntimeError("OpenAI speech-to-text did not answer")
