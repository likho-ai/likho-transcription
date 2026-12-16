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

Post = Callable[[str, bytes, dict[str, str]], dict[str, Any]]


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
    ) -> None:
        self.settings = settings
        self.model = model
        self._api_key = api_key
        self._url = base_url.rstrip("/") + "/audio/transcriptions"
        self._timeout = timeout
        self._post = post or self._http_post

    # --- what transcribe() asks of an engine -------------------------------------------------------

    def detect(self, audio: np.ndarray) -> Detection:
        """The language is not guessed here (that would cost a call): Hindi, the language of these calls.

        The decode policy of the workspace (likho-language) still decides what the line is decoded as.
        """
        return Detection("hi", 1.0, (("hi", 1.0),))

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
        for chunk in plan.chunks:
            if should_stop is not None and should_stop():
                raise StopRequested
            samples = audio[int(chunk.start * SAMPLE_RATE) : int(chunk.end * SAMPLE_RATE)]
            if len(samples) == 0:
                continue
            fields = {"model": self.model, "language": language, "response_format": "json"}
            if hotwords:
                fields["prompt"] = hotwords
            text = str(self._post(self._url, wav_bytes(samples), fields).get("text") or "").strip()
            if not text:
                continue
            if echoes_hotwords(text, hotwords, chunk.end - chunk.start):
                log.info("[%.1fs -> %.1fs] left out as the prompt repeated: %s", chunk.start, chunk.end, text)
                continue
            yield Line(float(chunk.start), float(chunk.end), text)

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
