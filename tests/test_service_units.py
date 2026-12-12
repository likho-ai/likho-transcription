"""Parts of the service that need no database or event bus."""

import socket
from datetime import UTC, datetime
from pathlib import Path

import grpc
import jsonschema
import pytest
from likho.transcription.v1 import transcription_pb2 as pb
from likho_hinglish import Transliterator

from likho_engine import Decision, Detection, Segment
from likho_engine.transcript import default_decision
from likho_transcription import events
from likho_transcription.consumer import parse_request
from likho_transcription.errors import JobError
from likho_transcription.gateways import LanguageGateway
from likho_transcription.grpc_server import TranscriptionServicer
from likho_transcription.ids import new_id
from likho_transcription.runner import EngineProvider, JobRequest, JobRunner
from likho_transcription.settings import Settings
from likho_transcription.store import Document
from tests.conftest import contract
from tests.fakes import fake_engine, write_silent_wav

JOB = JobRequest(
    "job_01JB7Z5K3M9Q2W4X6Y8A0C1E3G", "rec_01JB7Z5K3M9Q2W4X6Y8A0C1E3G", "med_1", "wsp_01JB7Z5K3M9Q2W4X6Y8A0C1E3G"
)


def valid(event: dict, schema_file: str) -> None:
    checker = jsonschema.FormatChecker()
    jsonschema.Draft202012Validator(contract("cloudevent.schema.json"), format_checker=checker).validate(event)
    jsonschema.Draft202012Validator(contract(schema_file), format_checker=checker).validate(event["data"])


def test_parse_request_reads_the_contract_example() -> None:
    example = (Path(__file__).parent / "contracts" / "example.requested.json").read_bytes()
    job = parse_request(example)
    assert (job.model_registry_id, job.language_policy, job.force) == ("faster-whisper/turbo", "auto", False)
    assert job.job_id.startswith("job_") and job.media_id.startswith("med_")


@pytest.mark.parametrize(
    "raw",
    [
        b"not json",
        b"{}",
        b'{"type": "other.v1", "data": {}}',
        b'{"type": "likho.transcription.requested.v1", "data": {"job_id": "j"}}',
        b'{"type": "likho.transcription.requested.v1", "data": "text"}',
    ],
)
def test_parse_request_rejects_anything_else(raw: bytes) -> None:
    with pytest.raises(ValueError):
        parse_request(raw)


def test_model_names() -> None:
    provider = EngineProvider(Settings(default_model="turbo"), lambda size: None)  # type: ignore[arg-type, return-value]
    assert provider.default_registry_id == "faster-whisper/turbo"
    assert provider.size_of("") == "turbo"
    assert provider.size_of("faster-whisper/large-v3") == "large-v3"
    assert provider.size_of("small") == "small"
    for unknown in ("faster-whisper/huge", "other-engine/turbo"):
        with pytest.raises(JobError) as error:
            provider.size_of(unknown)
        assert (error.value.code, error.value.retryable) == ("model_unavailable", False)


def test_events_match_the_contracts_and_have_stable_ids() -> None:
    segment = events.segment_event(JOB, Segment(3, 1.5, 4.0, "ठीक है", "theek hai"), 60.0, attempt=1)
    valid(segment, "likho.transcription.segment.v1.schema.json")
    failed = events.failed_event(JOB, "audio_unreadable", "The audio file could not be read", attempt=2)
    valid(failed, "likho.transcription.failed.v1.schema.json")
    document = {
        "_id": "trn_01JB7Z5K3M9Q2W4X6Y8A0C1E3G",
        "version": 1,
        "language": {"detected": "hi", "probability": 0.9, "candidates": [], "decoded_as": "hi", "policy": "auto"},
        "segments": [{}, {}],
        "stats": {"audio_seconds": 60.0, "elapsed_seconds": 40.0, "chunks": 5, "silence_skipped_seconds": 2.0},
    }
    completed = events.completed_event(JOB, document)
    valid(completed, "likho.transcription.completed.v1.schema.json")
    assert completed["data"]["stats"]["segments"] == 2

    # the same event built again has the same id, so a retried publish is stored once
    assert events.completed_event(JOB, document)["id"] == completed["id"]
    again = events.segment_event(JOB, Segment(3, 1.5, 4.0, "ठीक है", "theek hai"), 60.0, attempt=1)
    assert again["id"] == segment["id"]
    assert events.segment_event(JOB, Segment(3, 1.5, 4.0, "x", "x"), 60.0, attempt=2)["id"] != segment["id"]


def test_job_error_only_accepts_contract_codes() -> None:
    with pytest.raises(AssertionError):
        JobError("made_up", "x", retryable=False)


class _Store:
    """Keeps documents in memory the way TranscriptStore numbers them."""

    def __init__(self, documents: list[Document] | None = None) -> None:
        self.documents = list(documents or [])

    async def insert(self, document: Document) -> Document:
        stored = {**document, "_id": new_id("trn"), "created_at": datetime.now(UTC), "version": len(self.documents) + 1}
        self.documents.append(stored)
        return stored

    async def get(self, transcript_id: str) -> Document | None:
        return next((d for d in self.documents if d["_id"] == transcript_id), None)


class _Language:
    """likho-language answering with the built-in rules (vocabulary version 3)."""

    def __init__(self) -> None:
        self._rules = Transliterator()

    async def decide(self, workspace_id: str, detection: Detection) -> Decision:
        return default_decision(detection)

    async def hotwords(self, workspace_id: str, language: str) -> list[str]:
        return []

    async def to_roman(self, workspace_id: str, texts: list[str], *, strict: bool = False) -> tuple[list[str], int]:
        return [self._rules.text(text) for text in texts], 3


class _Media:
    async def download(self, media_id: str, directory: Path) -> Path:
        return write_silent_wav(directory / "audio.wav")


async def test_a_failing_live_publish_does_not_cost_the_finished_transcript(caplog: pytest.LogCaptureFixture) -> None:
    settings = Settings()
    store = _Store()
    engines = EngineProvider(settings, lambda size: fake_engine()[0])
    runner = JobRunner(settings, store, _Language(), _Media(), engines)  # type: ignore[arg-type]
    sent: list[int] = []

    async def on_segment(segment: Segment, total: float) -> None:
        if segment.index == 0:
            raise ConnectionError("NATS went away")
        sent.append(segment.index)

    document = await runner.run(JOB, on_segment=on_segment)

    assert [s["text_roman"] for s in document["segments"]] == [
        "namaste, aapka order kal tak pahunch jayega",
        "dawa din mein do baar lijiye",
    ]
    assert sent == [1]  # the next line was still sent live
    assert store.documents == [document]
    assert "line 0 could not be sent live" in caplog.text


class _AbortError(Exception):
    pass


class _Context:
    async def abort(self, code: grpc.StatusCode, details: str) -> None:
        raise _AbortError(code, details)


def _unused_address() -> str:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return f"127.0.0.1:{sock.getsockname()[1]}"


async def test_retransliterate_fails_when_likho_language_is_down_instead_of_storing_the_fallback() -> None:
    original = {
        "_id": "trn_1",
        "workspace_id": "wsp_1",
        "transliterated": True,
        "vocabulary_version": 3,
        "segments": [{"index": 0, "start": 0.0, "end": 1.0, "text_script": "ठीक है", "text_roman": "theek hai"}],
    }
    store = _Store([original])
    language = LanguageGateway(_unused_address(), timeout=2)
    servicer = TranscriptionServicer(store, None, None, language)  # type: ignore[arg-type]
    try:
        with pytest.raises(_AbortError) as aborted:
            await servicer.Retransliterate(pb.RetransliterateRequest(transcript_id="trn_1"), _Context())  # type: ignore[arg-type]
        assert aborted.value.args[0] == grpc.StatusCode.UNAVAILABLE
        assert store.documents == [original]  # no version 0 stored on top

        # live transcription still falls back to the built-in rules
        assert await language.to_roman("wsp_1", ["ठीक है"]) == (["theek hai"], 0)
    finally:
        await language.close()
