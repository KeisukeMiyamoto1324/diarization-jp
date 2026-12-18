import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import numpy as np
from nemotron_diarization import PCM, SpeakerSegment
from pytest import MonkeyPatch

from src.audio import DownloadedAudio
from src.dataset import AudioRecord
from src.diarization import Diarizer, iter_diarized_audio
from src.output import save_diarization_results


def test_diarization_batches_and_preserves_record_mapping(monkeypatch: MonkeyPatch) -> None:
    audios = [DownloadedAudio(AudioRecord(str(index), None, None, None, None, None, None), np.full(320 + index, index, dtype=np.float32)) for index in range(17)]

    def infer(batch: list[PCM]) -> list[list[SpeakerSegment]]:
        return [[SpeakerSegment(speaker=0, start=0.0, end=float(pcm.samples[0]) / 100)] if pcm.samples[0] else [] for pcm in batch]

    diarizer = Mock()
    diarizer.diarize_batch.side_effect = infer
    load_model = Mock(return_value=diarizer)
    monkeypatch.setattr(Diarizer, "from_pretrained", load_model)

    async def inputs() -> AsyncIterator[DownloadedAudio]:
        for audio in audios:
            yield audio

    async def verify() -> None:
        results = [result async for result in iter_diarized_audio(inputs())]
        assert [result.record for result in results] == [audio.record for audio in reversed(audios)]
        assert {result.record.id: result.segments for result in results}["12"] == [SpeakerSegment(speaker=0, start=0.0, end=0.12)]
        assert json.loads(results[-1].to_json()) == {"id": "0", "segments": []}

    asyncio.run(verify())
    load_model.assert_called_once_with(precision="fp16", max_batch_size=16)
    batches = [call.args[0] for call in diarizer.diarize_batch.call_args_list]
    assert [len(batch) for batch in batches] == [16, 1]
    assert all(pcm.samples is audio.waveform and pcm.sample_rate == audio.sample_rate for pcm, audio in zip(batches[0] + batches[1], reversed(audios), strict=True))


def test_diarization_prefetches_while_gpu_is_busy(monkeypatch: MonkeyPatch) -> None:
    inference_started = Event()
    prefetched = Event()
    audio = DownloadedAudio(AudioRecord("test", None, None, None, None, None, None), np.zeros(320, dtype=np.float32))

    def infer(batch: list[PCM]) -> list[list[SpeakerSegment]]:
        inference_started.set()
        assert prefetched.wait(timeout=5)
        return [[] for _ in batch]

    diarizer = Mock()
    diarizer.diarize_batch.side_effect = infer
    monkeypatch.setattr(Diarizer, "from_pretrained", Mock(return_value=diarizer))

    async def inputs() -> AsyncIterator[DownloadedAudio]:
        for _ in range(32):
            yield audio
        assert await asyncio.to_thread(inference_started.wait, 5)
        prefetched.set()
        yield audio

    async def verify() -> None:
        results = [result async for result in iter_diarized_audio(inputs())]
        assert [result.record for result in results] == [audio.record] * 33

    asyncio.run(verify())


def test_saves_successful_rows_around_an_inference_failure(monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
    def infer(batch: list[PCM]) -> list[list[SpeakerSegment]]:
        if any(pcm.samples[0] == 1 for pcm in batch):
            raise RuntimeError("unusable waveform")
        return [[] if pcm.samples[0] == 2 else [SpeakerSegment(speaker=0, start=0.0, end=0.02)] for pcm in batch]

    diarizer = Mock()
    diarizer.diarize_batch.side_effect = infer
    monkeypatch.setattr(Diarizer, "from_pretrained", Mock(return_value=diarizer))

    async def inputs() -> AsyncIterator[DownloadedAudio]:
        for index in range(3):
            record = AudioRecord(str(index), None, None, None, None, None, None)
            yield DownloadedAudio(record, np.full(320, index, dtype=np.float32))

    path = asyncio.run(save_diarization_results(iter_diarized_audio(inputs()), tmp_path / "outputs"))
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert rows == [
        {"id": "0", "segments": [{"speaker": 0, "start": 0.0, "end": 0.02}]},
        {"id": "2", "segments": []},
    ]
    assert all(list(row) == ["id", "segments"] for row in rows)
