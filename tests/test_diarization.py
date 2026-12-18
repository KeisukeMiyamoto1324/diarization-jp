import asyncio
import json
from collections.abc import AsyncIterator
from dataclasses import asdict
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import numpy as np
import pyarrow.parquet as pq
from nemotron_diarization import PCM, SpeakerSegment
from pytest import MonkeyPatch

from src import diarization, output
from src.audio import DownloadedAudio
from src.dataset import AudioRecord
from src.diarization import Diarizer, iter_diarized_audio
from src.output import result_row, write_parquet
from src.progress import DiarizationProgress


def test_diarization_batches_and_preserves_record_mapping(monkeypatch: MonkeyPatch) -> None:
    audios = [DownloadedAudio(AudioRecord(str(index), None, None, None, None, None, None), np.full(320 + index, index, dtype=np.float32)) for index in range(17)]

    def infer(batch: list[PCM]) -> list[list[SpeakerSegment]]:
        return [[SpeakerSegment(speaker=0, start=0.0, end=float(pcm.samples[0]) / 100)] if pcm.samples[0] else [] for pcm in batch]

    diarizer = Mock()
    diarizer.diarize_batch.side_effect = infer
    load_model = Mock(return_value=diarizer)
    monkeypatch.setattr(Diarizer, "from_pretrained", load_model)
    host_stats = Mock(side_effect=[{"allocated_bytes.current": diarization.PINNED_CACHE_BYTES + 1}, {"allocated_bytes.current": 0}])
    clear_host_cache = Mock()
    monkeypatch.setattr(diarization, "host_memory_stats", host_stats)
    monkeypatch.setattr(diarization._C, "_host_emptyCache", clear_host_cache)

    async def inputs() -> AsyncIterator[DownloadedAudio]:
        for audio in audios:
            yield audio

    async def verify() -> None:
        results = [result async for result in iter_diarized_audio(inputs())]
        assert [result.record for result in results] == [audio.record for audio in reversed(audios[1:])]
        assert {result.record.id: result.segments for result in results}["12"] == [SpeakerSegment(speaker=0, start=0.0, end=0.12)]

    asyncio.run(verify())
    load_model.assert_called_once_with(precision="fp16", max_batch_size=16)
    clear_host_cache.assert_called_once_with()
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
        return [[SpeakerSegment(speaker=0, start=0.0, end=0.02)] for _ in batch]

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


def test_saves_speaker_counts_and_skips_silent_and_failed_rows(monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
    first = SpeakerSegment(speaker=0, start=0.0, end=0.005)
    second = SpeakerSegment(speaker=1, start=0.005, end=0.010)
    third = SpeakerSegment(speaker=0, start=0.010, end=0.02)
    segments_by_sample = {0: [first, second, third], 2: [], 3: [first, third], 4: [second]}

    def infer(batch: list[PCM]) -> list[list[SpeakerSegment]]:
        if any(pcm.samples[0] == 1 for pcm in batch):
            raise RuntimeError("unusable waveform")
        return [segments_by_sample[int(pcm.samples[0])] for pcm in batch]

    diarizer = Mock()
    diarizer.diarize_batch.side_effect = infer
    monkeypatch.setattr(Diarizer, "from_pretrained", Mock(return_value=diarizer))
    monkeypatch.setattr(output, "ROW_GROUP_SIZE", 2)

    records = [AudioRecord(str(index), "番組", "https://example.com/feed", f"エピソード {index}", None, f"https://example.com/{index}.wav", 20 + index) for index in range(5)]

    async def inputs() -> AsyncIterator[DownloadedAudio]:
        for index, record in enumerate(records):
            yield DownloadedAudio(record, np.full(320, index, dtype=np.float32))

    progress = DiarizationProgress(total_rows=10)

    def skip(record: AudioRecord) -> None:
        assert record.id in {"1", "2"}
        progress.skip(1)

    async def collect() -> list[dict[str, str | int | None]]:
        rows = []
        async for result in iter_diarized_audio(inputs(), on_skip=skip):
            rows.append(result_row(result))
            progress.success()
        return rows

    path = write_parquet(asyncio.run(collect()), tmp_path / "output.parquet")
    assert progress.tasks[0].completed == 5
    assert progress.tasks[0].fields == {"successful": 3, "skipped": 2}
    progress.finish()
    assert progress.tasks[0].finished
    with pq.ParquetFile(path) as parquet:
        assert [parquet.metadata.row_group(index).num_rows for index in range(parquet.num_row_groups)] == [2, 1]
        table = parquet.read()
    assert table.column_names == ["id", "segments", "speaker_count", "channel_title", "rss_feed_url", "title", "description", "audio_url", "duration_seconds"]
    assert table.drop(["segments", "speaker_count"]).to_pylist() == [asdict(records[index]) for index in (0, 3, 4)]
    assert table["speaker_count"].to_pylist() == [2, 1, 1]
    assert [json.loads(value) for value in table["segments"].to_pylist()] == [[asdict(segment) for segment in segments_by_sample[index]] for index in (0, 3, 4)]
