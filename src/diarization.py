import asyncio
import logging
from collections.abc import AsyncIterable, AsyncIterator, Callable, Iterator
from dataclasses import dataclass
from functools import partial
from itertools import batched

from aiostream import stream
from nemotron_diarization import PCM, Diarizer, SpeakerSegment
from torch import _C
from torch.cuda.memory import host_memory_stats

from .audio import DownloadedAudio
from .dataset import AudioRecord

BATCH_SIZE = 16
WINDOW_SIZE = 2 * BATCH_SIZE
WINDOW_BYTES = 1024**3
PINNED_CACHE_BYTES = 2 * 1024**3
logger = logging.getLogger(__name__)


@dataclass
class DiarizedAudio:
    record: AudioRecord
    segments: list[SpeakerSegment]


async def _audio_windows(audios: AsyncIterable[DownloadedAudio]) -> AsyncIterator[list[DownloadedAudio]]:
    window: list[DownloadedAudio] = []
    window_bytes = 0
    async with stream.iterate(audios).stream() as source:
        async for audio in source:
            size = audio.waveform.nbytes
            if window and window_bytes + size > WINDOW_BYTES:
                yield window
                window = []
                window_bytes = 0
            window.append(audio)
            window_bytes += size
            if len(window) == WINDOW_SIZE:
                yield window
                window = []
                window_bytes = 0
    if window:
        yield window


def _diarize_batch(diarizer: Diarizer, batch: tuple[DownloadedAudio, ...]) -> Iterator[DiarizedAudio]:
    pcm = [PCM(samples=audio.waveform, sample_rate=audio.sample_rate) for audio in batch]
    try:
        segments = diarizer.diarize_batch(pcm)
    except (AssertionError, OSError, OverflowError, RuntimeError, ValueError) as error:
        if len(batch) == 1:
            logger.warning("Diarization failed for id=%r: %s", batch[0].record.id, error)
            return
    else:
        yield from (DiarizedAudio(record=audio.record, segments=result) for audio, result in zip(batch, segments, strict=True) if result)
        return

    midpoint = len(batch) // 2
    yield from _diarize_batch(diarizer, batch[:midpoint])
    yield from _diarize_batch(diarizer, batch[midpoint:])


def _diarize_window(diarizer: Diarizer, window: list[DownloadedAudio]) -> list[DiarizedAudio]:
    ordered = sorted(window, key=lambda audio: audio.waveform.size / audio.sample_rate, reverse=True)
    results = []
    for batch in batched(ordered, BATCH_SIZE):
        results.extend(_diarize_batch(diarizer, batch))
        # ---------------------------------------------------------
        # Release cached pinned host buffers after batches with large waveforms.
        # ---------------------------------------------------------
        if host_memory_stats().get("allocated_bytes.current", 0) > PINNED_CACHE_BYTES:
            _C._host_emptyCache()
    return results


async def _diarize_on_gpu(diarizer: Diarizer, gpu: asyncio.Lock, window: list[DownloadedAudio], *, on_skip: Callable[[AudioRecord], None] | None) -> list[DiarizedAudio]:
    async with gpu:
        results = await asyncio.to_thread(_diarize_window, diarizer, window)
    if len(window) != len(results) and on_skip is not None:
        completed = {id(result.record) for result in results}
        for audio in window:
            if id(audio.record) not in completed:
                on_skip(audio.record)
    return results


async def iter_diarized_audio(audios: AsyncIterable[DownloadedAudio], *, on_skip: Callable[[AudioRecord], None] | None = None) -> AsyncIterator[DiarizedAudio]:
    diarizer = await asyncio.to_thread(Diarizer.from_pretrained, precision="fp16", max_batch_size=BATCH_SIZE)
    process_window = partial(_diarize_on_gpu, diarizer, asyncio.Lock(), on_skip=on_skip)
    windows = stream.map(_audio_windows(audios), process_window, task_limit=2)
    async with windows.stream() as results:
        async for window in results:
            for result in window:
                yield result
