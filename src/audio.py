import asyncio
import logging
from collections import deque
from collections.abc import AsyncIterator, Callable, Iterable
from dataclasses import dataclass
from functools import partial
from io import BytesIO
from itertools import batched

import numpy as np
from aiohttp import ClientError, ClientSession, ClientTimeout, TCPConnector
from aiostream import stream
from numpy.typing import NDArray
from torchcodec.decoders import AudioDecoder

from .dataset import AudioRecord

SAMPLE_RATE = 16_000
DOWNLOAD_BUFFER_BYTES = 256 * 1024**2
MAX_DOWNLOAD_BYTES = 256 * 1024**2
MAX_AUDIO_SECONDS = 4 * 60 * 60
SCHEDULING_WINDOW = 32
logger = logging.getLogger(__name__)


class _AudioLimitError(ValueError):
    pass


@dataclass
class DownloadedAudio:
    record: AudioRecord
    waveform: NDArray[np.float32]
    sample_rate: int = SAMPLE_RATE


@dataclass
class _CompressedAudio:
    record: AudioRecord
    data: bytes


class _DownloadBuffer:
    def __init__(self, max_items: int, max_bytes: int) -> None:
        self._items: deque[_CompressedAudio] = deque()
        self._size = 0
        self._max_items = max_items
        self._max_bytes = max_bytes
        self._condition = asyncio.Condition()
        self._closed = False
        self._error: Exception | None = None

    async def put(self, audio: _CompressedAudio) -> None:
        size = len(audio.data)
        async with self._condition:
            # ---------------------------------------------------------
            # Let an oversized recording pass when the buffer is empty.
            # ---------------------------------------------------------
            await self._condition.wait_for(lambda: not self._items or (len(self._items) < self._max_items and self._size + size <= self._max_bytes))
            self._items.append(audio)
            self._size += size
            self._condition.notify_all()

    async def close(self, error: Exception | None = None) -> None:
        async with self._condition:
            self._closed = True
            self._error = error
            self._condition.notify_all()

    async def __aiter__(self) -> AsyncIterator[_CompressedAudio]:
        while True:
            async with self._condition:
                await self._condition.wait_for(lambda: bool(self._items) or self._closed)
                if not self._items:
                    if self._error is not None:
                        raise self._error
                    return
                audio = self._items.popleft()
                self._size -= len(audio.data)
                self._condition.notify_all()
            yield audio


def _decode_audio(data: bytes) -> NDArray[np.float32]:
    decoder = AudioDecoder(data, sample_rate=SAMPLE_RATE, num_channels=1)
    start = max(0.0, decoder.metadata.begin_stream_seconds or 0.0)
    stop = start + MAX_AUDIO_SECONDS + 1 / SAMPLE_RATE
    samples = decoder.get_samples_played_in_range(start_seconds=start, stop_seconds=stop)
    waveform = samples.data.squeeze(0).numpy()
    if waveform.size > MAX_AUDIO_SECONDS * SAMPLE_RATE or samples.pts_seconds + samples.duration_seconds >= stop - 0.5 / SAMPLE_RATE:
        raise _AudioLimitError(f"Audio exceeds {MAX_AUDIO_SECONDS:,} seconds")
    if not waveform.size or not np.isfinite(waveform).all():
        raise ValueError("Invalid PCM waveform")
    return waveform


async def _download_audio(session: ClientSession, record: AudioRecord, *, on_skip: Callable[[AudioRecord], None] | None) -> _CompressedAudio | None:
    try:
        if record.audio_url:
            async with session.get(record.audio_url, raise_for_status=True) as response:
                with BytesIO() as body:
                    if response.content_length is not None and response.content_length > MAX_DOWNLOAD_BYTES:
                        raise _AudioLimitError(f"Download exceeds {MAX_DOWNLOAD_BYTES // 1024**2} MiB")
                    async for chunk in response.content.iter_chunked(256 * 1024):
                        if body.tell() + len(chunk) > MAX_DOWNLOAD_BYTES:
                            raise _AudioLimitError(f"Download exceeds {MAX_DOWNLOAD_BYTES // 1024**2} MiB")
                        body.write(chunk)
                    return _CompressedAudio(record=record, data=body.getvalue())
    except _AudioLimitError as error:
        logger.warning("Skipping audio id=%r: %s", record.id, error)
    except (ClientError, OSError, RuntimeError, ValueError, OverflowError):
        pass
    if on_skip is not None:
        on_skip(record)
    return None


async def _decode_download(audio: _CompressedAudio, *, on_skip: Callable[[AudioRecord], None] | None) -> DownloadedAudio | None:
    try:
        waveform = await asyncio.to_thread(_decode_audio, audio.data)
    except _AudioLimitError as error:
        logger.warning("Skipping audio id=%r: %s", audio.record.id, error)
    except (AssertionError, OSError, RuntimeError, ValueError, OverflowError):
        pass
    else:
        return DownloadedAudio(record=audio.record, waveform=waveform)
    if on_skip is not None:
        on_skip(audio.record)
    return None


async def _fill_download_buffer(records: Iterable[AudioRecord], concurrency: int, buffer: _DownloadBuffer, on_skip: Callable[[AudioRecord], None] | None) -> None:
    timeout = ClientTimeout(total=300, connect=10, sock_read=30)
    try:
        connector = TCPConnector(limit=concurrency, limit_per_host=8)
        async with ClientSession(connector=connector, timeout=timeout) as session:
            downloads = stream.map(stream.iterate(records), partial(_download_audio, session, on_skip=on_skip), ordered=False, task_limit=concurrency)
            async with downloads.stream() as results:
                async for audio in results:
                    if audio is not None:
                        await buffer.put(audio)
    except Exception as error:
        await buffer.close(error)
    else:
        await buffer.close()


def _prioritize_long_recordings(records: Iterable[AudioRecord]) -> Iterable[AudioRecord]:
    for window in batched(records, SCHEDULING_WINDOW):
        yield from sorted(window, key=lambda record: record.duration_seconds or 0, reverse=True)


async def iter_downloaded_audio(
    records: Iterable[AudioRecord], *, concurrency: int = 8, decode_workers: int = 3, on_skip: Callable[[AudioRecord], None] | None = None
) -> AsyncIterator[DownloadedAudio]:
    if concurrency < 1 or decode_workers < 1:
        raise ValueError("concurrency and decode_workers must be positive")

    buffer = _DownloadBuffer(max_items=concurrency, max_bytes=DOWNLOAD_BUFFER_BYTES)
    producer = asyncio.create_task(_fill_download_buffer(_prioritize_long_recordings(records), concurrency, buffer, on_skip))
    try:
        decoded = stream.map(buffer, partial(_decode_download, on_skip=on_skip), ordered=False, task_limit=decode_workers)
        async with decoded.stream() as results:
            async for audio in results:
                if audio is not None:
                    yield audio
    finally:
        producer.cancel()
        await asyncio.gather(producer, return_exceptions=True)
