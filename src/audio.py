import asyncio
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass
from itertools import islice

import numpy as np
from aiohttp import ClientError, ClientSession, ClientTimeout
from numpy.typing import NDArray
from torchcodec.decoders import AudioDecoder

from .dataset import AudioRecord

SAMPLE_RATE = 16_000


@dataclass
class DownloadedAudio:
    record: AudioRecord
    waveform: NDArray[np.float32]
    sample_rate: int = SAMPLE_RATE


def _decode_audio(data: bytes) -> NDArray[np.float32]:
    decoder = AudioDecoder(data, sample_rate=SAMPLE_RATE, num_channels=1)
    waveform = decoder.get_all_samples().data.squeeze(0).numpy()
    if not waveform.size or not np.isfinite(waveform).all():
        raise ValueError("Invalid PCM waveform")
    return waveform


async def _download_audio(session: ClientSession, record: AudioRecord) -> DownloadedAudio | None:
    if not record.audio_url:
        return None

    try:
        async with session.get(record.audio_url, raise_for_status=True) as response:
            data = await response.read()
        waveform = await asyncio.to_thread(_decode_audio, data)
    except (ClientError, OSError, RuntimeError, ValueError, OverflowError):
        return None

    return DownloadedAudio(record=record, waveform=waveform)


async def iter_downloaded_audio(records: Iterable[AudioRecord], *, concurrency: int = 8) -> AsyncIterator[DownloadedAudio]:
    if concurrency < 1:
        raise ValueError("concurrency must be positive")

    source = iter(records)
    tasks: set[asyncio.Task[DownloadedAudio | None]] = set()
    timeout = ClientTimeout(total=300, connect=10, sock_read=30)
    async with ClientSession(timeout=timeout) as session:
        try:
            for record in islice(source, concurrency):
                tasks.add(asyncio.create_task(_download_audio(session, record)))

            while tasks:
                completed, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in completed:
                    tasks.remove(task)
                    record = next(source, None)
                    if record is not None:
                        tasks.add(asyncio.create_task(_download_audio(session, record)))
                    audio = task.result()
                    if audio is not None:
                        yield audio
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
