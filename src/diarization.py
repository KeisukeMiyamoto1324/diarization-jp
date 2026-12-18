import asyncio
import json
from collections.abc import AsyncIterable, AsyncIterator
from dataclasses import asdict, dataclass

from aiostream import stream
from nemotron_diarization import PCM, Diarizer, SpeakerSegment

from .audio import DownloadedAudio
from .dataset import AudioRecord

BATCH_SIZE = 16


@dataclass
class DiarizedAudio:
    record: AudioRecord
    segments: list[SpeakerSegment]

    def to_json(self) -> str:
        return json.dumps({"id": self.record.id, "segments": [asdict(segment) for segment in self.segments]})


async def iter_diarized_audio(audios: AsyncIterable[DownloadedAudio]) -> AsyncIterator[DiarizedAudio]:
    batches = stream.chunks(audios, BATCH_SIZE)
    async with batches.stream() as chunks:
        diarizer = await asyncio.to_thread(Diarizer.from_pretrained, precision="fp16", max_batch_size=BATCH_SIZE)
        async for batch in chunks:
            pcm = [PCM(samples=audio.waveform, sample_rate=audio.sample_rate) for audio in batch]
            results = await asyncio.to_thread(diarizer.diarize_batch, pcm)
            for audio, segments in zip(batch, results, strict=True):
                yield DiarizedAudio(record=audio.record, segments=segments)
