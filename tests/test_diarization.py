import asyncio
import json
from collections.abc import AsyncIterator
from unittest.mock import Mock

import numpy as np
from nemotron_diarization import SpeakerSegment
from pytest import MonkeyPatch

from src.audio import DownloadedAudio
from src.dataset import AudioRecord
from src.diarization import Diarizer, iter_diarized_audio


def test_diarization_batches_and_preserves_record_mapping(monkeypatch: MonkeyPatch) -> None:
    audios = [DownloadedAudio(AudioRecord(str(index), None, None, None, None, None, None), np.full(320, index, dtype=np.float32)) for index in range(17)]
    diarizer = Mock()
    diarizer.diarize_batch.side_effect = [
        [[SpeakerSegment(speaker=0, start=0.0, end=index / 100)] for index in range(16)],
        [[]],
    ]
    load_model = Mock(return_value=diarizer)
    monkeypatch.setattr(Diarizer, "from_pretrained", load_model)

    async def inputs() -> AsyncIterator[DownloadedAudio]:
        for audio in audios:
            yield audio

    async def verify() -> None:
        results = [result async for result in iter_diarized_audio(inputs())]
        assert [result.record for result in results] == [audio.record for audio in audios]
        assert results[12].segments == [SpeakerSegment(speaker=0, start=0.0, end=0.12)]
        assert json.loads(results[-1].to_json()) == {"id": "16", "segments": []}

    asyncio.run(verify())
    load_model.assert_called_once_with(precision="fp16", max_batch_size=16)
    batches = [call.args[0] for call in diarizer.diarize_batch.call_args_list]
    assert [len(batch) for batch in batches] == [16, 1]
    assert all(pcm.samples is audio.waveform and pcm.sample_rate == audio.sample_rate for pcm, audio in zip(batches[0] + batches[1], audios, strict=True))
