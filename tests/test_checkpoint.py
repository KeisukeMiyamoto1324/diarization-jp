import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq
from nemotron_diarization import SpeakerSegment

from src.checkpoint import open_checkpoint
from src.dataset import AudioRecord
from src.diarization import DiarizedAudio
from src.output import write_parquet


def test_resume_after_process_exit_keeps_exact_completed_rows(tmp_path: Path) -> None:
    path = tmp_path / "output.parquet.sqlite3"
    script = """
import os
import sys
from pathlib import Path
from nemotron_diarization import SpeakerSegment
from src import checkpoint
from src.dataset import AudioRecord
from src.diarization import DiarizedAudio

checkpoint.CHECKPOINT_BATCH_SIZE = 2
audio = [AudioRecord('duplicate', None, None, str(i), None, None, None) for i in range(5)]
with checkpoint.open_checkpoint(Path(sys.argv[1]), 4, resume=False) as store:
    store.bind_revision('revision-a')
    first, second, third, fourth = store.remaining_records(audio)
    speaker = [SpeakerSegment(speaker=0, start=0.0, end=1.0)]
    store.save(DiarizedAudio(third, speaker))
    store.skip(second)
    store.save(DiarizedAudio(first, speaker))
    os._exit(29)
"""
    process = subprocess.run([sys.executable, "-c", script, str(path)], check=False)
    assert process.returncode == 29

    audio = [AudioRecord("duplicate", None, None, str(index), None, None, None) for index in range(5)]
    speaker = [SpeakerSegment(speaker=0, start=0.0, end=1.0)]
    with open_checkpoint(path, 5, resume=True) as store:
        assert store.revision == "revision-a"
        assert (store.successful, store.skipped) == (1, 1)
        remaining = list(store.remaining_records(audio))
        assert [record.title for record in remaining] == ["0", "3", "4"]
        for record in remaining:
            store.save(DiarizedAudio(record, speaker))
        store.flush()
        output = write_parquet(store.output_rows(), tmp_path / "output.parquet")

    assert pq.read_table(output, columns=["title"])["title"].to_pylist() == ["0", "2", "3", "4"]
    with open_checkpoint(path, None, resume=True) as store:
        assert (store.row_limit, store.successful, store.skipped) == (5, 4, 1)
        assert list(store.remaining_records(audio)) == []
    with open_checkpoint(path, 3, resume=True) as store:
        assert (store.successful, store.skipped) == (2, 1)
        assert [row["title"] for row in store.output_rows()] == ["0", "2"]
    with open_checkpoint(path, 5, resume=True) as store:
        assert (store.successful, store.skipped) == (4, 1)
        assert list(store.remaining_records(audio)) == []
