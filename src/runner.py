import sys
from contextlib import aclosing
from itertools import chain
from pathlib import Path

from dotenv import load_dotenv

from .audio import iter_downloaded_audio
from .checkpoint import open_checkpoint
from .dataset import AudioRecord, iter_audio_records, load_dataset_snapshot
from .diarization import iter_diarized_audio
from .output import write_parquet
from .progress import DiarizationProgress


async def run_diarization(env_path: Path, output_path: Path, checkpoint_path: Path, row_limit: int | None, *, resume: bool, replace_existing: bool) -> Path:
    if output_path.exists() and not replace_existing:
        raise FileExistsError(f"Output already exists: {output_path}")
    load_dotenv(env_path, override=True)
    with open_checkpoint(checkpoint_path, row_limit, resume=resume) as checkpoint:
        print(f"Checkpoint: {checkpoint_path}", file=sys.stderr, flush=True)
        dataset_dir = load_dataset_snapshot(env_path, checkpoint.revision)
        checkpoint.bind_revision(dataset_dir.name)
        records = checkpoint.remaining_records(iter_audio_records(dataset_dir))

        with DiarizationProgress(checkpoint.row_limit, successful=checkpoint.successful, skipped=checkpoint.skipped) as progress:

            def skip(record: AudioRecord) -> None:
                checkpoint.skip(record)
                progress.skip(1)

            if (first := next(records, None)) is not None:
                audio_stream = iter_downloaded_audio(chain((first,), records), on_skip=skip)
                async with aclosing(audio_stream) as audios, aclosing(iter_diarized_audio(audios, on_skip=skip)) as results:
                    async for result in results:
                        checkpoint.save(result)
                        progress.success()
            checkpoint.flush()
            path = write_parquet(checkpoint.output_rows(), output_path, replace_existing=replace_existing)
            progress.finish()
            return path
