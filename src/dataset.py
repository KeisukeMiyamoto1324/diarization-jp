from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
from dotenv import dotenv_values
from huggingface_hub import snapshot_download


@dataclass
class AudioRecord:
    id: str | None
    channel_title: str | None
    rss_feed_url: str | None
    title: str | None
    description: str | None
    audio_url: str | None
    duration_seconds: int | None


def iter_audio_records(dataset_dir: Path) -> Iterator[AudioRecord]:
    for parquet_path in sorted(dataset_dir.rglob("*.parquet")):
        with pq.ParquetFile(parquet_path) as parquet_file:
            for batch in parquet_file.iter_batches():
                yield from (AudioRecord(**row) for row in batch.to_pylist())


def load_audio_records(env_path: Path) -> Iterator[AudioRecord]:
    return iter_audio_records(load_dataset_snapshot(env_path))


def load_dataset_snapshot(env_path: Path, revision: str | None = None) -> Path:
    token = dotenv_values(env_path)["HF_TOKEN"]
    if not token:
        raise ValueError("HF_TOKEN is empty in .env")

    return Path(
        snapshot_download(
            repo_id="KeisukeMiyamoto/ja-audio-url-list",
            repo_type="dataset",
            revision=revision,
            allow_patterns="*.parquet",
            token=token,
        )
    )
