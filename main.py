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


def main() -> None:
    token = dotenv_values(Path(__file__).with_name(".env"))["HF_TOKEN"]
    if not token:
        raise ValueError("HF_TOKEN is empty in .env")

    dataset_dir = Path(
        snapshot_download(
            repo_id="KeisukeMiyamoto/ja-audio-url-list",
            repo_type="dataset",
            allow_patterns="*.parquet",
            token=token,
        )
    )
    for record in iter_audio_records(dataset_dir):
        print(record.id)


if __name__ == "__main__":
    main()
