import json
from collections.abc import AsyncIterable
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import pyarrow as pa
import pyarrow.parquet as pq

from .diarization import DiarizedAudio

ROW_GROUP_SIZE = 128
OUTPUT_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("segments", pa.string()),
        ("speaker_count", pa.int64()),
        ("channel_title", pa.string()),
        ("rss_feed_url", pa.string()),
        ("title", pa.string()),
        ("description", pa.string()),
        ("audio_url", pa.string()),
        ("duration_seconds", pa.int64()),
    ]
)


async def save_diarization_results(results: AsyncIterable[DiarizedAudio], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    pending: list[dict[str, str | int | None]] = []
    with NamedTemporaryFile(dir=output_dir, prefix="diarization-", suffix=".parquet", delete=False) as output:
        with pq.ParquetWriter(output, OUTPUT_SCHEMA, compression="zstd") as writer:
            try:
                async for result in results:
                    row = asdict(result.record)
                    row["segments"] = json.dumps([asdict(segment) for segment in result.segments])
                    row["speaker_count"] = len({segment.speaker for segment in result.segments})
                    pending.append(row)
                    if len(pending) == ROW_GROUP_SIZE:
                        batch, pending = pending, []
                        writer.write_table(pa.Table.from_pylist(batch, schema=OUTPUT_SCHEMA))
            finally:
                if pending:
                    writer.write_table(pa.Table.from_pylist(pending, schema=OUTPUT_SCHEMA))
        return Path(output.name)
