import json
from collections.abc import Iterable
from dataclasses import asdict
from itertools import batched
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


def result_row(result: DiarizedAudio) -> dict[str, str | int | None]:
    row = asdict(result.record)
    row["segments"] = json.dumps([asdict(segment) for segment in result.segments])
    row["speaker_count"] = len({segment.speaker for segment in result.segments})
    return row


def write_parquet(rows: Iterable[dict[str, str | int | None]], output_path: Path, *, replace_existing: bool = False) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output_path.parent, prefix=f".{output_path.name}.", suffix=".tmp", delete=False) as output:
        temporary_path = Path(output.name)
        try:
            with pq.ParquetWriter(output, OUTPUT_SCHEMA, compression="zstd") as writer:
                for batch in batched(rows, ROW_GROUP_SIZE):
                    writer.write_table(pa.Table.from_pylist(list(batch), schema=OUTPUT_SCHEMA))
            output.close()
            if replace_existing:
                temporary_path.replace(output_path)
            else:
                output_path.hardlink_to(temporary_path)
        finally:
            temporary_path.unlink(missing_ok=True)
    return output_path
