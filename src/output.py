from collections.abc import AsyncIterable
from pathlib import Path
from tempfile import NamedTemporaryFile

from .diarization import DiarizedAudio


async def save_diarization_results(results: AsyncIterable[DiarizedAudio], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", buffering=1, encoding="utf-8", dir=output_dir, prefix="diarization-", suffix=".jsonl", delete=False) as output:
        async for result in results:
            output.write(result.to_json() + "\n")
        return Path(output.name)
