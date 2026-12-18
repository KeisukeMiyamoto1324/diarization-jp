import asyncio
from contextlib import aclosing
from itertools import islice
from pathlib import Path

from dotenv import load_dotenv

from src.audio import iter_downloaded_audio
from src.dataset import load_audio_records
from src.diarization import iter_diarized_audio
from src.output import save_diarization_results

MAX_INPUT_ROWS = 200000


async def main() -> None:
    project_dir = Path(__file__).parent
    env_path = project_dir / ".env"
    load_dotenv(env_path, override=True)
    records = islice(load_audio_records(env_path), MAX_INPUT_ROWS)
    async with aclosing(iter_diarized_audio(iter_downloaded_audio(records))) as results:
        output_path = await save_diarization_results(results, project_dir / "outputs")
    print(output_path)


if __name__ == "__main__":
    asyncio.run(main())
