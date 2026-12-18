import asyncio
from contextlib import aclosing
from itertools import islice
from pathlib import Path

from dotenv import load_dotenv

from src.audio import iter_downloaded_audio
from src.dataset import load_audio_records
from src.diarization import iter_diarized_audio
from src.output import save_diarization_results
from src.progress import DiarizationProgress

MAX_INPUT_ROWS = 200000


async def main() -> None:
    project_dir = Path(__file__).parent
    env_path = project_dir / ".env"
    load_dotenv(env_path, override=True)
    with DiarizationProgress(MAX_INPUT_ROWS) as progress:
        records = islice(load_audio_records(env_path), MAX_INPUT_ROWS)
        audios = iter_downloaded_audio(records, on_skip=progress.skip)
        async with aclosing(iter_diarized_audio(audios, on_skip=progress.skip)) as results:
            output_path = await save_diarization_results(progress.track_results(results), project_dir / "outputs")
        progress.finish()
    print(output_path)


if __name__ == "__main__":
    asyncio.run(main())
