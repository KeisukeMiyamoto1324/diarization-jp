import asyncio
from contextlib import aclosing
from pathlib import Path

from dotenv import load_dotenv

from src.audio import iter_downloaded_audio
from src.dataset import load_audio_records
from src.diarization import iter_diarized_audio


async def main() -> None:
    env_path = Path(__file__).with_name(".env")
    load_dotenv(env_path, override=True)
    records = load_audio_records(env_path)
    async with aclosing(iter_diarized_audio(iter_downloaded_audio(records))) as results:
        async for result in results:
            print(result.to_json())


if __name__ == "__main__":
    asyncio.run(main())
