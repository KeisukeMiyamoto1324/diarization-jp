import asyncio
from pathlib import Path

from src.audio import iter_downloaded_audio
from src.dataset import load_audio_records


async def main() -> None:
    records = load_audio_records(Path(__file__).with_name(".env"))
    async for audio in iter_downloaded_audio(records):
        print(audio.record.id)


if __name__ == "__main__":
    asyncio.run(main())
