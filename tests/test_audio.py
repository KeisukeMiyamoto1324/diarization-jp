import asyncio
import wave
from contextlib import aclosing
from io import BytesIO

import numpy as np
from aiohttp import web
from aiohttp.test_utils import TestServer

from src.audio import iter_downloaded_audio
from src.dataset import AudioRecord


def _wav_bytes() -> bytes:
    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((2, 2, 8000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\x00\x10\x00\x20" * 800)
    return buffer.getvalue()


async def _verify_downloads() -> None:
    audio_bytes = _wav_bytes()
    eight_requests_started = asyncio.Event()
    release_slow_request = asyncio.Event()
    active = 0
    peak = 0

    async def serve_audio(request: web.Request) -> web.Response:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        if active == 8:
            eight_requests_started.set()

        try:
            await eight_requests_started.wait()
            match request.match_info["name"]:
                case "slow":
                    await release_slow_request.wait()
                case "http-error":
                    raise web.HTTPNotFound()
                case "decode-error":
                    return web.Response(body=b"invalid audio")
            return web.Response(body=audio_bytes, content_type="audio/wav")
        finally:
            active -= 1

    app = web.Application()
    app.router.add_get("/{name}", serve_audio)
    ids = ["slow", *(str(index) for index in range(7)), "http-error", "decode-error", "missing-url", "later"]
    received = []
    async with TestServer(app) as server:
        records = (
            AudioRecord(
                id=name,
                channel_title=None,
                rss_feed_url=None,
                title=None,
                description=None,
                audio_url=str(server.make_url(f"/{name}")) if name != "missing-url" else None,
                duration_seconds=None,
            )
            for name in ids
        )
        try:
            async with asyncio.timeout(15), aclosing(iter_downloaded_audio(records)) as downloads:
                async for audio in downloads:
                    assert audio.sample_rate == 16000
                    assert audio.waveform.shape == (1600,)
                    assert audio.waveform.dtype == np.float32
                    received.append(audio.record.id)
                    if audio.record.id == "later":
                        release_slow_request.set()
        finally:
            release_slow_request.set()

    assert peak == 8
    assert set(received) == {*ids[:8], "later"}
    assert len(received) == 9
    assert received.index("later") < received.index("slow")


def test_downloads_run_in_parallel_and_skip_failures() -> None:
    asyncio.run(_verify_downloads())
