import asyncio
import wave
from contextlib import aclosing
from io import BytesIO
from threading import Event

import numpy as np
from aiohttp import web
from aiohttp.test_utils import TestServer
from numpy.typing import NDArray
from pytest import MonkeyPatch

from src import audio as audio_module
from src.audio import iter_downloaded_audio
from src.dataset import AudioRecord


def _wav_bytes(frames: int = 800) -> bytes:
    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((2, 2, 8000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\x00\x10\x00\x20" * frames)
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
    skipped: list[AudioRecord] = []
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
            async with asyncio.timeout(15), aclosing(iter_downloaded_audio(records, on_skip=skipped.append)) as downloads:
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
    assert {record.id for record in skipped} == {"http-error", "decode-error", "missing-url"}
    assert len(skipped) == 3


def test_downloads_run_in_parallel_and_skip_failures() -> None:
    asyncio.run(_verify_downloads())


def test_audio_limits_skip_oversized_inputs_and_keep_exact_duration_limit(monkeypatch: MonkeyPatch) -> None:
    at_limit = _wav_bytes(8000)
    too_long = _wav_bytes(8001)
    monkeypatch.setattr(audio_module, "MAX_AUDIO_SECONDS", 1)
    monkeypatch.setattr(audio_module, "MAX_DOWNLOAD_BYTES", len(too_long))

    async def verify() -> None:
        async def serve(request: web.Request) -> web.StreamResponse:
            match request.match_info["name"]:
                case "large-header":
                    return web.Response(body=too_long + b"x")
                case "large-stream":
                    response = web.StreamResponse()
                    await response.prepare(request)
                    await response.write(too_long + b"x")
                    return response
                case "too-long":
                    return web.Response(body=too_long)
            return web.Response(body=at_limit)

        app = web.Application()
        app.router.add_get("/{name}", serve)
        async with TestServer(app) as server:
            names = ("large-header", "large-stream", "too-long", "exact-limit")
            records = [AudioRecord(name, None, None, None, None, str(server.make_url(f"/{name}")), None) for name in names]
            skipped: list[AudioRecord] = []
            async with aclosing(iter_downloaded_audio(records, on_skip=skipped.append)) as downloads:
                results = [audio async for audio in downloads]
            assert [(audio.record.id, audio.waveform.size) for audio in results] == [("exact-limit", 16_000)]
            assert {record.id for record in skipped} == set(names[:-1])
            assert len(skipped) == 3

    asyncio.run(verify())


def test_downloads_continue_while_decoder_is_busy(monkeypatch: MonkeyPatch) -> None:
    release_decode = Event()
    original_decode = audio_module._decode_audio

    def wait_for_downloads(data: bytes) -> NDArray[np.float32]:
        assert release_decode.wait(timeout=10)
        return original_decode(data)

    monkeypatch.setattr(audio_module, "_decode_audio", wait_for_downloads)

    async def verify() -> None:
        audio_bytes = _wav_bytes()
        later_download = asyncio.Event()

        async def serve(request: web.Request) -> web.Response:
            if request.match_info["name"] == "later":
                later_download.set()
            return web.Response(body=audio_bytes)

        app = web.Application()
        app.router.add_get("/{name}", serve)
        async with TestServer(app) as server:
            records = [AudioRecord(name, None, None, None, None, str(server.make_url(f"/{name}")), None) for name in ("first", "second", "later")]

            async def consume() -> set[str | None]:
                async with aclosing(iter_downloaded_audio(records, concurrency=1, decode_workers=1)) as downloads:
                    return {audio.record.id async for audio in downloads}

            task = asyncio.create_task(consume())
            try:
                await asyncio.wait_for(later_download.wait(), timeout=5)
            finally:
                release_decode.set()
                received = await task
            assert received == {"first", "second", "later"}

    asyncio.run(verify())
