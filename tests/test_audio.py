import asyncio
import wave
from contextlib import aclosing
from dataclasses import replace
from io import BytesIO
from threading import Event

import numpy as np
from aiohttp import web
from aiohttp.test_utils import TestServer
from numpy.typing import NDArray
from pytest import MonkeyPatch, raises
from torchcodec.decoders import AudioDecoder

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
                duration_seconds=1,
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


def test_missing_duration_and_at_least_one_hour_are_skipped_before_download() -> None:
    async def verify() -> None:
        requested: list[str] = []
        audio_bytes = _wav_bytes()

        async def serve(request: web.Request) -> web.Response:
            requested.append(request.match_info["name"])
            return web.Response(body=audio_bytes)

        app = web.Application()
        app.router.add_get("/{name}", serve)
        async with TestServer(app) as server:
            durations = {"too-long": 3601, "exact-limit": 3600, "short-enough": 3599, "unknown": None}
            records = [AudioRecord(name, None, None, None, None, str(server.make_url(f"/{name}")), seconds) for name, seconds in durations.items()]
            skipped: list[AudioRecord] = []
            async with aclosing(iter_downloaded_audio(records, on_skip=skipped.append)) as downloads:
                results = {audio.record.id async for audio in downloads}
            assert results == {"short-enough"}
            assert requested == ["short-enough"]
            assert len(skipped) == 3
            assert {record.id for record in skipped} == {"too-long", "exact-limit", "unknown"}

    asyncio.run(verify())


def test_download_and_decode_limits_skip_invalid_media(monkeypatch: MonkeyPatch) -> None:
    exact_duration = _wav_bytes(16_000)
    too_long = _wav_bytes(16_001)
    monkeypatch.setattr(audio_module, "MAX_AUDIO_SECONDS", 2)
    monkeypatch.setattr(audio_module, "MAX_DOWNLOAD_BYTES", len(too_long))

    async def verify() -> None:
        streamed_skip = asyncio.Event()
        skipped: list[AudioRecord] = []

        def skip(record: AudioRecord) -> None:
            skipped.append(record)
            if record.id == "large-stream":
                streamed_skip.set()

        async def serve(request: web.Request) -> web.StreamResponse:
            match request.match_info["name"]:
                case "large-header":
                    return web.Response(body=too_long + b"x")
                case "large-stream":
                    response = web.StreamResponse()
                    await response.prepare(request)
                    await response.write(too_long + b"x")
                    await asyncio.wait_for(streamed_skip.wait(), timeout=2)
                    return response
                case "too-long":
                    return web.Response(body=too_long)
            return web.Response(body=exact_duration)

        app = web.Application()
        app.router.add_get("/{name}", serve)
        async with TestServer(app) as server:
            names = ("large-header", "large-stream", "too-long", "exact-duration")
            records = [AudioRecord(name, None, None, None, None, str(server.make_url(f"/{name}")), 1) for name in names]
            async with aclosing(iter_downloaded_audio(records, on_skip=skip)) as downloads:
                results = [(audio.record.id, audio.waveform.size) async for audio in downloads]
            assert results == [("exact-duration", 32_000)]
            assert len(skipped) == 3
            assert {record.id for record in skipped} == set(names[:-1])

    asyncio.run(verify())


def test_actual_duration_limit_also_applies_without_container_duration(monkeypatch: MonkeyPatch) -> None:
    def decoder_without_duration(data: bytes, *, sample_rate: int, num_channels: int) -> AudioDecoder:
        decoder = AudioDecoder(data, sample_rate=sample_rate, num_channels=num_channels)
        decoder.metadata = replace(decoder.metadata, duration_seconds=None)
        return decoder

    monkeypatch.setattr(audio_module, "AudioDecoder", decoder_without_duration)
    monkeypatch.setattr(audio_module, "MAX_AUDIO_SECONDS", 1)
    assert audio_module._decode_audio(_wav_bytes(8_000)).size == 16_000
    with raises(ValueError, match="Audio duration exceeds"):
        audio_module._decode_audio(_wav_bytes(8_001))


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
            records = [AudioRecord(name, None, None, None, None, str(server.make_url(f"/{name}")), 1) for name in ("first", "second", "later")]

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
