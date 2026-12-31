from __future__ import annotations

import asyncio
import functools
import json
import math
from collections.abc import Awaitable, Callable

import numpy as np
import pytest

from satellite.sayso.wake.arbitration import (
    BROADCAST_ADDR,
    FRAME_SAMPLES,
    MIN_FRAMES,
    PORT,
    ClaimPacket,
    HelloPacket,
    WakeArbiter,
    measure_energy,
    normalize_phrase,
    parse_packet,
    round_tenth,
)

PHRASE = "sayso"


def _run_async(coro_fn: Callable[[], Awaitable[None]]) -> Callable[[], None]:
    @functools.wraps(coro_fn)
    def wrapper() -> None:
        asyncio.run(coro_fn())

    return wrapper


def _claim_wire(
    *,
    arbiter_id: str,
    nonce: int,
    phrase: str,
    energy: float,
    hello: bool = False,
) -> bytes:
    obj: dict[str, object] = {"ks": "wake", "v": 1, "id": arbiter_id}
    if hello:
        obj["hello"] = True
    else:
        obj.update({"n": nonce, "p": phrase, "e": energy})
    return json.dumps(obj, separators=(",", ":")).encode("utf-8")


def _pcm_from_frame_db(frame_db: list[float]) -> bytes:
    chunks: list[np.ndarray] = []
    for db in frame_db:
        if db <= -120.0:
            chunks.append(np.zeros(FRAME_SAMPLES, dtype=np.int16))
            continue
        rms = 10.0 ** (db / 20.0)
        amp = int(max(1, min(32767, rms * 32768.0 * 0.25)))
        chunks.append(np.full(FRAME_SAMPLES, amp, dtype=np.int16))
    return np.concatenate(chunks).tobytes()


class FakeTransport:
    def __init__(
        self,
        *,
        hub: FakeDatagramHub,
        ip: str,
        on_datagram: Callable[[bytes, tuple[str, int]], None],
        on_error: Callable[[BaseException], None],
        send_ok: bool = True,
    ) -> None:
        self.hub = hub
        self.ip = ip
        self._on_datagram = on_datagram
        self._on_error = on_error
        self.send_ok = send_ok
        self.closed = False
        self.send_count = 0

    def sendto(self, data: bytes, addr: tuple[str, int]) -> None:
        self.send_count += 1
        if not self.send_ok:
            raise OSError("fake send failure")
        self.hub.route(self.ip, data, addr)

    def close(self) -> None:
        self.closed = True
        self.hub.unregister(self.ip)


class FakeDatagramHub:
    def __init__(self) -> None:
        self._next_host = 1
        self._peers: dict[str, Callable[[bytes, tuple[str, int]], None]] = {}

    def unregister(self, ip: str) -> None:
        self._peers.pop(ip, None)

    async def factory(
        self,
        host: str,
        port: int,
        on_datagram: Callable[[bytes, tuple[str, int]], None],
        on_error: Callable[[BaseException], None],
        *,
        send_ok: bool = True,
    ) -> FakeTransport:
        ip = f"10.9.0.{self._next_host}"
        self._next_host += 1
        transport = FakeTransport(
            hub=self,
            ip=ip,
            on_datagram=on_datagram,
            on_error=on_error,
            send_ok=send_ok,
        )
        self._peers[ip] = on_datagram
        return transport

    def route(self, sender_ip: str, data: bytes, addr: tuple[str, int]) -> None:
        target_host, target_port = addr
        if target_port != PORT:
            return
        if target_host == BROADCAST_ADDR[0]:
            targets = [ip for ip in self._peers if ip != sender_ip]
        elif target_host in self._peers and target_host != sender_ip:
            targets = [target_host]
        else:
            targets = []
        for ip in targets:
            self._peers[ip](data, (sender_ip, PORT))

    def inject(
        self,
        arbiter: WakeArbiter,
        data: bytes,
        from_ip: str = "10.9.0.99",
    ) -> None:
        arbiter._on_datagram(data, (from_ip, PORT))


def _arbiter(
    hub: FakeDatagramHub,
    *,
    arbiter_id: str,
    window_ms: int = 100,
    rebind_retry_seconds: float = 0.08,
    hello_interval_seconds: float = 3600.0,
    send_ok: bool = True,
    nonce: int = 1,
) -> WakeArbiter:
    async def factory(host, port, on_datagram, on_error):
        return await hub.factory(
            host,
            port,
            on_datagram,
            on_error,
            send_ok=send_ok,
        )

    return WakeArbiter(
        window_ms=window_ms,
        arbiter_id=arbiter_id,
        transport_factory=factory,
        rebind_retry_seconds=rebind_retry_seconds,
        hello_interval_seconds=hello_interval_seconds,
        nonce_source=lambda: nonce,
    )


def test_normalize_phrase_collapses_whitespace() -> None:
    assert normalize_phrase("  Say So  ") == "say so"


def test_round_tenth_rejects_non_finite() -> None:
    with pytest.raises(ValueError):
        round_tenth(float("nan"))


@pytest.mark.parametrize(
    ("raw", "kind"),
    [
        (
            _claim_wire(arbiter_id="aa", nonce=1, phrase="x", energy=1.0, hello=True),
            HelloPacket,
        ),
        (
            _claim_wire(arbiter_id="bb", nonce=2, phrase="Hello", energy=1.25),
            ClaimPacket,
        ),
    ],
)
def test_parse_packet_accepts_kiosk_wire(raw: bytes, kind: type) -> None:
    parsed = parse_packet(raw)
    assert isinstance(parsed, kind)


@pytest.mark.parametrize(
    "raw",
    [
        b"not json",
        b'{"ks":"wake","v":1}',
        b'{"ks":"wake","v":1,"id":"x","n":1.5,"p":"a","e":1}',
        b'{"ks":"wake","v":1,"id":"x","n":1,"p":"a","e":NaN}',
        b'{"ks":"wake","v":1,"id":"x","n":1,"p":"a","e":null}',
        b'{"ks":"wake","v":1,"id":"' + b"x" * 65 + b'","hello":true}',
        b'{"ks":"wake","v":1,"id":"x","n":1,"p":"  ","e":1}',
        b'{"ks":"other","v":1,"id":"x","hello":true}',
    ],
)
def test_parse_packet_rejects_malformed(raw: bytes) -> None:
    assert parse_packet(raw) is None


def test_measure_energy_digital_silence() -> None:
    assert measure_energy(b"\x00" * FRAME_SAMPLES * MIN_FRAMES) is None


def test_measure_energy_short_buffer() -> None:
    assert measure_energy(b"\x00" * FRAME_SAMPLES * (MIN_FRAMES - 1)) is None


def test_measure_energy_ignores_older_loud_speech() -> None:
    frame_count = 200
    quiet_tail = [-80.0] * 75
    gap = [-80.0] * (frame_count - 75 - 20)
    older_loud = [-15.0] * 20
    pcm_loud_history = _pcm_from_frame_db(gap + older_loud + quiet_tail)
    pcm_quiet = _pcm_from_frame_db([-80.0] * frame_count)
    energy = measure_energy(pcm_loud_history)
    baseline = measure_energy(pcm_quiet)
    assert energy is not None and baseline is not None
    assert energy - baseline < 3.0


def test_measure_energy_respects_background_floor_clamp() -> None:
    frames = [-90.0] * (MIN_FRAMES + 5)
    frames[-5:] = [-40.0] * 5
    energy = measure_energy(_pcm_from_frame_db(frames))
    assert energy is not None
    assert energy <= 40.0


def test_known_pcm_energy_stable() -> None:
    frames = [-70.0] * 80 + [-35.0] * 15
    pcm = _pcm_from_frame_db(frames)
    first = measure_energy(pcm, offset=0.0)
    second = measure_energy(pcm, offset=2.5)
    assert first is not None and second is not None
    assert math.isclose(second - first, 2.5, abs_tol=0.05)


@_run_async
async def test_claim_wins_with_no_peers() -> None:
    hub = FakeDatagramHub()
    arbiter = _arbiter(hub, arbiter_id="solo")
    await arbiter.start()
    try:
        result = await arbiter.claim(PHRASE, 4.0)
        assert result.won
        assert not result.fail_open
        assert result.rival is None
    finally:
        await arbiter.stop()


@_run_async
async def test_claim_loses_to_louder_initial_rival() -> None:
    hub = FakeDatagramHub()
    arbiter = _arbiter(hub, arbiter_id="low")
    await arbiter.start()
    try:
        rival = _claim_wire(arbiter_id="high", nonce=9, phrase=PHRASE, energy=8.0)
        hub.inject(arbiter, rival)
        result = await arbiter.claim(PHRASE, 2.0)
        assert not result.won
        assert result.rival is not None
        assert result.rival.energy == 8.0
    finally:
        await arbiter.stop()


@_run_async
async def test_claim_exact_energy_tie_breaks_on_lower_id() -> None:
    hub = FakeDatagramHub()
    arbiter = _arbiter(hub, arbiter_id="zzz")
    await arbiter.start()
    try:
        rival = _claim_wire(arbiter_id="aaa", nonce=3, phrase=PHRASE, energy=5.0)
        hub.inject(arbiter, rival)
        result = await arbiter.claim(PHRASE, 5.0)
        assert not result.won
        assert result.rival is not None
        assert result.rival.id == "aaa"
    finally:
        await arbiter.stop()


@_run_async
async def test_claim_wins_exact_tie_when_own_id_lower() -> None:
    hub = FakeDatagramHub()
    arbiter = _arbiter(hub, arbiter_id="aaa")
    await arbiter.start()
    try:
        rival = _claim_wire(arbiter_id="zzz", nonce=4, phrase=PHRASE, energy=5.0)
        hub.inject(arbiter, rival)
        result = await arbiter.claim(PHRASE, 5.0)
        assert result.won
        assert result.rival is not None
        assert result.rival.id == "zzz"
    finally:
        await arbiter.stop()


@_run_async
async def test_different_phrase_ignored() -> None:
    hub = FakeDatagramHub()
    arbiter = _arbiter(hub, arbiter_id="mine")
    await arbiter.start()
    try:
        rival = _claim_wire(arbiter_id="other", nonce=5, phrase="alexa", energy=9.0)
        hub.inject(arbiter, rival)
        result = await arbiter.claim(PHRASE, 1.0)
        assert result.won
        assert result.rivals == ()
    finally:
        await arbiter.stop()


@_run_async
async def test_duplicate_claim_nonce_ignored() -> None:
    hub = FakeDatagramHub()
    arbiter = _arbiter(hub, arbiter_id="mine")
    await arbiter.start()
    try:
        rival = _claim_wire(arbiter_id="dup", nonce=7, phrase=PHRASE, energy=9.0)
        hub.inject(arbiter, rival)
        hub.inject(arbiter, rival)
        result = await arbiter.claim(PHRASE, 1.0)
        assert not result.won
        assert len(result.rivals) == 1
    finally:
        await arbiter.stop()


@_run_async
async def test_hello_direct_reply_and_unicast_peer() -> None:
    hub = FakeDatagramHub()
    a = _arbiter(hub, arbiter_id="alpha")
    b = _arbiter(hub, arbiter_id="beta")
    await a.start()
    await b.start()
    try:
        await asyncio.sleep(0.05)
        assert len(a.peers) >= 1
        assert len(b.peers) >= 1
    finally:
        await a.stop()
        await b.stop()


@_run_async
async def test_two_arbiters_on_fake_network_agree() -> None:
    hub = FakeDatagramHub()
    low = _arbiter(hub, arbiter_id="low", nonce=11)
    high = _arbiter(hub, arbiter_id="high", nonce=12)
    await low.start()
    await high.start()
    try:
        await asyncio.sleep(0.05)
        low_result, high_result = await asyncio.gather(
            low.claim(PHRASE, 1.0),
            high.claim(PHRASE, 6.0),
        )
        assert low_result.won is False
        assert high_result.won is True
    finally:
        await low.stop()
        await high.stop()


@_run_async
async def test_several_rivals_pick_loudest() -> None:
    hub = FakeDatagramHub()
    arbiter = _arbiter(hub, arbiter_id="mid")
    await arbiter.start()
    try:
        hub.inject(
            arbiter,
            _claim_wire(arbiter_id="a", nonce=1, phrase=PHRASE, energy=2.0),
        )
        hub.inject(
            arbiter,
            _claim_wire(arbiter_id="b", nonce=2, phrase=PHRASE, energy=7.5),
        )
        hub.inject(
            arbiter,
            _claim_wire(arbiter_id="c", nonce=3, phrase=PHRASE, energy=3.0),
        )
        result = await arbiter.claim(PHRASE, 4.0)
        assert not result.won
        assert result.rival is not None
        assert result.rival.id == "b"
        assert result.rival.energy == 7.5
    finally:
        await arbiter.stop()


async def _inject_after_window(
    arbiter: WakeArbiter,
    hub: FakeDatagramHub,
    initial_received_at: float,
    window_ms: int,
    wire: bytes,
) -> None:
    target = initial_received_at + window_ms / 1000.0 + 0.02
    while arbiter._now() < target:
        await asyncio.sleep(0.005)
    hub.inject(arbiter, wire)


@_run_async
async def test_wait_late_louder_rival_causes_loss() -> None:
    hub = FakeDatagramHub()
    arbiter = _arbiter(hub, arbiter_id="own", window_ms=100)
    await arbiter.start()
    try:
        initial = await arbiter.claim(PHRASE, 5.0)
        assert initial.won
        wire = _claim_wire(arbiter_id="late", nonce=99, phrase=PHRASE, energy=9.0)
        late_task = asyncio.create_task(
            _inject_after_window(
                arbiter,
                hub,
                initial.claim.received_at,
                arbiter.window_ms,
                wire,
            )
        )
        final = await arbiter.wait_late(initial)
        await late_task
        assert not final.won
        assert final.rival is not None
        assert final.rival.id == "late"
    finally:
        await arbiter.stop()


@_run_async
async def test_wait_late_equal_energy_lower_id_wins() -> None:
    hub = FakeDatagramHub()
    arbiter = _arbiter(hub, arbiter_id="zzz", window_ms=100)
    await arbiter.start()
    try:
        initial = await arbiter.claim(PHRASE, 5.0)
        assert initial.won
        wire = _claim_wire(arbiter_id="aaa", nonce=100, phrase=PHRASE, energy=5.0)
        late_task = asyncio.create_task(
            _inject_after_window(
                arbiter,
                hub,
                initial.claim.received_at,
                arbiter.window_ms,
                wire,
            )
        )
        final = await arbiter.wait_late(initial)
        await late_task
        assert not final.won
        assert final.rival is not None
        assert final.rival.id == "aaa"
    finally:
        await arbiter.stop()


@_run_async
async def test_claim_without_transport_fails_open() -> None:
    hub = FakeDatagramHub()
    arbiter = _arbiter(hub, arbiter_id="open")
    result = await arbiter.claim(PHRASE, 1.0)
    assert result.won
    assert result.fail_open


@_run_async
async def test_bind_failure_fails_open() -> None:
    hub = FakeDatagramHub()

    async def broken_factory(host, port, on_datagram, on_error):
        raise OSError("bind refused")

    arbiter = WakeArbiter(
        window_ms=100,
        arbiter_id="broken",
        transport_factory=broken_factory,
        rebind_retry_seconds=0.05,
        hello_interval_seconds=3600.0,
    )
    await arbiter.start()
    try:
        assert not arbiter.bound
        assert arbiter.fail_open
        result = await arbiter.claim(PHRASE, 2.0)
        assert result.won
        assert result.fail_open
    finally:
        await arbiter.stop()


@_run_async
async def test_persistent_send_failure_backoffs_rebind() -> None:
    hub = FakeDatagramHub()
    bind_attempts = 0

    async def counting_factory(host, port, on_datagram, on_error):
        nonlocal bind_attempts
        bind_attempts += 1
        return await hub.factory(
            host,
            port,
            on_datagram,
            on_error,
            send_ok=False,
        )

    arbiter = WakeArbiter(
        window_ms=100,
        arbiter_id="retry",
        transport_factory=counting_factory,
        rebind_retry_seconds=0.06,
        hello_interval_seconds=3600.0,
    )
    await arbiter.start()
    try:
        await asyncio.sleep(0.2)
        assert bind_attempts <= 4
        assert arbiter.fail_open
    finally:
        await arbiter.stop()


@_run_async
async def test_stop_cancels_maintain_and_closes_transport() -> None:
    hub = FakeDatagramHub()
    arbiter = _arbiter(hub, arbiter_id="stop")
    await arbiter.start()
    assert arbiter.bound
    await arbiter.stop()
    assert not arbiter.bound
    assert arbiter._maintain_task is None
