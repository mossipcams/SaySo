from __future__ import annotations

import asyncio
import json
import logging
import math
import secrets
import socket
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

_LOGGER = logging.getLogger(__name__)

PORT = 2330
BIND_HOST = "0.0.0.0"
BROADCAST_ADDR = ("255.255.255.255", PORT)
TAG = "wake"
VERSION = 1
HELLO_INTERVAL_SECONDS = 300.0
PEER_TTL_SECONDS = 1800.0
REBIND_RETRY_SECONDS = 5.0
RESEND_OFFSETS_MS = (0, 15, 30)
DEDUPE_TTL_SECONDS = 2.0
DEFAULT_WINDOW_MS = 400
MAX_ID_LENGTH = 64
SAMPLE_RATE = 16000
FRAME_SAMPLES = 320
WINDOW_SECONDS = 3.0
MIN_FRAMES = 10
LATEST_FRAME_COUNT = 75
TOP_FRAME_COUNT = 10
BACKGROUND_PERCENTILE = 0.2
BACKGROUND_FLOOR_DB = -75.0
SILENCE_DB = -120.0


def normalize_phrase(phrase: str) -> str:
    return " ".join(str(phrase).split()).lower()


def round_tenth(value: float) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("energy must be finite")
    scaled = abs(number) * 10.0
    if not math.isfinite(scaled):
        raise ValueError("energy must be finite")
    rounded = math.copysign(math.floor(scaled + 0.5), number) / 10.0
    return 0.0 if rounded == 0 else rounded


def measure_energy(
    pcm_s16le: bytes, *, sample_rate: int = SAMPLE_RATE, offset: float = 0.0
) -> float | None:
    raw = bytes(pcm_s16le)
    samples = np.frombuffer(raw[: len(raw) - len(raw) % 2], dtype="<i2")
    max_samples = int(sample_rate * WINDOW_SECONDS)
    if samples.size > max_samples:
        samples = samples[-max_samples:]
    frame_count = samples.size // FRAME_SAMPLES
    if frame_count < MIN_FRAMES:
        return None
    frames = (
        samples[: frame_count * FRAME_SAMPLES]
        .reshape(frame_count, FRAME_SAMPLES)
        .astype(np.float64)
    )
    rms = np.sqrt(np.mean(frames * frames, axis=1)) / 32768.0
    with np.errstate(divide="ignore", invalid="ignore"):
        levels = np.where(
            rms > 0.0, 20.0 * np.log10(np.where(rms > 0.0, rms, 1.0)), SILENCE_DB
        )
    latest = levels[-LATEST_FRAME_COUNT:]
    top_mean = float(np.sort(latest)[-TOP_FRAME_COUNT:].mean())
    whole_sorted = np.sort(levels)
    background = max(
        float(whole_sorted[int(len(whole_sorted) * BACKGROUND_PERCENTILE)]),
        BACKGROUND_FLOOR_DB,
    )
    return float(top_mean - background + float(offset))


@dataclass(frozen=True)
class Claim:
    id: str
    nonce: int
    phrase: str
    energy: float
    address: tuple[str, int]
    received_at: float


@dataclass(frozen=True)
class HelloPacket:
    id: str


@dataclass(frozen=True)
class ClaimPacket:
    id: str
    nonce: int
    phrase: str
    energy: float


def parse_packet(data: bytes) -> HelloPacket | ClaimPacket | None:
    try:
        obj = json.loads(bytes(data).decode("utf-8"))
    except (UnicodeDecodeError, ValueError, TypeError, OverflowError, RecursionError):
        return None
    if not isinstance(obj, dict):
        return None
    if obj.get("ks") != TAG or type(obj.get("v")) is not int or obj.get("v") != VERSION:
        return None
    packet_id = obj.get("id")
    if (
        not isinstance(packet_id, str)
        or not packet_id
        or len(packet_id) > MAX_ID_LENGTH
    ):
        return None
    if obj.get("hello") is True:
        return HelloPacket(id=packet_id)
    nonce = obj.get("n")
    phrase = obj.get("p")
    energy = obj.get("e")
    if type(nonce) is not int or not isinstance(phrase, str):
        return None
    normalized = normalize_phrase(phrase)
    if not normalized:
        return None
    if isinstance(energy, bool) or not isinstance(energy, (int, float)):
        return None
    try:
        rounded = round_tenth(energy)
    except (OverflowError, ValueError):
        return None
    return ClaimPacket(id=packet_id, nonce=nonce, phrase=normalized, energy=rounded)


@dataclass(frozen=True)
class Result:
    won: bool
    claim: Claim
    rival: Claim | None = None
    rivals: tuple[Claim, ...] = ()
    fail_open: bool = False

    @property
    def rival_address(self) -> tuple[str, int] | None:
        return self.rival.address if self.rival is not None else None

    @property
    def rival_energy(self) -> float | None:
        return self.rival.energy if self.rival is not None else None

    @property
    def offset_ms(self) -> float | None:
        if self.rival is None:
            return None
        return float((self.rival.received_at - self.claim.received_at) * 1000.0)


class Transport(Protocol):
    def sendto(self, data: bytes, addr: tuple[str, int]) -> None: ...
    def close(self) -> None: ...


TransportFactory = Callable[
    [
        str,
        int,
        Callable[[bytes, tuple[str, int]], None],
        Callable[[BaseException], None],
    ],
    Awaitable[Transport],
]


async def _default_transport_factory(
    host: str,
    port: int,
    on_datagram: Callable[[bytes, tuple[str, int]], None],
    on_error: Callable[[BaseException], None],
) -> Transport:
    class Protocol(asyncio.DatagramProtocol):
        def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
            on_datagram(data, addr)

        def error_received(self, exc: Exception) -> None:
            on_error(exc)

        def connection_lost(self, exc: Exception | None) -> None:
            if exc is not None:
                on_error(exc)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.setblocking(False)
        sock.bind((host, port))
        loop = asyncio.get_running_loop()
        transport, _protocol = await loop.create_datagram_endpoint(
            lambda: Protocol(), sock=sock
        )
    except BaseException:
        sock.close()
        raise
    return transport


class WakeArbiter:
    def __init__(
        self,
        *,
        window_ms: int = DEFAULT_WINDOW_MS,
        hello_interval_seconds: float = HELLO_INTERVAL_SECONDS,
        peer_ttl_seconds: float = PEER_TTL_SECONDS,
        rebind_retry_seconds: float = REBIND_RETRY_SECONDS,
        transport_factory: TransportFactory | None = None,
        arbiter_id: str | None = None,
        nonce_source: Callable[[], int] | None = None,
    ) -> None:
        if window_ms < 100:
            raise ValueError("window_ms must be at least 100")
        self.window_ms = int(window_ms)
        self.hello_interval_seconds = float(hello_interval_seconds)
        self.peer_ttl_seconds = float(peer_ttl_seconds)
        self.rebind_retry_seconds = float(rebind_retry_seconds)
        self._transport_factory = transport_factory or _default_transport_factory
        self._nonce_source = nonce_source or (lambda: secrets.randbits(30))
        self.id = arbiter_id or secrets.token_hex(8)
        self._transport: Transport | None = None
        self._started = False
        self._stopping = False
        self._fail_open = False
        self._peers: dict[str, float] = {}
        self._seen: dict[tuple[str, int], float] = {}
        self._recent: list[Claim] = []
        self._maintain_task: asyncio.Task[None] | None = None
        self._wake = asyncio.Event()

    @property
    def bound(self) -> bool:
        return self._transport is not None

    @property
    def fail_open(self) -> bool:
        return self._fail_open

    @property
    def peers(self) -> dict[str, tuple[str, int]]:
        self._prune_peers(self._now())
        return {ip: (ip, PORT) for ip in self._peers}

    def _now(self) -> float:
        try:
            return asyncio.get_running_loop().time()
        except RuntimeError:
            return time.monotonic()

    async def start(self) -> None:
        if self._started:
            return
        self._started = True
        self._stopping = False
        await self._bind()
        self._maintain_task = asyncio.create_task(self._maintain())

    async def stop(self) -> None:
        self._stopping = True
        self._started = False
        self._wake.set()
        task, self._maintain_task = self._maintain_task, None
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._drop_transport(mark_fail_open=False)

    async def _wait(self, timeout: float) -> None:
        if self._wake.is_set():
            self._wake.clear()
            return
        try:
            await asyncio.wait_for(self._wake.wait(), timeout)
        except TimeoutError:
            self._wake.clear()

    async def _maintain(self) -> None:
        try:
            while not self._stopping:
                if self._transport is None:
                    self._wake.clear()
                    await asyncio.sleep(self.rebind_retry_seconds)
                    if self._stopping:
                        break
                    await self._bind()
                else:
                    await self._wait(self.hello_interval_seconds)
                    if self._stopping:
                        break
                    if self._transport is not None:
                        if not self._send(self._hello_payload(), BROADCAST_ADDR):
                            await asyncio.sleep(self.rebind_retry_seconds)
        except asyncio.CancelledError:
            raise
        except Exception:
            _LOGGER.exception("wake arbitration maintenance failed")

    async def _bind(self) -> bool:
        try:
            self._transport = await self._transport_factory(
                BIND_HOST, PORT, self._on_datagram, self._on_transport_error
            )
        except Exception:
            _LOGGER.exception("wake arbitration bind failed; failing open")
            self._fail_open = True
            return False
        self._fail_open = False
        if not self._send(self._hello_payload(), BROADCAST_ADDR):
            return False
        return True

    def _drop_transport(self, *, mark_fail_open: bool = True) -> None:
        transport, self._transport = self._transport, None
        if transport is not None:
            try:
                transport.close()
            except Exception:
                _LOGGER.exception("wake arbitration transport close failed")
            self._fail_open = mark_fail_open
            self._wake.set()

    def _on_transport_error(self, exc: BaseException) -> None:
        _LOGGER.exception("wake arbitration socket error", exc_info=exc)
        if isinstance(exc, OSError):
            self._drop_transport()

    def _prune_peers(self, now: float) -> None:
        for ip in [
            ip for ip, seen in self._peers.items() if now - seen > self.peer_ttl_seconds
        ]:
            del self._peers[ip]

    def _prune_seen(self, now: float) -> None:
        for key in [
            key for key, seen in self._seen.items() if now - seen > DEDUPE_TTL_SECONDS
        ]:
            del self._seen[key]
        self._recent = [
            claim
            for claim in self._recent
            if now - claim.received_at <= DEDUPE_TTL_SECONDS
        ]

    def _send(self, data: bytes, addr: tuple[str, int]) -> bool:
        transport = self._transport
        if transport is None:
            _LOGGER.warning("wake arbitration send without transport to %s", addr)
            return False
        try:
            transport.sendto(data, addr)
        except Exception:
            _LOGGER.exception("wake arbitration send to %s failed", addr)
            self._drop_transport()
            return False
        return True

    def _hello_payload(self) -> bytes:
        return json.dumps(
            {"ks": TAG, "v": VERSION, "hello": True, "id": self.id},
            separators=(",", ":"),
        ).encode("utf-8")

    def _claim_payload(self, nonce: int, phrase: str, energy: float) -> bytes:
        return json.dumps(
            {
                "ks": TAG,
                "v": VERSION,
                "id": self.id,
                "n": nonce,
                "p": phrase,
                "e": energy,
            },
            separators=(",", ":"),
        ).encode("utf-8")

    def _on_datagram(self, data: bytes, addr: tuple[str, int]) -> None:
        packet = parse_packet(data)
        if packet is None:
            _LOGGER.debug("wake arbitration ignoring malformed packet from %s", addr)
            return
        now = self._now()
        self._prune_peers(now)
        self._prune_seen(now)
        if isinstance(packet, HelloPacket):
            if packet.id == self.id:
                return
            first_time = addr[0] not in self._peers
            self._peers[addr[0]] = now
            if first_time:
                self._send(self._hello_payload(), (addr[0], PORT))
            return
        if packet.id == self.id:
            return
        self._peers[addr[0]] = now
        key = (packet.id, packet.nonce)
        if key in self._seen:
            return
        self._seen[key] = now
        self._recent.append(
            Claim(
                id=packet.id,
                nonce=packet.nonce,
                phrase=packet.phrase,
                energy=packet.energy,
                address=(addr[0], PORT),
                received_at=now,
            )
        )

    @staticmethod
    def _beats(candidate: Claim, incumbent: Claim) -> bool:
        if candidate.energy != incumbent.energy:
            return candidate.energy > incumbent.energy
        return candidate.id < incumbent.id

    def _initial_rivals(self, own: Claim) -> tuple[Claim, ...]:
        window = self.window_ms / 1000.0
        return tuple(
            claim
            for claim in self._recent
            if claim.phrase == own.phrase
            and abs(claim.received_at - own.received_at) <= window
        )

    def _late_rivals(self, own: Claim) -> tuple[Claim, ...]:
        window = self.window_ms / 1000.0
        return tuple(
            claim
            for claim in self._recent
            if claim.phrase == own.phrase
            and window < claim.received_at - own.received_at <= 2.0 * window
        )

    @staticmethod
    def _best(
        own: Claim, arrivals: tuple[Claim, ...], *, qualifying: bool = False
    ) -> Claim | None:
        best: Claim | None = None
        for candidate in arrivals:
            if qualifying and not (
                candidate.energy > own.energy
                or (candidate.energy == own.energy and candidate.id < own.id)
            ):
                continue
            if best is None or WakeArbiter._beats(candidate, best):
                best = candidate
        return best

    async def claim(self, phrase: str, energy: float) -> Result:
        own = Claim(
            id=self.id,
            nonce=int(self._nonce_source()),
            phrase=normalize_phrase(phrase),
            energy=round_tenth(float(energy)),
            address=(BIND_HOST, PORT),
            received_at=self._now(),
        )
        if self._transport is None:
            _LOGGER.warning("wake arbitration claim without transport; failing open")
            return Result(won=True, claim=own, fail_open=True)
        loop = asyncio.get_running_loop()
        start_at = loop.time()
        payload = self._claim_payload(own.nonce, own.phrase, own.energy)
        for offset_ms in RESEND_OFFSETS_MS:
            delay = start_at + offset_ms / 1000.0 - loop.time()
            if delay > 0:
                await asyncio.sleep(delay)
            self._prune_peers(self._now())
            targets = [BROADCAST_ADDR] + [(ip, PORT) for ip in self._peers]
            if any(not self._send(payload, target) for target in targets):
                _LOGGER.warning("wake arbitration claim send failed; failing open")
                return Result(
                    won=True,
                    claim=own,
                    rivals=self._initial_rivals(own),
                    fail_open=True,
                )
        remaining = start_at + self.window_ms / 1000.0 - loop.time()
        if remaining > 0:
            await asyncio.sleep(remaining)
        rivals = self._initial_rivals(own)
        if self._fail_open:
            return Result(won=True, claim=own, rivals=rivals, fail_open=True)
        rival = self._best(own, rivals)
        if rival is not None and self._beats(rival, own):
            return Result(won=False, claim=own, rival=rival, rivals=rivals)
        return Result(won=True, claim=own, rival=rival, rivals=rivals)

    async def wait_late(self, initial: Result) -> Result:
        if not initial.won or initial.fail_open:
            return initial
        own = initial.claim
        loop = asyncio.get_running_loop()
        remaining = own.received_at + 2.0 * self.window_ms / 1000.0 - loop.time()
        if remaining > 0:
            await asyncio.sleep(remaining)
        rivals = self._late_rivals(own)
        if self._fail_open:
            return Result(won=True, claim=own, rivals=rivals, fail_open=True)
        rival = self._best(own, rivals, qualifying=True)
        if rival is not None:
            return Result(won=False, claim=own, rival=rival, rivals=rivals)
        return Result(won=True, claim=own, rivals=rivals)


__all__ = [
    "Claim",
    "ClaimPacket",
    "HelloPacket",
    "PORT",
    "Result",
    "WakeArbiter",
    "measure_energy",
    "normalize_phrase",
    "parse_packet",
    "round_tenth",
]
