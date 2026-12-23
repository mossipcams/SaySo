from __future__ import annotations

import asyncio
import ctypes
import json
import logging
import sys
import threading
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from custom_components.sayso.const import (
    PROMPT_FORMAT_COMPACT,
    PROMPT_FORMAT_COMPACT_AREA,
    PROMPT_FORMAT_SAYSO,
)
from custom_components.sayso.exceptions import SaySoTimeoutError
from custom_components.sayso.inference import (
    PRELOAD_BATCH_TOKENS,
    EmbeddedEngine,
    ExternalEngine,
)

WAIT_SECONDS = 5
REPLY_TOKEN = 7
USER_MARKER = "<|im_start|>user"
AREA_MARKER = "Area context:\n"


class _HybridContext:

    def __init__(self) -> None:
        self.ctx = self
        self.attention: list[int] = []
        self.recurrent: list[int] = []

    def kv_cache_seq_rm(self, _seq: int, start: int, _end: int) -> bool:
        if start < len(self.recurrent):
            return False
        del self.attention[start:]
        return True

    def decode(self, tokens: list[int]) -> None:
        assert self.attention == self.recurrent
        self.attention.extend(tokens)
        self.recurrent.extend(tokens)

    def clear(self) -> None:
        self.attention = []
        self.recurrent = []


class _StubLlama:

    hybrid = True

    def __init__(self, **_kwargs: Any) -> None:
        self._ctx = _HybridContext()
        self._is_recurrent = False
        self._is_hybrid = self.hybrid
        self._requires_eval = True
        self.input_ids = np.zeros(16384, dtype=np.intc)
        self.n_tokens = 0
        self.evals: list[int] = []
        self.samples = 0
        self.resets = 0
        self.prompts: list[list[int]] = []
        self.on_eval: Any = lambda: None

    def tokenize(
        self, text: bytes, add_bos: bool = True, special: bool = False
    ) -> list[int]:
        return list(text)

    def reset(self) -> None:
        self.n_tokens = 0
        self.resets += 1
        self._ctx.clear()

    def eval(self, tokens: list[int]) -> None:
        self._ctx.kv_cache_seq_rm(-1, self.n_tokens, -1)
        self._ctx.decode(tokens)
        self.input_ids[self.n_tokens : self.n_tokens + len(tokens)] = tokens
        self.n_tokens += len(tokens)
        self.evals.append(len(tokens))
        self._requires_eval = False
        self.on_eval()

    def sample(self) -> int:
        self.samples += 1
        return REPLY_TOKEN

    def generate(self, tokens: list[int], **_kwargs: Any) -> Any:
        live = self.input_ids[: self.n_tokens].tolist()
        shared = 0
        for left, right in zip(live, tokens):
            if left != right:
                break
            shared += 1
        if shared and self._ctx.kv_cache_seq_rm(-1, shared, -1):
            self.n_tokens = shared
        else:
            self.reset()
        self.eval(tokens[self.n_tokens :])
        assert self._ctx.recurrent == tokens
        while True:
            token = self.sample()
            yield token
            self.eval([token])

    def create_chat_completion(
        self,
        *,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        rendered = f"tools={json.dumps(tools)}\n" if tools else ""
        for message in messages:
            rendered += f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>"
        prompt = self.tokenize(f"{rendered}<|im_start|>assistant\n".encode())
        self.prompts.append(prompt)
        completed = 0
        for _token in self.generate(prompt, temp=temperature):
            completed += 1
            if completed >= min(max_tokens, 3):
                break
        return {
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": len(prompt), "completion_tokens": completed},
        }


class _TrimmableContext(_HybridContext):

    def kv_cache_seq_rm(self, _seq: int, start: int, _end: int) -> bool:
        del self.attention[start:]
        del self.recurrent[start:]
        return True


class _StubTransformer(_StubLlama):

    hybrid = False

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._ctx = _TrimmableContext()


def _stub_module(llama: type) -> ModuleType:
    module = ModuleType("llama_cpp")

    def write_state(ctx: Any, buffer: Any, size: int, _seq: int, _flags: int) -> int:
        ctypes.memmove(buffer, bytes(ctx.recurrent), size)
        return size

    def read_state(ctx: Any, buffer: Any, size: int, _seq: int, _flags: int) -> int:
        ctx.recurrent = list(bytes(buffer)[:size])
        return size

    module.Llama = llama
    module.LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY = 1
    module.llama_state_seq_get_size_ext = lambda ctx, _seq, _flags: len(ctx.recurrent)
    module.llama_state_seq_get_data_ext = write_state
    module.llama_state_seq_set_data_ext = read_state
    return module


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": f"HassTool{index}",
            "description": "x" * 120,
            "parameters": {"type": "object", "properties": {}},
        },
    }
    for index in range(10)
]


def _messages(text: str, home: str = "SaySo.") -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": f"{home}\n{AREA_MARKER}satellite_area: Kitchen"},
        {"role": "user", "content": text},
    ]


def _boundary(prompt: list[int], marker: str = USER_MARKER) -> int:
    return bytes(prompt).rfind(marker.encode())


@pytest.fixture(name="stub")
def _stub(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "llama_cpp", _stub_module(_StubLlama))


@pytest.fixture(name="engine")
async def _engine(stub: None) -> Any:
    engine = EmbeddedEngine(Path("/model.gguf"), timeout=WAIT_SECONDS)
    await engine.async_start()
    yield engine
    await engine.async_shutdown()


async def _until(event: threading.Event) -> None:
    assert await asyncio.to_thread(event.wait, WAIT_SECONDS)


class _Gate:

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.opened = threading.Event()

    def __call__(self) -> None:
        self.entered.set()
        assert self.opened.wait(WAIT_SECONDS)


def _hold_worker(engine: EmbeddedEngine) -> _Gate:
    gate = _Gate()
    engine._executor.submit(gate)
    return gate


async def _preload_stopped_by_request(engine: EmbeddedEngine, text: str) -> Any:
    llm = engine._llm
    gate = _Gate()
    llm.on_eval = gate
    preload = asyncio.create_task(engine.async_preload(_messages("-"), tools=TOOLS))
    await _until(gate.entered)
    request = asyncio.create_task(
        engine.async_chat_completion(_messages(text), tools=TOOLS)
    )
    await asyncio.sleep(0)
    llm.on_eval = lambda: None
    gate.opened.set()
    await preload
    return await request


class TestPreloadReuse:

    @pytest.mark.parametrize(
        "prompt_format",
        [PROMPT_FORMAT_SAYSO, PROMPT_FORMAT_COMPACT, PROMPT_FORMAT_COMPACT_AREA],
    )
    async def test_prefix_is_evaluated_once_for_two_different_commands(
        self, engine: EmbeddedEngine, prompt_format: str
    ) -> None:
        llm = engine._llm
        options = {"tools": TOOLS, "prompt_format": prompt_format}

        assert await engine.async_preload(_messages("-"), **options) is None

        boundary = _boundary(llm.prompts[0])
        assert sum(llm.evals) == boundary
        assert max(llm.evals) <= PRELOAD_BATCH_TOKENS
        assert len(llm.evals) >= 3
        assert llm.samples == 0
        assert llm.preload_stop is None

        for text in ("turn on the lamp", "pause the tv"):
            result = await engine.async_chat_completion(_messages(text), **options)
            assert llm.prompts[-1][:boundary] == llm.prompts[0][:boundary]
            assert result.reused_tokens == boundary
        assert llm.resets == 1

    async def test_repeated_preload_evaluates_nothing(
        self, engine: EmbeddedEngine
    ) -> None:
        llm = engine._llm
        await engine.async_preload(_messages("-"), tools=TOOLS)
        evals = list(llm.evals)
        await engine.async_preload(_messages("-"), tools=TOOLS)
        assert llm.evals == evals

        await engine.async_chat_completion(_messages("turn on the lamp"), tools=TOOLS)
        evals, live = list(llm.evals), llm.n_tokens
        await engine.async_preload(_messages("-"), tools=TOOLS)
        assert llm.evals == evals
        assert llm.n_tokens == live

    async def test_preload_after_a_different_prompt_replaces_it(
        self, engine: EmbeddedEngine
    ) -> None:
        await engine.async_chat_completion(_messages("hi", home="Old."), tools=TOOLS)
        await engine.async_preload(_messages("-", home="New."), tools=TOOLS)
        result = await engine.async_chat_completion(
            _messages("hi", home="New."), tools=TOOLS
        )
        assert result.reused_tokens == _boundary(engine._llm.prompts[-1])

    async def test_prompt_without_a_boundary_is_left_alone(
        self, engine: EmbeddedEngine
    ) -> None:
        await engine.async_preload([{"role": "system", "content": "SaySo."}])
        assert engine._llm.evals == []

    async def test_model_that_can_rewind_needs_no_checkpoints(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "llama_cpp", _stub_module(_StubTransformer))
        engine = EmbeddedEngine(Path("/model.gguf"))
        await engine.async_start()
        try:
            await engine.async_preload(_messages("-", home="Old."), tools=TOOLS)
            await engine.async_preload(_messages("-"), tools=TOOLS)
            llm = engine._llm
            for text in ("turn on the lamp", "pause the tv"):
                result = await engine.async_chat_completion(
                    _messages(text), tools=TOOLS
                )
                assert result.reused_tokens >= _boundary(llm.prompts[-1])
            assert llm._checkpoints == []
        finally:
            await engine.async_shutdown()


class TestRequestsStopPreload:

    async def test_request_submitted_before_the_worker_starts_the_preload(
        self, engine: EmbeddedEngine
    ) -> None:
        llm = engine._llm
        gate = _hold_worker(engine)
        preload = asyncio.create_task(engine.async_preload(_messages("-"), tools=TOOLS))
        await asyncio.sleep(0)
        request = asyncio.create_task(
            engine.async_chat_completion(_messages("turn on the lamp"), tools=TOOLS)
        )
        await asyncio.sleep(0)
        assert engine._executor._work_queue.qsize() == 2
        gate.opened.set()
        await preload
        result = await request

        assert len(llm.prompts) == 1
        assert result.reused_tokens == 0

    async def test_request_during_preload_continues_from_the_evaluated_tokens(
        self, engine: EmbeddedEngine
    ) -> None:
        llm = engine._llm
        result = await _preload_stopped_by_request(engine, "turn on the lamp")

        assert llm.evals[0] == PRELOAD_BATCH_TOKENS
        assert result.reused_tokens == PRELOAD_BATCH_TOKENS
        assert llm.resets == 1

    async def test_first_command_after_a_partial_preload_saves_the_prefix(
        self, engine: EmbeddedEngine
    ) -> None:
        await _preload_stopped_by_request(engine, "turn on the lamp")
        second = await engine.async_chat_completion(
            _messages("pause the tv"), tools=TOOLS
        )
        assert second.reused_tokens == _boundary(engine._llm.prompts[-1])
        assert engine._llm.resets == 1

    async def test_second_preload_finishes_a_stopped_one(
        self, engine: EmbeddedEngine
    ) -> None:
        llm = engine._llm
        llm.on_eval = lambda: engine._waiting_requests.add("waiting")
        await engine.async_preload(_messages("-"), tools=TOOLS)
        assert llm.evals == [PRELOAD_BATCH_TOKENS]
        llm.on_eval = lambda: None
        engine._waiting_requests.clear()

        await engine.async_preload(_messages("-"), tools=TOOLS)
        assert sum(llm.evals) == _boundary(llm.prompts[0])
        assert llm.resets == 1

    async def test_request_that_already_ran_does_not_stop_the_next_preload(
        self, engine: EmbeddedEngine
    ) -> None:
        llm = engine._llm
        gate = _hold_worker(engine)
        request = asyncio.create_task(
            engine.async_chat_completion(_messages("hi", home="Old."), tools=TOOLS)
        )
        await asyncio.sleep(0)
        preload = engine._executor.submit(
            engine._preload, llm, _messages("-"), TOOLS, PROMPT_FORMAT_SAYSO
        )
        gate.opened.set()
        preload.result(WAIT_SECONDS)
        assert not request.done()
        assert llm.n_tokens == _boundary(llm.prompts[-1])
        await request

    async def test_request_that_timed_out_in_the_queue_does_not_stop_preloads(
        self, engine: EmbeddedEngine
    ) -> None:
        engine._timeout = 0.02
        gate = _hold_worker(engine)
        with pytest.raises(SaySoTimeoutError):
            await engine.async_chat_completion(_messages("hi"), tools=TOOLS)
        gate.opened.set()
        await engine.async_preload(_messages("-"), tools=TOOLS)
        assert engine._llm.n_tokens == _boundary(engine._llm.prompts[-1])


class TestPreloadShutdownAndFailure:

    async def test_shutdown_stops_a_running_preload(self, stub: None) -> None:
        engine = EmbeddedEngine(Path("/model.gguf"))
        await engine.async_start()
        llm = engine._llm
        gate = _Gate()
        llm.on_eval = gate
        preload = asyncio.create_task(engine.async_preload(_messages("-"), tools=TOOLS))
        await _until(gate.entered)
        shutdown = asyncio.create_task(engine.async_shutdown())
        await asyncio.sleep(0)
        gate.opened.set()
        await asyncio.wait_for(asyncio.gather(preload, shutdown), WAIT_SECONDS)

        assert llm.evals == [PRELOAD_BATCH_TOKENS]
        assert engine._executor is None

    async def test_shutdown_skips_a_queued_preload(self, stub: None) -> None:
        engine = EmbeddedEngine(Path("/model.gguf"))
        await engine.async_start()
        llm = engine._llm
        gate = _hold_worker(engine)
        preload = asyncio.create_task(engine.async_preload(_messages("-"), tools=TOOLS))
        await asyncio.sleep(0)
        shutdown = asyncio.create_task(engine.async_shutdown())
        await asyncio.sleep(0)
        gate.opened.set()
        await asyncio.wait_for(asyncio.gather(preload, shutdown), WAIT_SECONDS)
        assert llm.prompts == []

    async def test_failed_evaluation_is_logged_and_the_next_request_works(
        self, engine: EmbeddedEngine, caplog: pytest.LogCaptureFixture
    ) -> None:
        llm = engine._llm

        def fail_on_second_batch() -> None:
            if len(llm.evals) == 2:
                llm.n_tokens -= PRELOAD_BATCH_TOKENS
                raise RuntimeError("llama_decode returned -3")

        llm.on_eval = fail_on_second_batch
        with caplog.at_level(logging.WARNING):
            await engine.async_preload(_messages("-"), tools=TOOLS)
        assert "llama_decode returned -3" in caplog.text
        assert llm.preload_stop is None

        llm.on_eval = lambda: None
        first = await engine.async_chat_completion(_messages("hi"), tools=TOOLS)
        second = await engine.async_chat_completion(_messages("bye"), tools=TOOLS)
        assert first.content == "ok"
        assert first.reused_tokens == 0
        assert second.reused_tokens == _boundary(llm.prompts[-1])

    async def test_failure_before_evaluation_keeps_the_live_prefix(
        self, engine: EmbeddedEngine, caplog: pytest.LogCaptureFixture
    ) -> None:
        await engine.async_chat_completion(_messages("hi"), tools=TOOLS)
        await engine.async_preload([{"role": "user"}], tools=TOOLS)
        assert "could not preload" in caplog.text
        result = await engine.async_chat_completion(_messages("bye"), tools=TOOLS)
        assert result.reused_tokens == _boundary(engine._llm.prompts[-1])

    async def test_unloaded_and_external_engines_do_nothing(self) -> None:
        await EmbeddedEngine(Path("/model.gguf")).async_preload(_messages("-"))
        client = MagicMock()
        await ExternalEngine(client, "model").async_preload(
            _messages("-"), tools=TOOLS, prompt_format=PROMPT_FORMAT_COMPACT
        )
        assert client.mock_calls == []


class TestRequestsWithoutPreload:

    async def test_evaluation_steps_are_unchanged(self, engine: EmbeddedEngine) -> None:
        llm = engine._llm
        await engine.async_chat_completion(_messages("turn on the lamp"), tools=TOOLS)
        first = llm.prompts[-1]
        area, user = _boundary(first, AREA_MARKER), _boundary(first)
        assert llm.evals == [area, user - area, len(first) - user, 1, 1]
        assert [len(tokens) for tokens, _ in llm._checkpoints] == [area, user]

        llm.evals.clear()
        await engine.async_chat_completion(_messages("pause the tv"), tools=TOOLS)
        assert llm.evals == [len(llm.prompts[-1]) - user, 1, 1]

        llm.evals.clear()
        live = llm.input_ids[: llm.n_tokens].tolist()
        follow_up = [*live, *llm.tokenize(f"{USER_MARKER}\nand the fan".encode())]
        checkpoints = list(llm._checkpoints)
        assert next(llm.generate(follow_up)) == REPLY_TOKEN
        assert llm.evals == [len(follow_up) - len(live)]
        assert llm._checkpoints == checkpoints
