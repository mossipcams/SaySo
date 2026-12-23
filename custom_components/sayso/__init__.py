
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import voluptuous as vol

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import (
    CONF_API_KEY,
    CONF_LLM_HASS_API,
    CONF_MODEL,
    CONF_URL,
    Platform,
)
from homeassistant.core import (
    HomeAssistant,
    ServiceCall,
    ServiceResponse,
    SupportsResponse,
)
from homeassistant.exceptions import ConfigEntryNotReady
from homeassistant.helpers import config_validation as cv
from homeassistant.helpers.llm import LLM_API_ASSIST

from .client import LlamaCppClient
from .const import (
    BACKEND_EMBEDDED,
    BACKEND_EXTERNAL,
    CONF_DUCK_VOLUME,
    CONF_MAX_OUTPUT_TOKENS,
    CONF_MAX_TOOL_ITERATIONS,
    CONF_MODEL_PATH,
    CONF_N_CTX,
    CONF_N_THREADS,
    CONF_PROMPT,
    CONF_PROMPT_FORMAT,
    CONF_TEMPERATURE,
    CONF_TIMEOUT,
    CONF_TRACE_MAX_INTERACTIONS,
    CONF_TRACE_RETENTION_DAYS,
    CONF_TRACE_STORE_UTTERANCES,
    DEFAULT_DUCK_VOLUME,
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_MAX_TOOL_ITERATIONS,
    DEFAULT_MODEL_FILENAME,
    DEFAULT_N_CTX,
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_TEMPERATURE,
    DEFAULT_TIMEOUT,
    DEFAULT_TRACE_MAX_INTERACTIONS,
    DEFAULT_TRACE_RETENTION_DAYS,
    DEFAULT_TRACE_STORE_UTTERANCES,
    DOMAIN,
    EMBEDDED_MODELS,
    LEGACY_DEFAULT_MODEL_FILENAME,
    PROMPT_FORMAT_COMPACT,
    SERVICE_GET_TRACE,
    SERVICE_LIST_TRACES,
)
from .exceptions import SaySoError, SaySoModelLoadError
from .inference import (
    EmbeddedEngine,
    ExternalEngine,
    SaySoInferenceEngine,
    entry_backend,
)
from .model_store import async_ensure_llama_cpp, async_ensure_model, models_dir
from .trace_store import TraceRecorder, TraceStore
from .vad_sensitivity import (
    VadSensitivitySetup,
    async_setup_vad_sensitivity,
    async_teardown_vad_sensitivity,
)
_LOGGER = logging.getLogger(__name__)

PLATFORMS: list[Platform] = [Platform.CONVERSATION]

type SaySoConfigEntry = ConfigEntry[SaySoRuntimeData]

GET_TRACE_SCHEMA = vol.Schema({vol.Required("trace_id"): cv.string})

LIST_TRACES_SCHEMA = vol.Schema(
    {
        vol.Optional("limit", default=50): vol.All(int, vol.Range(min=1, max=1000)),
        vol.Optional("only_failures", default=False): cv.boolean,
        vol.Optional("error_stage"): cv.string,
        vol.Optional("start_time"): cv.datetime,
        vol.Optional("end_time"): cv.datetime,
    }
)


@dataclass
class SaySoRuntimeData:

    engine: SaySoInferenceEngine
    client: LlamaCppClient | None
    model: str
    llm_api: str
    system_prompt: str
    temperature: float
    max_output_tokens: int
    max_tool_iterations: int
    traces: TraceStore
    tracer: TraceRecorder
    vad: VadSensitivitySetup | None = None


async def async_setup(hass: HomeAssistant, config: dict) -> bool:
    hass.data.setdefault(DOMAIN, {})
    _async_register_trace_services(hass)
    _async_register_volume_step(hass)
    return True


def _async_register_volume_step(hass: HomeAssistant) -> None:
    try:
        from .volume_step import async_register_volume_step

        async_register_volume_step(hass)
    except Exception:
        _LOGGER.exception(
            "Volume step fallback disabled; Home Assistant's default relative volume handler stays active"
        )


def _async_trace_stores(hass: HomeAssistant) -> list[TraceStore]:
    stores: list[TraceStore] = []
    for entry in hass.config_entries.async_entries(DOMAIN):
        runtime = getattr(entry, "runtime_data", None)
        if runtime is not None:
            stores.append(runtime.traces)
    return stores


def _async_register_trace_services(hass: HomeAssistant) -> None:
    if hass.services.has_service(DOMAIN, SERVICE_GET_TRACE):
        return

    async def async_get_trace(call: ServiceCall) -> ServiceResponse:
        trace_id = call.data["trace_id"]
        for store in _async_trace_stores(hass):
            if (trace := store.get(trace_id)) is not None:
                return trace
        return {"summary": None, "events": []}

    async def async_list_traces(call: ServiceCall) -> ServiceResponse:
        limit: int = call.data["limit"]
        start_time: datetime | None = call.data.get("start_time")
        end_time: datetime | None = call.data.get("end_time")
        traces: list[dict[str, Any]] = []
        for store in _async_trace_stores(hass):
            traces.extend(
                store.query(
                    limit=limit,
                    only_failures=call.data["only_failures"],
                    error_stage=call.data.get("error_stage"),
                    start_time=start_time,
                    end_time=end_time,
                )
            )
        traces.sort(key=lambda summary: summary.get("started_at") or "", reverse=True)
        return {"traces": traces[:limit]}

    hass.services.async_register(
        DOMAIN,
        SERVICE_GET_TRACE,
        async_get_trace,
        schema=GET_TRACE_SCHEMA,
        supports_response=SupportsResponse.ONLY,
    )
    hass.services.async_register(
        DOMAIN,
        SERVICE_LIST_TRACES,
        async_list_traces,
        schema=LIST_TRACES_SCHEMA,
        supports_response=SupportsResponse.ONLY,
    )


def _synced_embedded_options(entry: SaySoConfigEntry) -> dict[str, Any] | None:
    options = entry.options
    if entry_backend(entry) != BACKEND_EMBEDDED or options.get(CONF_MODEL_PATH):
        return None
    model = options.get(CONF_MODEL)
    if model in EMBEDDED_MODELS or (model and Path(model).is_absolute()):
        return None
    return {**options, CONF_MODEL: DEFAULT_MODEL_FILENAME}


def _v20_default_options(entry: SaySoConfigEntry) -> dict[str, Any] | None:
    options = entry.options
    if (
        entry_backend(entry) != BACKEND_EMBEDDED
        or options.get(CONF_MODEL) != LEGACY_DEFAULT_MODEL_FILENAME
    ):
        return None
    return {
        **options,
        CONF_MODEL: DEFAULT_MODEL_FILENAME,
        CONF_PROMPT_FORMAT: PROMPT_FORMAT_COMPACT,
    }


async def async_migrate_entry(hass: HomeAssistant, entry: SaySoConfigEntry) -> bool:
    if entry.version > 1:
        return False
    if entry.minor_version < 2:
        options = _migrated_embedded_options(hass, entry) or dict(entry.options)
        hass.config_entries.async_update_entry(entry, options=options, minor_version=2)
    if entry.minor_version < 3:
        options = _v20_default_options(entry) or dict(entry.options)
        hass.config_entries.async_update_entry(entry, options=options, minor_version=3)
    return True


def _migrated_embedded_options(
    hass: HomeAssistant, entry: SaySoConfigEntry
) -> dict[str, Any] | None:
    options = entry.options
    legacy_path = options.get(CONF_MODEL_PATH)
    if entry_backend(entry) != BACKEND_EMBEDDED or not legacy_path:
        return None
    path = Path(legacy_path)
    if path.parent == models_dir(hass) and path.name in EMBEDDED_MODELS:
        model = path.name
    else:
        model = legacy_path
    return {**options, CONF_MODEL: model, CONF_MODEL_PATH: ""}


async def _async_build_engine(
    hass: HomeAssistant, entry: SaySoConfigEntry
) -> tuple[SaySoInferenceEngine, LlamaCppClient | None]:
    options = entry.options
    timeout = options.get(CONF_TIMEOUT, DEFAULT_TIMEOUT)
    client: LlamaCppClient | None = None

    if entry_backend(entry) == BACKEND_EXTERNAL:
        client = LlamaCppClient.from_hass(
            hass,
            entry.data[CONF_URL],
            api_key=entry.data.get(CONF_API_KEY),
            timeout=timeout,
        )
        try:
            await client.validate_model(options[CONF_MODEL])
        except SaySoError:
            pass
        engine: SaySoInferenceEngine = ExternalEngine(client, options[CONF_MODEL])
    else:
        try:
            await async_ensure_llama_cpp(hass)
            model = options[CONF_MODEL]
            if model in EMBEDDED_MODELS:
                catalog = EMBEDDED_MODELS[model]
                model_path = await async_ensure_model(
                    hass,
                    url=catalog.url,
                    filename=model,
                    sha256=catalog.sha256,
                )
            else:
                model_path = Path(model)
                if not await hass.async_add_executor_job(model_path.is_file):
                    raise SaySoModelLoadError(f"Model file not found: {model_path}")
        except SaySoError as err:
            raise ConfigEntryNotReady(str(err)) from err

        engine = EmbeddedEngine(
            model_path,
            n_ctx=int(options.get(CONF_N_CTX, DEFAULT_N_CTX)),
            n_threads=int(options.get(CONF_N_THREADS) or 0) or None,
            timeout=timeout,
        )

    try:
        await engine.async_start()
    except SaySoError as err:
        await engine.async_shutdown()
        raise ConfigEntryNotReady(str(err)) from err
    return engine, client


async def async_setup_entry(hass: HomeAssistant, entry: SaySoConfigEntry) -> bool:
    synced_options = _synced_embedded_options(entry)
    if synced_options is not None:
        hass.config_entries.async_update_entry(entry, options=synced_options)
    options = entry.options
    engine, client = await _async_build_engine(hass, entry)

    traces = TraceStore(
        hass,
        retention_days=int(
            options.get(CONF_TRACE_RETENTION_DAYS, DEFAULT_TRACE_RETENTION_DAYS)
        ),
        max_interactions=int(
            options.get(CONF_TRACE_MAX_INTERACTIONS, DEFAULT_TRACE_MAX_INTERACTIONS)
        ),
        store_utterances=bool(
            options.get(CONF_TRACE_STORE_UTTERANCES, DEFAULT_TRACE_STORE_UTTERANCES)
        ),
    )
    await traces.async_load()
    traces.async_prune()

    try:
        vad = await async_setup_vad_sensitivity(hass)
    except Exception:
        await engine.async_shutdown()
        raise

    from .ducking import async_release_ducking, async_setup_ducking

    await async_setup_ducking(
        hass, float(options.get(CONF_DUCK_VOLUME, DEFAULT_DUCK_VOLUME))
    )
    entry.async_on_unload(async_release_ducking(hass))

    entry.runtime_data = SaySoRuntimeData(
        engine=engine,
        client=client,
        model=engine.model_name,
        llm_api=options.get(CONF_LLM_HASS_API, LLM_API_ASSIST),
        system_prompt=options.get(CONF_PROMPT, DEFAULT_SYSTEM_PROMPT),
        temperature=options.get(CONF_TEMPERATURE, DEFAULT_TEMPERATURE),
        max_output_tokens=int(
            options.get(CONF_MAX_OUTPUT_TOKENS, DEFAULT_MAX_OUTPUT_TOKENS)
        ),
        max_tool_iterations=int(
            options.get(CONF_MAX_TOOL_ITERATIONS, DEFAULT_MAX_TOOL_ITERATIONS)
        ),
        traces=traces,
        tracer=TraceRecorder(hass, traces),
        vad=vad,
    )

    _async_register_trace_services(hass)

    if PLATFORMS:
        try:
            await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
        except Exception:
            await engine.async_shutdown()
            raise

        from .conversation import async_preload_for_satellites

        async_preload_for_satellites(hass, entry)
    return True


async def async_unload_entry(hass: HomeAssistant, entry: SaySoConfigEntry) -> bool:
    if PLATFORMS:
        if not await hass.config_entries.async_unload_platforms(entry, PLATFORMS):
            return False
    if entry.runtime_data is not None:
        entry.runtime_data.tracer.async_shutdown()
        await entry.runtime_data.engine.async_shutdown()
        if entry.runtime_data.vad is not None:
            await async_teardown_vad_sensitivity(hass, entry.runtime_data.vad)
    entry.runtime_data = None
    return True
