from collections.abc import Mapping
from typing import Any, NamedTuple

from homeassistant.const import CONF_LLM_HASS_API, CONF_MODEL, CONF_PROMPT

DOMAIN = "sayso"

DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"
DEFAULT_TEMPERATURE = 0
DEFAULT_MAX_OUTPUT_TOKENS = 160
DEFAULT_MAX_TOOL_ITERATIONS = 3
DEFAULT_TIMEOUT = 30

BACKEND_EMBEDDED = "embedded"
BACKEND_EXTERNAL = "external"
CONF_BACKEND = "backend"
DEFAULT_BACKEND = BACKEND_EMBEDDED

CONF_MODEL_PATH = "model_path"
CONF_N_THREADS = "n_threads"
CONF_N_CTX = "n_ctx"

LLAMA_CPP_PACKAGE = "llama-cpp-python"
LLAMA_CPP_VERSION = "0.3.38"
LLAMA_CPP_WHEEL_INDEX = "https://abetlen.github.io/llama-cpp-python/whl/cpu"

CONF_PROMPT_FORMAT = "prompt_format"
PROMPT_FORMAT_SAYSO = "sayso"
PROMPT_FORMAT_COMPACT = "compact"
PROMPT_FORMAT_COMPACT_AREA = "compact_area"
COMPACT_PROMPT_FORMATS = frozenset({PROMPT_FORMAT_COMPACT, PROMPT_FORMAT_COMPACT_AREA})
DEFAULT_PROMPT_FORMAT = PROMPT_FORMAT_COMPACT

LEGACY_DEFAULT_MODEL_FILENAME = "SaySo-LFM-v11-Q4_K_M.gguf"

DEFAULT_MODEL_URL = (
    "https://github.com/mossipcams/SaySo/releases/download/model-v5/"
    "SaySo-LFM-v20-350M-Q4_K_M.gguf"
)
DEFAULT_MODEL_FILENAME = "SaySo-LFM-v20-350M-Q4_K_M.gguf"
DEFAULT_MODEL_SHA256: str | None = (
    "72afbfaf1ac11403d6ebb11e02bcc6425de7286096700763cdc036b5520ee841"
)


class EmbeddedModel(NamedTuple):
    label: str
    url: str
    sha256: str | None
    prompt_format: str


EMBEDDED_MODELS: dict[str, EmbeddedModel] = {
    DEFAULT_MODEL_FILENAME: EmbeddedModel(
        "SaySo LFM v20 350M Q4_K_M (219 MB, default)",
        DEFAULT_MODEL_URL,
        DEFAULT_MODEL_SHA256,
        PROMPT_FORMAT_COMPACT,
    ),
    LEGACY_DEFAULT_MODEL_FILENAME: EmbeddedModel(
        "SaySo LFM v11 Q4_K_M (153 MB, previous)",
        "https://github.com/mossipcams/SaySo/releases/download/model-v4/"
        "SaySo-LFM-v11-Q4_K_M.gguf",
        "728cae4cf693498b9bd8ab128751848e8560ce75a061409703490e09f38fc972",
        PROMPT_FORMAT_SAYSO,
    ),
    "SaySo-LFM-v11-F16.gguf": EmbeddedModel(
        "SaySo LFM v11 F16 (462 MB)",
        "https://github.com/mossipcams/SaySo/releases/download/model-v4/SaySo-LFM-v11-F16.gguf",
        "be029dbd6c60d968f663296bf4897444ea7ecebd87201f1c04b3ecfc160798c8",
        PROMPT_FORMAT_SAYSO,
    ),
    "SaySo-LFM-v7-F16.gguf": EmbeddedModel(
        "SaySo LFM v7 F16 (462 MB, previous)",
        "https://github.com/mossipcams/SaySo/releases/download/model-v3/SaySo-LFM-v7-F16.gguf",
        "773baaff55c8aec89cc3ebe5eb57e3d472ab3208a12a111357c680d38194c1a0",
        PROMPT_FORMAT_SAYSO,
    ),
}


def effective_prompt_format(options: Mapping[str, Any]) -> str:
    model = EMBEDDED_MODELS.get(options.get(CONF_MODEL))
    if model is not None:
        return model.prompt_format
    return options.get(CONF_PROMPT_FORMAT, DEFAULT_PROMPT_FORMAT)


MODEL_STORAGE_SUBDIR = "sayso/models"

DEFAULT_N_CTX = 8192
MAX_DEFAULT_THREADS = 4

CONF_TIMEOUT = "timeout"
CONF_MAX_OUTPUT_TOKENS = "max_output_tokens"
CONF_MAX_TOOL_ITERATIONS = "max_tool_iterations"
CONF_TEMPERATURE = "temperature"
CONF_TRACE_RETENTION_DAYS = "trace_retention_days"
CONF_TRACE_MAX_INTERACTIONS = "trace_max_interactions"
CONF_TRACE_STORE_UTTERANCES = "trace_store_utterances"

DEFAULT_TRACE_RETENTION_DAYS = 30
DEFAULT_TRACE_MAX_INTERACTIONS = 500
MAX_TRACE_INTERACTIONS = 5000
DEFAULT_TRACE_STORE_UTTERANCES = False

DEFAULT_SYSTEM_PROMPT = """You are SaySo, a local Home Assistant voice agent.
Use the available tools for home state queries and actions. Only claim an action succeeded when its tool result confirms success. Use names, areas, and context supplied by Home Assistant. If a request is ambiguous, ask one short question. Keep spoken responses brief. Do not describe tool calls."""

ERROR_MODEL_UNAVAILABLE = "The local model is unavailable."
ERROR_MODEL_NOT_LOADED = "The local model is not loaded."
ERROR_REQUEST_TIMEOUT = "That request took too long."
ERROR_EMPTY_RESPONSE = "I didn't get a response from the local model."
ERROR_ACTION_FAILED = "I couldn't complete that action."
ERROR_NOT_UNDERSTOOD = "Sorry, I didn't understand that."
ERROR_DID_YOU_MEAN = "Did you mean the {name}?"
ERROR_CHOOSE = "The {first} or the {second}?"
ERROR_AREA_HAS_NO_DOMAIN = "The {area} has no {domains} available."
ERROR_NO_TIMERS = "There are no timers running."
ERROR_NAME_NOT_FOUND = "I couldn't find {name}."
ERROR_MEDIA_NOT_PLAYING = "The {name} isn't playing."
ERROR_MEDIA_NOT_PAUSED = "The {name} isn't paused."
ERROR_TOOL_ITERATION_LIMIT = "I couldn't complete that action."
ERROR_CANCELLED = "Okay."
ABSENT_DEVICE_DENIAL = "I can't find that device. It may not be exposed to me."
HELD_CALL_TTL = 300
RETRY_WINDOW_TTL = 17.0
DID_NOT_GET_THAT_REPLIES = frozenset(
    {
        "Sorry, I didn't catch that.",
        "Sorry, I didn't understand that.",
    }
)
HA_MATCH_FAILED_ERROR = "MatchFailedError"
DOMAIN_PLURALS = {
    "light": "lights",
    "fan": "fans",
    "switch": "switches",
    "media_player": "media players",
    "cover": "covers",
    "climate": "thermostats",
    "lock": "locks",
    "vacuum": "vacuums",
    "humidifier": "humidifiers",
}


CHAT_COMPLETIONS_PATH = "/chat/completions"
MODELS_PATH = "/models"

CONF_DUCK_VOLUME = "duck_volume"
DEFAULT_DUCK_VOLUME = 0.02
DUCK_TIMEOUT = 30

OPTION_KEYS = (
    CONF_MODEL,
    CONF_MODEL_PATH,
    CONF_N_THREADS,
    CONF_N_CTX,
    CONF_TIMEOUT,
    CONF_LLM_HASS_API,
    CONF_PROMPT,
    CONF_TEMPERATURE,
    CONF_MAX_OUTPUT_TOKENS,
    CONF_MAX_TOOL_ITERATIONS,
    CONF_TRACE_RETENTION_DAYS,
    CONF_TRACE_MAX_INTERACTIONS,
    CONF_TRACE_STORE_UTTERANCES,
    CONF_DUCK_VOLUME,
)

SERVICE_GET_TRACE = "get_trace"
SERVICE_LIST_TRACES = "list_traces"

VAD_SENSITIVITY_DEFAULT = "default"
VAD_SENSITIVITY_OPTIONS = ["default", "relaxed", "aggressive"]
VAD_SENSITIVITY_UNIQUE_ID = "sayso_vad_sensitivity"
