"""Shared LLM/API configuration for the tau2 harness.

Two LLM client paths coexist in this project:

* the **meta-agent** (teacher) uses ``metattl_core.environments.jericho.openai_helpers``
  with a global OpenAI client pointed at an OpenRouter-style ``base_url``; and
* the **tau2 actor + user-simulator** use tau2's native ``litellm`` calls.

Both are driven from the same ``api_config`` (``base_url`` + ``api_key``). For
litellm we route through the OpenAI-compatible provider so model names are bare
OpenRouter ids (e.g. ``"google/gemini-2.5-flash"``), matching the meta-agent and
the rest of the codebase.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

try:
    from dotenv import dotenv_values
except Exception:  # pragma: no cover
    dotenv_values = None  # type: ignore

# Optional project-local fallback when the key is not already exported.
_PROJECT_ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
_OPENROUTER_BASE_URL = os.environ.get(
    "OPENAI_API_BASE", "https://openrouter.ai/api/v1"
)


def load_openrouter_key() -> Optional[str]:
    """Return the API key from the environment or a project-local ``.env``."""
    key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not key and dotenv_values is not None and _PROJECT_ENV_PATH.exists():
        values = dotenv_values(str(_PROJECT_ENV_PATH))
        key = values.get("OPENROUTER_API_KEY") or values.get("OPENAI_API_KEY")
        if key:
            os.environ["OPENROUTER_API_KEY"] = key
    return key


def default_api_config() -> dict:
    return {"base_url": _OPENROUTER_BASE_URL, "api_key": load_openrouter_key() or ""}


DEFAULT_API_CONFIG = default_api_config()


_INTERNAL_LLM_CONFIGURED = {"done": False}


def configure_tau2_internal_llms(api_base: Optional[str], api_key: Optional[str],
                                 nl_model: str = "openai/gpt-5") -> None:
    """Make tau2's INTERNAL LLM calls authenticate via OpenRouter.

    Our actor/user calls pass api_base/api_key explicitly, but tau2's evaluator
    NL-assertion judge calls ``generate(model=DEFAULT_LLM_NL_ASSERTIONS,
    **DEFAULT_LLM_NL_ASSERTIONS_ARGS)`` with no credentials, which raises an
    AuthenticationError (and ~98% of retail tasks have NL_ASSERTION in their
    reward_basis). We (1) set OPENAI_* env as a catch-all so any bare
    openai-provider call routes to OpenRouter, and (2) repoint the NL-assertion
    judge at a valid OpenRouter model with our creds. Idempotent per process.
    """
    if _INTERNAL_LLM_CONFIGURED["done"]:
        return
    if api_key:
        os.environ.setdefault("OPENAI_API_KEY", api_key)
    if api_base:
        os.environ.setdefault("OPENAI_BASE_URL", api_base)
    try:
        from tau2.evaluator import evaluator_nl_assertions as _nl

        nl_args = {
            "temperature": 0.0,
            "api_base": api_base,
            "api_key": api_key,
            "custom_llm_provider": "openai",
        }
        # Match the Jericho helper's OpenRouter routing: this account is blocked
        # by the OpenAI provider, so OpenAI-family judges must use Azure only.
        # Disabling fallbacks prevents OpenRouter from silently routing back to
        # the blocked provider when Azure is busy.
        if isinstance(nl_model, str) and nl_model.startswith("openai/"):
            nl_args["extra_body"] = {
                "provider": {
                    "order": ["azure"],
                    "allow_fallbacks": False,
                }
            }

        _nl.DEFAULT_LLM_NL_ASSERTIONS = nl_model
        _nl.DEFAULT_LLM_NL_ASSERTIONS_ARGS = nl_args
        route = "azure-only" if nl_model.startswith("openai/") else "default"
        print(
            f"Tau2 NL-assertion judge model: {nl_model} (provider={route})",
            flush=True,
        )
    except Exception:
        pass
    _INTERNAL_LLM_CONFIGURED["done"] = True


def quiet_tau2_logging(level: str = "ERROR") -> None:
    """Silence tau2/litellm's very chatty per-turn DEBUG/INFO logging.

    Safe to call repeatedly (e.g. once per worker process).
    """
    try:
        import sys

        from loguru import logger

        # Drop litellm's benign "model isn't mapped yet" cost-tracking errors,
        # which fire once per LLM call when using a custom OpenAI-compatible
        # provider whose model name isn't in litellm's price table.
        def _drop_cost_noise(record):
            return "isn't mapped yet" not in record["message"]

        logger.remove()
        logger.add(sys.stderr, level=level, filter=_drop_cost_noise)
    except Exception:
        pass
    try:
        import litellm

        litellm.suppress_debug_info = True
        litellm.set_verbose = False
    except Exception:
        pass
