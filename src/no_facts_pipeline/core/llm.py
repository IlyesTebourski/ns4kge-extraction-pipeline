"""
core/llm.py

One LLM call per (article, stream), for three kinds of backends:
- "anthropic":          Claude models, official Anthropic SDK (streaming);
- "openai":             OpenAI models, official OpenAI SDK;
- "openai-compatible":  open-weight models behind an OpenAI-compatible server
                        (vLLM, Ollama, TGI, OpenRouter...).

Every call returns the metadata the run log needs (model id returned by the
API, finish reason, token usage, latency, the parameters actually sent).
Sampling parameters are sent only when set: current Claude models reject
temperature/top_p (sampling is controlled by the provider) and use
output_config.effort instead; the log records exactly what was sent.
"""

import os
import time
from dataclasses import asdict, dataclass, field
from importlib.metadata import version


@dataclass
class ModelConfig:
    name: str                      # short label used in run ids, e.g. "sonnet-5-5"
    provider: str                  # anthropic | openai | openai-compatible
    model: str                     # exact model id requested
    max_tokens: int = 64000
    effort: str | None = "low"     # anthropic: output_config.effort; openai: reasoning_effort
    temperature: float | None = None
    top_p: float | None = None
    seed: int | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    extra: dict = field(default_factory=dict)        # extra top-level SDK parameters
    extra_body: dict = field(default_factory=dict)   # extra JSON fields (e.g. OpenRouter "provider")
    note: str = ""                 # free text: why this configuration (not sent to the API)
    # list price in USD per million tokens {"input": x, "output": y}, used when the API
    # does not return the cost (Anthropic); OpenRouter returns the billed cost itself.
    price_usd_per_mtok: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class LLMError(RuntimeError):
    pass


def _sdk_version(pkg: str) -> str:
    try:
        return version(pkg)
    except Exception:
        return "unknown"


def _call_anthropic(cfg: ModelConfig, content: str) -> dict:
    import anthropic

    key = os.getenv(cfg.api_key_env) if cfg.api_key_env else None
    client = anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()
    params: dict = {"model": cfg.model, "max_tokens": cfg.max_tokens,
                    "messages": [{"role": "user", "content": content}]}
    if cfg.effort:
        params["output_config"] = {"effort": cfg.effort}
    if cfg.temperature is not None or cfg.top_p is not None:
        raise LLMError("current Claude models do not accept temperature/top_p; "
                       "control the model with 'effort' instead")
    params.update(cfg.extra)

    t0 = time.monotonic()
    with client.messages.stream(**params) as stream:
        msg = stream.get_final_message()
    latency = time.monotonic() - t0
    text = "".join(b.text for b in msg.content if b.type == "text")
    sent = {k: v for k, v in params.items() if k != "messages"}
    return {
        "text": text,
        "model_returned": msg.model,
        "finish_reason": msg.stop_reason,
        "refusal_category": getattr(getattr(msg, "stop_details", None), "category", None),
        "input_tokens": msg.usage.input_tokens,
        "output_tokens": msg.usage.output_tokens,
        "latency_s": round(latency, 2),
        "sdk": f"anthropic {_sdk_version('anthropic')}",
        "params_sent": sent,
    }


def _call_openai(cfg: ModelConfig, content: str) -> dict:
    from openai import OpenAI

    key = os.getenv(cfg.api_key_env or "OPENAI_API_KEY")
    # rate limits (429) and server errors are retried with backoff by the SDK
    client = OpenAI(api_key=key, base_url=cfg.base_url, max_retries=6, timeout=1200)
    params: dict = {"model": cfg.model, "messages": [{"role": "user", "content": content}]}
    # OpenAI reasoning models take max_completion_tokens; compatible servers max_tokens.
    if cfg.provider == "openai":
        params["max_completion_tokens"] = cfg.max_tokens
        if cfg.effort:
            params["reasoning_effort"] = cfg.effort
    else:
        params["max_tokens"] = cfg.max_tokens
    for k in ("temperature", "top_p", "seed"):
        v = getattr(cfg, k)
        if v is not None:
            params[k] = v
    params.update(cfg.extra)
    if cfg.extra_body:
        params["extra_body"] = cfg.extra_body

    t0 = time.monotonic()
    resp = client.chat.completions.create(**params)
    latency = time.monotonic() - t0
    if not resp.choices:
        raise LLMError(f"no choices in response: {getattr(resp, 'model_extra', None)}")
    choice = resp.choices[0]
    usage = resp.usage
    details = getattr(usage, "completion_tokens_details", None)
    usage_extra = getattr(usage, "model_extra", None) or {}
    sent = {k: v for k, v in params.items() if k != "messages"}
    return {
        "text": choice.message.content or "",
        "model_returned": resp.model,
        "served_by": (getattr(resp, "model_extra", None) or {}).get("provider"),  # OpenRouter
        "finish_reason": choice.finish_reason,
        "refusal_category": None,
        "input_tokens": getattr(usage, "prompt_tokens", None),
        "output_tokens": getattr(usage, "completion_tokens", None),
        "reasoning_tokens": getattr(details, "reasoning_tokens", None),
        "cost_usd": usage_extra.get("cost"),                                     # OpenRouter
        "latency_s": round(latency, 2),
        "sdk": f"openai {_sdk_version('openai')}",
        "params_sent": sent,
    }


def call(cfg: ModelConfig, prompt: str, document: str) -> dict:
    """Send document then instructions in one user message (as in V1/V2)."""
    content = f"{document}\n\n{prompt}"
    if cfg.provider == "anthropic":
        res = _call_anthropic(cfg, content)
    elif cfg.provider in ("openai", "openai-compatible"):
        if cfg.provider == "openai-compatible" and not cfg.base_url:
            raise LLMError("provider 'openai-compatible' requires base_url")
        res = _call_openai(cfg, content)
    else:
        raise LLMError(f"unknown provider {cfg.provider!r}")
    res["cost_source"] = "api" if res.get("cost_usd") is not None else None
    price = cfg.price_usd_per_mtok
    if res.get("cost_usd") is None and price and res.get("input_tokens") is not None:
        res["cost_usd"] = round((res["input_tokens"] * price["input"]
                                 + (res.get("output_tokens") or 0) * price["output"]) / 1e6, 6)
        res["cost_source"] = "list price"
    return res


# finish reasons meaning the output is complete
COMPLETE = {"end_turn", "stop", "stop_sequence"}
