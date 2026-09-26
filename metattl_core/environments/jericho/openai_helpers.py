import time
from typing import Mapping
import openai
import json
from openai import OpenAI
import tiktoken
import os
from dotenv import load_dotenv

load_dotenv()
encoding = tiktoken.get_encoding("cl100k_base")
CLIENT = None

def init_global_client(base_url: str, api_key: str = "EMPTY"):
    """
    """
    global CLIENT
    

    if CLIENT is None:
        print(f"Initializing Global OpenAI Client with Base URL: {base_url}")
        CLIENT = OpenAI(
            api_key = api_key,
            base_url = base_url,
            # Per-request (httpx) timeout. Keep enough room for reasoning-model
            # generations without letting one stalled provider request hold an
            # entire parallel evaluation batch for ten minutes. Env-overridable.
            timeout=float(os.environ.get("OPENAI_CLIENT_TIMEOUT", "200")),
        )
    else:
        pass
        # print("⚠️ Global Client already initialized, skipping.")

#http://localhost:30004/v1"
#https://openrouter.ai/api/v1

import time
import openai
from colorama import Fore, Style
from typing import Callable, Mapping, List, Dict, Optional
import re
import json

class TokenLimitExceededError(Exception):
    """Raised when the context length exceeds the model's token limit"""
    pass


def serialize_request_one_line(model: str, messages=None, request_kwargs=None) -> str:
    """Serialise the outgoing request to a SINGLE physical line.

    json.dumps escapes embedded newlines as ``\\n``, so however long the prompt is
    the whole request stays on one line and survives grep/awk intact.
    """
    payload = {"model": model, "messages": messages}
    if request_kwargs:
        payload.update({k: v for k, v in request_kwargs.items() if k != "messages"})
    try:
        return json.dumps(payload, ensure_ascii=False, default=str)
    except Exception as e:  # never let logging kill the call
        return f"<unserializable request: {type(e).__name__}: {e}>"


def describe_content_filter(
    response,
    model: str,
    call_context: str = "LLM",
    messages=None,
    request_kwargs=None,
):
    """Classify a ``content_filter`` completion.

    Returns ``None`` when the completion was not filtered, otherwise a diagnostic
    marking it as blocked. Any ``content_filter`` finish reason is retried: a
    provider may attach superficially non-empty refusal text instead of usable
    model output.

    ``full_line`` carries the whole outgoing request on one line; ``short_msg`` is
    the same diagnostic without the request blob, for use as an exception message
    so the huge line is not printed twice.
    """
    choices = getattr(response, "choices", None) or []
    if not choices:
        return None
    choice = choices[0]
    finish_reason = getattr(choice, "finish_reason", None)
    if str(finish_reason).lower() != "content_filter":
        return None

    message = getattr(choice, "message", None)
    content = getattr(message, "content", None) if message is not None else None
    reasoning = (
        getattr(message, "reasoning", None)
        or getattr(message, "reasoning_content", None)
        if message is not None else None
    )
    refusal = getattr(message, "refusal", None) if message is not None else None

    blocked = True
    tag = "CONTENT_FILTER_BLOCKED"

    short_msg = (
        f"{tag} | caller={call_context} | model={model} | "
        f"finish_reason=content_filter | content_chars={len(content or '')} | "
        f"reasoning_chars={len(reasoning or '')} | refusal={refusal!r}"
    )
    full_line = (
        f"{short_msg} | request="
        f"{serialize_request_one_line(model, messages, request_kwargs)}"
    )
    return blocked, full_line, short_msg


def _fix_json_control_characters(json_text: str) -> str:
    """Fix unescaped control characters in JSON string values."""
    result = []
    i = 0
    in_string = False
    string_char = None
    escaped = False

    while i < len(json_text):
        char = json_text[i]
        if escaped:
            result.append(char)
            escaped = False
            i += 1
            continue
        if char == '\\':
            result.append(char)
            escaped = True
            i += 1
            continue
        if not in_string:
            if char in ('"', "'"):
                in_string = True
                string_char = char
            result.append(char)
            i += 1
            continue
        if char == string_char:
            in_string = False
            string_char = None
            result.append(char)
            i += 1
            continue
        if char == '\n':
            result.append('\\n')
        elif char == '\r':
            result.append('\\r')
        elif char == '\t':
            result.append('\\t')
        elif char == '\b':
            result.append('\\b')
        elif char == '\f':
            result.append('\\f')
        else:
            result.append(char)
        i += 1
    return ''.join(result)

def extract_json_from_response(response_text: str) -> dict:
    if not response_text:
        return {}

    def try_parse(text: str, fix_control_chars: bool = False) -> dict:
        if fix_control_chars:
            text = _fix_json_control_characters(text)
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            if not fix_control_chars and 'control character' in str(e).lower():
                return None
            return None

    result = try_parse(response_text, fix_control_chars=False)
    if result is not None and isinstance(result, dict): return result
    result = try_parse(response_text, fix_control_chars=True)
    if result is not None and isinstance(result, dict): return result

    json_match = re.search(r'```json\s*\n(.*?)\n```', response_text, re.DOTALL)
    if json_match:
        extracted = json_match.group(1)
        result = try_parse(extracted, fix_control_chars=False) or try_parse(extracted, fix_control_chars=True)
        if result is not None and isinstance(result, dict): return result

    json_match = re.search(r'```\s*\n(.*?)\n```', response_text, re.DOTALL)
    if json_match:
        extracted = json_match.group(1)
        result = try_parse(extracted, fix_control_chars=False) or try_parse(extracted, fix_control_chars=True)
        if result is not None and isinstance(result, dict): return result

    json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
    if json_match:
        extracted = json_match.group(0)
        result = try_parse(extracted, fix_control_chars=False) or try_parse(extracted, fix_control_chars=True)
        if result is not None and isinstance(result, dict): return result

    print(f"Warning: Could not extract JSON from response: {response_text[:200]}...")
    return {}

def chat_completion_with_retries(
    model: str,
    messages: Optional[List[Dict[str, str]]] = None,
    sys_prompt: Optional[str] = None,
    prompt: Optional[str] = None,
    image_content=None,
    max_retries: int = 5,
    retry_interval_sec: int = 5,
    top_logprobs: int = 0,
    response_format=None,
    client=None,
    reasoning_effort: Optional[str] = None,
    content_parser: Optional[Callable[[str], str]] = None,
    call_context: str = "LLM",
    **kwargs,
) -> Mapping:
    global CLIENT
    # `client` lets a caller route this single call to a dedicated endpoint
    # (e.g. a locally-served meta model on vLLM) while the global CLIENT keeps
    # serving everyone else (e.g. the actor on OpenRouter). Falls back to CLIENT.
    active_client = client if client is not None else CLIENT
    if active_client is None:
        raise RuntimeError("OpenAI CLIENT is not initialized! Please call 'init_global_client' in your main script first.")

    if messages is None:
        if image_content:
            if isinstance(image_content, list):
                user_content = [{"type": "text", "text": prompt}] + image_content
            else:
                user_content = [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_content}", "detail": "high"}}
                ]
        else:
            user_content = prompt

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_content},
        ]
        
    # Inject logprobs and response_format into kwargs
    if top_logprobs > 0:
        kwargs["logprobs"] = True
        kwargs["top_logprobs"] = top_logprobs
    if response_format:
        kwargs["response_format"] = response_format
    # Leave the field out entirely unless the caller explicitly specifies it.
    # This keeps non-reasoning models/providers on their native defaults.
    if reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort

    # Pin OpenAI models to Azure on OpenRouter. The OpenAI provider has blocked
    # this account (policy violation), but Azure serves the same gpt-5 weights.
    # Force Azure with no fallback so a busy-Azure moment can't spill over to the
    # blocked OpenAI provider. Only affects openai/* models; gemini/claude unchanged.
    if isinstance(model, str) and model.startswith("openai/"):
        eb = dict(kwargs.get("extra_body") or {})
        eb.setdefault("provider", {"order": ["azure"], "allow_fallbacks": False})
        kwargs["extra_body"] = eb

    for n_attempts_remaining in range(max_retries, 0, -1):
        try:
            res = active_client.chat.completions.create(model=model, messages=messages, **kwargs)
            
            has_choices = res and getattr(res, 'choices', None) and len(res.choices) > 0
            has_message = has_choices and res.choices[0].message
            if not has_message:
                raise openai.APIError("Invalid or empty response received (empty choices or no message)", request=None, body=None)

            filter_verdict = describe_content_filter(
                res, model, call_context, messages=messages, request_kwargs=kwargs
            )
            if filter_verdict is not None:
                blocked, full_line, short_msg = filter_verdict
                print(full_line, flush=True)
                raise openai.APIError(short_msg, request=None, body=None)
            
            content = res.choices[0].message.content
            reasoning = getattr(res.choices[0].message, 'reasoning', None)
            
            if not content and reasoning:
                raise openai.APIError(f"TRUNCATED_REASONING: Model returned reasoning but empty content. Finish reason: {res.choices[0].finish_reason}", request=None, body=None)
            elif not content:
                raise openai.APIError("Invalid or empty response received (empty content without reasoning)", request=None, body=None)
            elif content_parser is not None and not str(content_parser(content) or "").strip():
                raise openai.APIError(
                    "Model returned non-empty content, but its parsed content was empty. "
                    f"finish_reason={res.choices[0].finish_reason!r}, raw={content[:2000]!r}",
                    request=None,
                    body=None,
                )

            return res

        except openai.BadRequestError as e:
            error_message = str(e)
            if "maximum context length" in error_message.lower() or "reduce the length" in error_message.lower():
                print(f"\n{'='*80}\nERROR: Context length exceeded!\nError: {error_message}\n{'='*80}\n")
                raise TokenLimitExceededError(f"Context length exceeded: {error_message}") from e
            else:
                print(e)
                print(f"Hit openai.error exception. Waiting {retry_interval_sec} seconds for retry... ({n_attempts_remaining - 1} attempts remaining)", flush=True)
                time.sleep(retry_interval_sec)
        except (
            openai.RateLimitError,
            openai.APIError,
            openai.OpenAIError,
            json.JSONDecodeError,
            ConnectionError,
        ) as e:
            print(e)
            print(f"Hit exception when calling model {model}. Waiting {retry_interval_sec} seconds for retry... ({n_attempts_remaining - 1} attempts remaining)", flush=True)
            time.sleep(retry_interval_sec)
    return {}

def truncate_text(text, max_tokens):
    tokens = encoding.encode(text)
    if len(tokens) > max_tokens:
        print(f"WARNING: Maximum token length exceeded ({len(tokens)} > {max_tokens})")
        tokens = tokens[:max_tokens]
        text = encoding.decode(tokens)
    return text
