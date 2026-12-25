"""OpenAI-compatible HTTP proxy implementing fast, deep, and verified (2+1) modes."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import time
from typing import Any
import urllib.error
import urllib.request

from .comparators import VALID_COMPARATORS, ExtractedAnswer, extract_answer
from .config import ModeParams, ProxyConfig, parse_model_and_mode


@dataclass(frozen=True)
class DrawResult:
    """Outcome of a single upstream completion call."""

    payload: dict[str, Any]
    extracted: ExtractedAnswer
    elapsed_seconds: float
    seed: int | None
    finish_reason: str | None
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int | None


class UpstreamError(RuntimeError):
    """Error returned by the upstream OpenAI-compatible server."""

    def __init__(self, status: int, body: bytes, content_type: str = "application/json") -> None:
        super().__init__(f"Upstream HTTP {status}")
        self.status = status
        self.body = body
        self.content_type = content_type


def _apply_mode_params(
    body: dict[str, Any],
    base_model: str,
    params: ModeParams,
    *,
    force_non_stream: bool = False,
    seed: int | None = None,
) -> dict[str, Any]:
    """Return a clean upstream request payload with proxy-only keys removed."""
    out = {
        k: v
        for k, v in body.items()
        if k
        not in (
            "thinking_level",
            "verified_comparator",
            "verified_abstain_policy",
            "verified_prose_policy",
        )
    }
    out["model"] = base_model
    if force_non_stream:
        out["stream"] = False
        out.pop("stream_options", None)

    if params.extra_body:
        for k, v in params.extra_body.items():
            if k not in out:
                out[k] = v

    if params.temperature is not None and "temperature" not in body:
        out["temperature"] = params.temperature
    if params.top_p is not None and "top_p" not in body:
        out["top_p"] = params.top_p
    if params.max_tokens is not None and "max_tokens" not in body and "max_completion_tokens" not in body:
        out["max_tokens"] = params.max_tokens
    if params.reasoning_effort is not None and "reasoning_effort" not in body:
        out["reasoning_effort"] = params.reasoning_effort

    if params.clear_thinking_budget:
        if "thinking_budget" in out and out["thinking_budget"]:
            out["thinking_budget"] = 0
    elif params.thinking_budget is not None and "thinking_budget" not in body:
        out["thinking_budget"] = params.thinking_budget

    if seed is not None:
        out["seed"] = seed

    return out


def _upstream_headers(config: ProxyConfig, incoming_auth: str | None) -> dict[str, str]:
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"
    elif incoming_auth:
        headers["Authorization"] = incoming_auth
    return headers


def _post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: float,
) -> dict[str, Any]:
    raw = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=raw, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
            return json.loads(data.decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read()
        ctype = exc.headers.get("Content-Type", "application/json")
        raise UpstreamError(exc.code, err_body, ctype) from exc


def _get_json(url: str, headers: dict[str, str], timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read()
        ctype = exc.headers.get("Content-Type", "application/json")
        raise UpstreamError(exc.code, err_body, ctype) from exc


def _extract_cached_tokens(usage: dict[str, Any]) -> int | None:
    """Extract cached prompt token count if reported by the upstream server."""
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict):
        val = details.get("cached_tokens")
        if isinstance(val, int) and not isinstance(val, bool):
            return val
    for key in ("cached_tokens", "prompt_cache_hit_tokens"):
        val = usage.get(key)
        if isinstance(val, int) and not isinstance(val, bool):
            return val
    return None


def _cache_hit_rate(cached_tokens: int | None, prompt_tokens: int) -> float | None:
    if cached_tokens is None or prompt_tokens <= 0:
        return None
    return round(cached_tokens / prompt_tokens, 4)


def _extract_choice_info(
    payload: dict[str, Any],
) -> tuple[str | None, str | None, int, int, int | None]:
    choices = payload.get("choices") or []
    first = choices[0] if choices else {}
    msg = first.get("message") or {}
    content = msg.get("content")
    finish_reason = first.get("finish_reason")
    usage = payload.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    comp_tokens = int(usage.get("completion_tokens") or 0)
    cached_tokens = _extract_cached_tokens(usage)
    return content, finish_reason, prompt_tokens, comp_tokens, cached_tokens


def _run_single_draw(
    url: str,
    body: dict[str, Any],
    base_model: str,
    params: ModeParams,
    headers: dict[str, str],
    timeout: float,
    comparator: str,
    seed: int | None,
) -> DrawResult:
    req_body = _apply_mode_params(body, base_model, params, force_non_stream=True, seed=seed)
    t0 = time.monotonic()
    payload = _post_json(url, req_body, headers, timeout)
    elapsed = time.monotonic() - t0
    content, finish_reason, prompt_tokens, comp_tokens, cached_tokens = _extract_choice_info(payload)
    extracted = extract_answer(content, finish_reason, comparator=comparator)
    return DrawResult(
        payload=payload,
        extracted=extracted,
        elapsed_seconds=elapsed,
        seed=seed,
        finish_reason=finish_reason,
        prompt_tokens=prompt_tokens,
        completion_tokens=comp_tokens,
        cached_tokens=cached_tokens,
    )


def run_verified_completion(
    config: ProxyConfig,
    body: dict[str, Any],
    base_model: str,
    incoming_auth: str | None = None,
) -> tuple[int, dict[str, Any], str]:
    """Execute 2 parallel deep draws + conditional 3rd tie-breaker (2-of-3).

    Returns (http_status, response_json, verification_status).
    """
    profile = config.profile_for(base_model)
    comparator = str(
        body.get("verified_comparator")
        or (profile.comparator if profile else config.comparator)
    ).lower()
    if comparator not in VALID_COMPARATORS:
        raise ValueError(f"Invalid verified_comparator: {comparator!r}")
    abstain_policy = str(
        body.get("verified_abstain_policy")
        or (profile.abstain_policy if profile else config.abstain_policy)
    )
    prose_policy = str(
        body.get("verified_prose_policy")
        or (profile.prose_policy if profile else config.prose_policy)
    )

    params = config.mode_params_for(base_model, "verified")
    # Verified mode requires non-zero sampling temperature so draws are independent.
    if params.temperature == 0 or params.temperature == 0.0:
        params = ModeParams(
            temperature=0.6,
            top_p=params.top_p,
            max_tokens=params.max_tokens,
            reasoning_effort=params.reasoning_effort,
            thinking_budget=params.thinking_budget,
            clear_thinking_budget=params.clear_thinking_budget,
            extra_body=params.extra_body,
        )

    url = f"{config.normalized_upstream()}/chat/completions"
    headers = _upstream_headers(config, incoming_auth)

    base_seed = body.get("seed")
    seed1 = int(base_seed) if isinstance(base_seed, int) else None
    seed2 = seed1 + 1 if seed1 is not None else None
    seed3 = seed1 + 2 if seed1 is not None else None

    t_start = time.monotonic()
    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(
            _run_single_draw, url, body, base_model, params, headers, config.timeout_seconds, comparator, seed1
        )
        f2 = pool.submit(
            _run_single_draw, url, body, base_model, params, headers, config.timeout_seconds, comparator, seed2
        )
        d1 = f1.result()
        d2 = f2.result()

    draws: list[DrawResult] = [d1, d2]
    chosen: DrawResult = d1
    status: str

    if d1.extracted.canonical is not None and d1.extracted.canonical == d2.extracted.canonical:
        status = "agreed_2of2"
        chosen = d1
    elif (
        comparator == "auto"
        and d1.extracted.kind == "prose"
        and d2.extracted.kind == "prose"
        and prose_policy == "downgrade"
    ):
        status = "downgraded_prose"
        chosen = d1
    elif d1.extracted.canonical is not None or d2.extracted.canonical is not None:
        d3 = _run_single_draw(
            url, body, base_model, params, headers, config.timeout_seconds, comparator, seed3
        )
        draws.append(d3)
        if d3.extracted.canonical is not None and d3.extracted.canonical == d1.extracted.canonical:
            status = "agreed_2of3"
            chosen = d1
        elif d3.extracted.canonical is not None and d3.extracted.canonical == d2.extracted.canonical:
            status = "agreed_2of3"
            chosen = d2
        else:
            status = "abstained"
            chosen = d1 if d1.extracted.canonical is not None else (d2 if d2.extracted.canonical is not None else d3)
    else:
        status = "abstained"
        chosen = d1

    wall_seconds = round(time.monotonic() - t_start, 3)
    total_prompt_tokens = sum(d.prompt_tokens for d in draws)
    total_completion_tokens = sum(d.completion_tokens for d in draws)
    cached_values = [d.cached_tokens for d in draws if d.cached_tokens is not None]
    total_cached_tokens: int | None = sum(cached_values) if cached_values else None
    cache_hit_rate = _cache_hit_rate(total_cached_tokens, total_prompt_tokens)
    first_prompt_tokens = int((chosen.payload.get("usage") or {}).get("prompt_tokens") or 0)

    response = json.loads(json.dumps(chosen.payload))
    response["usage"] = {
        **(response.get("usage") or {}),
        "prompt_tokens": first_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "total_tokens": first_prompt_tokens + total_completion_tokens,
    }
    response["verified_thinking"] = {
        "mode": "verified",
        "status": status,
        "comparator": comparator,
        "matched_kind": chosen.extracted.kind,
        "matched_answer": chosen.extracted.canonical if status.startswith("agreed") else None,
        "draws": len(draws),
        "wall_seconds": wall_seconds,
        "total_prompt_tokens": total_prompt_tokens,
        "total_cached_tokens": total_cached_tokens,
        "cache_hit_rate": cache_hit_rate,
        "total_completion_tokens": total_completion_tokens,
        "draw_summaries": [
            {
                "draw": idx + 1,
                "finish_reason": d.finish_reason,
                "kind": d.extracted.kind,
                "canonical": d.extracted.canonical,
                "prompt_tokens": d.prompt_tokens,
                "cached_tokens": d.cached_tokens,
                "completion_tokens": d.completion_tokens,
                "elapsed_seconds": round(d.elapsed_seconds, 3),
            }
            for idx, d in enumerate(draws)
        ],
    }

    http_status = 200
    if status == "abstained":
        if abstain_policy == "empty":
            if response.get("choices"):
                response["choices"][0]["message"]["content"] = ""
                response["choices"][0]["finish_reason"] = "abstained"
        elif abstain_policy == "http_422":
            http_status = 422

    return http_status, response, status


def _synthesize_sse(response: dict[str, Any]) -> bytes:
    """Wrap a verified non-stream response as a clean OpenAI SSE stream."""
    choice = (response.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    chunk_base = {
        "id": response.get("id", "chatcmpl-verified"),
        "object": "chat.completion.chunk",
        "created": response.get("created", int(time.time())),
        "model": response.get("model", ""),
    }
    events: list[str] = []
    if msg.get("reasoning_content"):
        events.append(
            "data: "
            + json.dumps(
                {
                    **chunk_base,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "reasoning_content": msg["reasoning_content"]},
                            "finish_reason": None,
                        }
                    ],
                }
            )
            + "\n\n"
        )
    events.append(
        "data: "
        + json.dumps(
            {
                **chunk_base,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": msg.get("content", "")},
                        "finish_reason": None,
                    }
                ],
            }
        )
        + "\n\n"
    )
    events.append(
        "data: "
        + json.dumps(
            {
                **chunk_base,
                "choices": [{"index": 0, "delta": {}, "finish_reason": choice.get("finish_reason", "stop")}],
                "usage": response.get("usage"),
                "verified_thinking": response.get("verified_thinking"),
            }
        )
        + "\n\n"
    )
    events.append("data: [DONE]\n\n")
    return "".join(events).encode("utf-8")


def expand_models_list(config: ProxyConfig, upstream_payload: dict[str, Any]) -> dict[str, Any]:
    """Advertise `:fast`, `:deep`, and `:verified` aliases alongside each upstream model."""
    out_models: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in upstream_payload.get("data") or []:
        model_id = str(item.get("id") or "")
        if not model_id:
            continue
        if model_id not in seen:
            out_models.append(item)
            seen.add(model_id)
        for mode in config.supported_modes_for(model_id, item):
            alias = f"{model_id}:{mode}"
            if alias in seen:
                continue
            seen.add(alias)
            out_models.append(
                {
                    **item,
                    "id": alias,
                    "parent": model_id,
                    "verified_thinking_mode": mode,
                }
            )
    return {"object": "list", "data": out_models}


class VerifiedThinkingServer(ThreadingHTTPServer):
    """Threaded HTTP server carrying the immutable ProxyConfig."""

    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], config: ProxyConfig) -> None:
        self.config = config
        super().__init__(server_address, VerifiedThinkingHandler)


class VerifiedThinkingHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
        # Avoid leaking prompts or auth headers; emit concise request lines only.
        return

    def _send_bytes(
        self,
        status: int,
        data: bytes,
        content_type: str = "application/json",
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _send_json(
        self,
        status: int,
        payload: dict[str, Any],
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self._send_bytes(status, json.dumps(payload).encode("utf-8"), "application/json", extra_headers)

    def do_GET(self) -> None:  # noqa: N802
        config: ProxyConfig = self.server.config  # type: ignore[attr-defined]
        if self.path in ("/healthz", "/health"):
            self._send_json(200, {"status": "ok", "upstream": config.normalized_upstream()})
            return
        if self.path == "/v1/models":
            headers = _upstream_headers(config, self.headers.get("Authorization"))
            try:
                upstream = _get_json(f"{config.normalized_upstream()}/models", headers, timeout=15.0)
            except UpstreamError as exc:
                self._send_bytes(exc.status, exc.body, exc.content_type)
                return
            except Exception as exc:  # noqa: BLE001
                self._send_json(502, {"error": {"message": f"Upstream unreachable: {exc}", "type": "bad_gateway"}})
                return
            self._send_json(200, expand_models_list(config, upstream))
            return
        self._send_json(404, {"error": {"message": f"Not found: {self.path}", "type": "not_found"}})

    def do_POST(self) -> None:  # noqa: N802
        config: ProxyConfig = self.server.config  # type: ignore[attr-defined]
        if self.path != "/v1/chat/completions":
            self._send_json(404, {"error": {"message": f"Not found: {self.path}", "type": "not_found"}})
            return

        length_hdr = self.headers.get("Content-Length")
        if not length_hdr:
            self._send_json(411, {"error": {"message": "Content-Length required", "type": "invalid_request_error"}})
            return
        length = int(length_hdr)
        if length > config.max_body_bytes:
            self._send_json(413, {"error": {"message": "Request body too large", "type": "invalid_request_error"}})
            return

        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            self._send_json(400, {"error": {"message": f"Invalid JSON: {exc}", "type": "invalid_request_error"}})
            return
        if not isinstance(body, dict) or not body.get("model"):
            self._send_json(400, {"error": {"message": "Field 'model' is required", "type": "invalid_request_error"}})
            return

        try:
            base_model, mode = parse_model_and_mode(
                str(body["model"]),
                thinking_level=body.get("thinking_level"),
                default_mode=config.default_mode,
            )
        except ValueError as exc:
            self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
            return

        supported = config.supported_modes_for(base_model)
        if mode not in supported:
            self._send_json(
                400,
                {
                    "error": {
                        "message": f"Mode {mode!r} not enabled for model {base_model!r}; supported: {', '.join(supported)}",
                        "type": "invalid_request_error",
                    }
                },
            )
            return

        incoming_auth = self.headers.get("Authorization")
        if mode == "verified":
            try:
                status, response, vstatus = run_verified_completion(config, body, base_model, incoming_auth)
            except ValueError as exc:
                self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                return
            except UpstreamError as exc:
                self._send_bytes(exc.status, exc.body, exc.content_type)
                return
            except Exception as exc:  # noqa: BLE001
                self._send_json(502, {"error": {"message": f"Upstream error: {exc}", "type": "bad_gateway"}})
                return

            extra_headers = {
                "X-Verified-Thinking-Mode": "verified",
                "X-Verified-Thinking-Status": vstatus,
            }
            total_cached = (response.get("verified_thinking") or {}).get("total_cached_tokens")
            if total_cached is not None:
                extra_headers["X-Verified-Thinking-Cached-Tokens"] = str(total_cached)
            if body.get("stream") and status == 200:
                self._send_bytes(200, _synthesize_sse(response), "text/event-stream", extra_headers)
            else:
                self._send_json(status, response, extra_headers)
            return

        # Single-pass fast or deep mode: forward directly (preserving streaming when requested).
        params = config.mode_params_for(base_model, mode)
        req_body = _apply_mode_params(body, base_model, params, force_non_stream=False)
        headers = _upstream_headers(config, incoming_auth)
        url = f"{config.normalized_upstream()}/chat/completions"
        req = urllib.request.Request(
            url,
            data=json.dumps(req_body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=config.timeout_seconds) as resp:
                ctype = resp.headers.get("Content-Type", "application/json")
                if body.get("stream"):
                    self.send_response(resp.status)
                    self.send_header("Content-Type", ctype)
                    self.send_header("X-Verified-Thinking-Mode", mode)
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    while True:
                        chunk = resp.read(4096)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    self.close_connection = True
                    return
                raw_resp = resp.read()
                try:
                    parsed = json.loads(raw_resp.decode("utf-8"))
                    if isinstance(parsed, dict):
                        usage = parsed.get("usage") or {}
                        prompt_tokens = int(usage.get("prompt_tokens") or 0)
                        cached_tokens = _extract_cached_tokens(usage)
                        parsed["verified_thinking"] = {
                            "mode": mode,
                            "status": "single_pass",
                            "draws": 1,
                            "prompt_tokens": prompt_tokens,
                            "cached_tokens": cached_tokens,
                            "cache_hit_rate": _cache_hit_rate(cached_tokens, prompt_tokens),
                        }
                        single_headers = {"X-Verified-Thinking-Mode": mode}
                        if cached_tokens is not None:
                            single_headers["X-Verified-Thinking-Cached-Tokens"] = str(cached_tokens)
                        self._send_json(resp.status, parsed, single_headers)
                        return
                except Exception:  # noqa: BLE001
                    pass
                self._send_bytes(resp.status, raw_resp, ctype, {"X-Verified-Thinking-Mode": mode})
        except urllib.error.HTTPError as exc:
            self._send_bytes(exc.code, exc.read(), exc.headers.get("Content-Type", "application/json"))
        except Exception as exc:  # noqa: BLE001
            self._send_json(502, {"error": {"message": f"Upstream error: {exc}", "type": "bad_gateway"}})
