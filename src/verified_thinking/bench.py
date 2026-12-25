"""Cold vs. warm prompt-cache benchmark for verified-thinking proxies."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import secrets
import time
from typing import Any
import urllib.request

from .comparators import extract_answer
from .proxy import _extract_cached_tokens


@dataclass(frozen=True)
class CacheBenchRow:
    round_index: int
    phase: str
    mode: str
    draws: int
    status: str
    wall_seconds: float
    prompt_tokens: int
    cached_tokens: int | None
    cache_hit_rate: float | None
    completion_tokens: int
    expected: str
    got: str | None
    correct: bool
    draw_cached_tokens: tuple[int | None, ...]


def build_shared_prefix(salt: str, num_records: int) -> tuple[str, dict[int, int]]:
    """Build a deterministic structured ledger prefix and return (text, id->amount)."""
    lines = [
        f"RUN_CONTEXT_ID: {salt}",
        "You are auditing a deterministic operations ledger.",
        "Each line has format: RECORD <id> | REGION <r> | CODE <c> | UNITS <u> | NOTES <text>.",
        "When asked for the sum of UNITS for specific RECORD IDs, locate those exact IDs, add their UNITS, and end your reply with \\boxed{<integer>}.",
        "",
    ]
    amounts: dict[int, int] = {}
    regions = ("NORTH", "SOUTH", "EAST", "WEST", "CENTRAL")
    for idx in range(1, num_records + 1):
        val = ((idx * 37 + 13) % 89) + 11
        amounts[idx] = val
        region = regions[idx % len(regions)]
        code = f"K{(idx * 17) % 97:02d}-{salt[:4]}"
        lines.append(
            f"RECORD {idx:04d} | REGION {region} | CODE {code} | UNITS {val} | "
            f"NOTES Batch checkpoint {idx} reconciled against manifest {salt[:6]} with zero variance."
        )
    return "\n".join(lines), amounts


def _build_question(amounts: dict[int, int], ids: tuple[int, ...]) -> tuple[str, str]:
    id_str = ", ".join(f"{i:04d}" for i in ids)
    expected = str(sum(amounts[i] for i in ids))
    question = (
        f"What is the exact sum of UNITS for RECORD IDs {id_str}? "
        "Keep reasoning brief and put the final integer inside \\boxed{...}."
    )
    return question, expected


def _call_chat(
    base_url: str,
    api_key: str,
    payload: dict[str, Any],
    timeout: float,
) -> tuple[dict[str, Any], float]:
    url = base_url.rstrip("/")
    if not url.endswith("/v1"):
        url = f"{url}/v1"
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data, round(time.monotonic() - t0, 3)


def _row_from_response(
    round_index: int,
    phase: str,
    mode: str,
    expected: str,
    resp: dict[str, Any],
    wall_seconds: float,
) -> CacheBenchRow:
    vt = resp.get("verified_thinking") or {}
    usage = resp.get("usage") or {}
    choice = (resp.get("choices") or [{}])[0]
    content = (choice.get("message") or {}).get("content")
    finish_reason = choice.get("finish_reason")

    if mode == "verified" and "draw_summaries" in vt:
        draws = int(vt.get("draws") or len(vt["draw_summaries"]))
        prompt_tokens = int(vt.get("total_prompt_tokens") or 0)
        cached_tokens = vt.get("total_cached_tokens")
        hit_rate = vt.get("cache_hit_rate")
        comp_tokens = int(vt.get("total_completion_tokens") or usage.get("completion_tokens") or 0)
        status = str(vt.get("status") or "unknown")
        draw_cached = tuple(d.get("cached_tokens") for d in vt["draw_summaries"])
        got = vt.get("matched_answer")
        if got is None:
            got = extract_answer(content, finish_reason, comparator="boxed").canonical
    else:
        draws = 1
        prompt_tokens = int(vt.get("prompt_tokens") or usage.get("prompt_tokens") or 0)
        cached_tokens = vt.get("cached_tokens")
        if cached_tokens is None:
            cached_tokens = _extract_cached_tokens(usage)
        hit_rate = (
            round(cached_tokens / prompt_tokens, 4)
            if cached_tokens is not None and prompt_tokens > 0
            else None
        )
        comp_tokens = int(usage.get("completion_tokens") or 0)
        status = str(vt.get("status") or "single_pass")
        draw_cached = (cached_tokens,)
        got = extract_answer(content, finish_reason, comparator="boxed").canonical

    return CacheBenchRow(
        round_index=round_index,
        phase=phase,
        mode=mode,
        draws=draws,
        status=status,
        wall_seconds=wall_seconds,
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        cache_hit_rate=hit_rate,
        completion_tokens=comp_tokens,
        expected=expected,
        got=got,
        correct=(got == expected),
        draw_cached_tokens=draw_cached,
    )


def run_cache_benchmark(
    *,
    base_url: str,
    model: str,
    api_key: str = "",
    prefix_records: int = 120,
    rounds: int = 1,
    max_tokens: int | None = None,
    timeout: float = 300.0,
) -> dict[str, Any]:
    """Run cold vs. warm shared-prefix benchmark for deep and verified modes."""
    rows: list[CacheBenchRow] = []
    n = max(10, prefix_records)
    q1_ids = (3, n // 2, n - 2)
    q2_ids = (5, (n // 2) + 1, n - 1)

    for round_idx in range(1, rounds + 1):
        salt_deep = secrets.token_hex(6)
        prefix_deep, amounts_deep = build_shared_prefix(salt_deep, n)

        salt_ver = secrets.token_hex(6)
        prefix_ver, amounts_ver = build_shared_prefix(salt_ver, n)

        plan = [
            ("cold_deep", "deep", prefix_deep, amounts_deep, q1_ids),
            ("warm_deep", "deep", prefix_deep, amounts_deep, q2_ids),
            ("cold_verified", "verified", prefix_ver, amounts_ver, q1_ids),
            ("warm_verified", "verified", prefix_ver, amounts_ver, q2_ids),
        ]

        for phase, mode, prefix, amounts, q_ids in plan:
            question, expected = _build_question(amounts, q_ids)
            payload: dict[str, Any] = {
                "model": f"{model}:{mode}",
                "messages": [
                    {"role": "system", "content": prefix},
                    {"role": "user", "content": question},
                ],
                "verified_comparator": "boxed",
            }
            if max_tokens is not None:
                payload["max_tokens"] = max_tokens
            resp, wall = _call_chat(base_url, api_key, payload, timeout)
            rows.append(_row_from_response(round_idx, phase, mode, expected, resp, wall))

    def _agg(phase_name: str) -> dict[str, Any]:
        subset = [r for r in rows if r.phase == phase_name]
        mean_wall = round(sum(r.wall_seconds for r in subset) / len(subset), 3)
        tot_prompt = sum(r.prompt_tokens for r in subset)
        cached_vals = [r.cached_tokens for r in subset if r.cached_tokens is not None]
        tot_cached = sum(cached_vals) if cached_vals else None
        hit = round(tot_cached / tot_prompt, 4) if tot_cached is not None and tot_prompt > 0 else None
        mean_comp = round(sum(r.completion_tokens for r in subset) / len(subset), 1)
        return {
            "runs": len(subset),
            "mean_wall_seconds": mean_wall,
            "total_prompt_tokens": tot_prompt,
            "total_cached_tokens": tot_cached,
            "cache_hit_rate": hit,
            "mean_completion_tokens": mean_comp,
            "correct": sum(1 for r in subset if r.correct),
        }

    summary = {
        phase: _agg(phase)
        for phase in ("cold_deep", "warm_deep", "cold_verified", "warm_verified")
    }

    cd = summary["cold_deep"]["mean_wall_seconds"]
    wd = summary["warm_deep"]["mean_wall_seconds"]
    cv = summary["cold_verified"]["mean_wall_seconds"]
    wv = summary["warm_verified"]["mean_wall_seconds"]

    summary["comparisons"] = {
        "deep_warm_wall_saved_seconds": round(cd - wd, 3),
        "deep_warm_wall_saved_pct": round(((cd - wd) / cd) * 100, 1) if cd > 0 else None,
        "verified_warm_wall_saved_seconds": round(cv - wv, 3),
        "verified_warm_wall_saved_pct": round(((cv - wv) / cv) * 100, 1) if cv > 0 else None,
        "warm_verified_vs_warm_deep_wall_ratio": round(wv / wd, 2) if wd > 0 else None,
    }

    return {
        "url": base_url,
        "model": model,
        "prefix_records": n,
        "rounds": rounds,
        "rows": [asdict(r) for r in rows],
        "summary": summary,
    }


def format_benchmark_report(result: dict[str, Any]) -> str:
    """Format benchmark results as a compact plain-text table."""
    lines = [
        f"verified-thinking cache benchmark | model={result['model']} | records={result['prefix_records']} | rounds={result['rounds']}",
        "",
        f"{'round':>5}  {'phase':<14} {'draws':>5}  {'status':<12} {'wall_s':>7}  {'prompt':>7}  {'cached':>7}  {'hit%':>6}  {'comp':>6}  {'ok':>3}",
        "-" * 90,
    ]
    for row in result["rows"]:
        cached = "-" if row["cached_tokens"] is None else str(row["cached_tokens"])
        hit = "-" if row["cache_hit_rate"] is None else f"{row['cache_hit_rate'] * 100:.1f}%"
        ok = "yes" if row["correct"] else "NO"
        lines.append(
            f"{row['round_index']:>5}  {row['phase']:<14} {row['draws']:>5}  {row['status']:<12} "
            f"{row['wall_seconds']:>7.3f}  {row['prompt_tokens']:>7}  {cached:>7}  {hit:>6}  "
            f"{row['completion_tokens']:>6}  {ok:>3}"
        )

    comp = result["summary"]["comparisons"]
    wv = result["summary"]["warm_verified"]
    cv = result["summary"]["cold_verified"]
    wd = result["summary"]["warm_deep"]
    cd = result["summary"]["cold_deep"]
    lines.append("")
    lines.append(
        f"deep     : cold {cd['mean_wall_seconds']:.3f}s -> warm {wd['mean_wall_seconds']:.3f}s "
        f"(saved {comp['deep_warm_wall_saved_seconds']:+.3f}s / {comp['deep_warm_wall_saved_pct']}%, "
        f"warm cache hit={wd['cache_hit_rate']})"
    )
    lines.append(
        f"verified : cold {cv['mean_wall_seconds']:.3f}s -> warm {wv['mean_wall_seconds']:.3f}s "
        f"(saved {comp['verified_warm_wall_saved_seconds']:+.3f}s / {comp['verified_warm_wall_saved_pct']}%, "
        f"warm cache hit={wv['cache_hit_rate']})"
    )
    lines.append(
        f"warm verified / warm deep wall ratio: {comp['warm_verified_vs_warm_deep_wall_ratio']}x"
    )
    return "\n".join(lines)
