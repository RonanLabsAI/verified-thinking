# verified-thinking

A tiny, zero-dependency OpenAI-compatible proxy that adds three thinking modes—**`fast`**, **`deep`**, and **`verified`**—in front of any local or remote OpenAI-compatible server ([TensorFold](https://github.com/ashhart/TensorFold), vLLM, SGLang, Ollama, or LiteLLM).

## Why three modes?

Across a 30-phase controlled reasoning study on local open-weight models (`GLM-5.3`, `GLM-5.4`, `Qwen4-35B-A3B`) covering hard counting, 2-machine scheduling, and 22-step stateful log recovery:

- **Cheap self-checking failed:** Blind `Low`-effort verification burned 76–88% of a full second solve's tokens while rejecting right answers and losing to full re-solving.
- **Plain 2-pass agreement can hurt:** Whenever length-cap rates were high (`GLM-5.3` on hard scheduling/logs), requiring two draws to agree threw away 43% of right first answers (`-22` utility vs. 1 pass).
- **Conditional 3rd-draw tie-breaking (`2+1`) beat 2-pass agreement on every model tested:**
  - **`Qwen4-35B-A3B-FP8` (120 hard tasks):** cut wrong answers by **69%** (`13 -> 4`) and increased right answers (`95 -> 99`), `+22` utility (`R - 2W`, Holm-adjusted 95% CI `[+1, +46]`).
  - **`GLM-5.4 NVFP4` (120 hard tasks):** eliminated all wrong answers (`3 -> 0`) and reached `117/120` right (`60/60` on log recovery).
  - **Cost:** ~1.9–2.0× total tokens; ~1× wall-clock wait when passes 1 and 2 run in parallel, with pass 3 firing only on the 5–18% of items that disagree.

## The three modes

| Mode | What it does | Best for |
|---|---|---|
| **`fast`** | Single pass, `temperature=0`, short `thinking_budget` (default `512`) or `reasoning_effort=none/low` | Triage, rulebooks, short extraction, high-volume calls |
| **`deep`** | Single pass, `temperature=0.6`, `top_p=0.95`, `max_tokens=10240`, `reasoning_effort=high`, `thinking_budget` unlocked (`0`) | Everyday coding, analysis, multi-step planning, prose |
| **`verified`** | Fires **2 parallel `deep` draws** (distinct seeds). If extracted answers agree, returns immediately (`agreed_2of2`). On disagreement, fires a **3rd tie-breaker** (`agreed_2of3`), else marks `abstained`. | High-stakes or hard checkable tasks (numbers, `\boxed{}`, `FINAL:`, JSON, multiple choice) |

## Quick start (zero dependencies, Python 3.10+)

```bash
# Clone and run directly (no pip dependencies required)
PYTHONPATH=src python3 -m verified_thinking serve \
  --upstream http://127.0.0.1:8080/v1 \
  --port 4040

# Or install as a CLI
pip install -e .
verified-thinking serve --upstream http://127.0.0.1:8080/v1 --port 4040
```

Call any model with either a `:fast` / `:deep` / `:verified` suffix or an explicit `thinking_level` field:

```bash
curl http://127.0.0.1:4040/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B:verified",
    "messages": [{"role": "user", "content": "Solve and end with \\boxed{...}"}]
  }'
```

Or keep the base model name and pass `"thinking_level": "verified"` (the proxy strips proxy-only keys before forwarding upstream).

## Answer comparators (`verified` mode)

Only finished completions (`finish_reason == "stop"`) can vote; length-capped outputs always abstain.

Pass `"verified_comparator"` in the request or set it per model in your profile JSON:

- **`auto` (default):** tries `boxed` (`\boxed{...}` or `FINAL:`) -> `json` (raw or fenced JSON, canonicalized) -> `choice` (`A`–`J`, `YES`/`NO`, `TRUE`/`FALSE`) -> short single-line `exact`. If both draws are multi-paragraph prose with no checkable answer, `auto` **downgrades cleanly to draw 1** (`status: "downgraded_prose"`) without wasting a 3rd call.
- **`boxed` / `json` / `choice` / `exact`:** enforce one specific comparator.

Responses include `X-Verified-Thinking-Mode`, `X-Verified-Thinking-Status` (`agreed_2of2`, `agreed_2of3`, `abstained`, `downgraded_prose`, or `single_pass`), and a `verified_thinking` metadata object with draw counts, token totals, and per-draw summaries.

## Using with TensorFold

TensorFold already implements per-request `reasoning_effort`, `thinking_budget`, `--thinking-reserve`, and `--loop-guard-stop` (while rejecting `n > 1` with HTTP 400). Launch TensorFold with `thinking_budget` unlocked at startup and `max_concurrency >= 4`, then run `verified-thinking` in front of it:

- `GET /v1/models` reads TensorFold's `capabilities.thinking_applicable` flag and advertises `:fast` only for non-thinking checkpoints, and `:fast` / `:deep` / `:verified` for thinking checkpoints.
- `fast` and `deep` pass straight through (including streaming SSE).
- `verified` sends two parallel requests (reusing TensorFold's prompt cache on the second draw) and synthesizes a clean OpenAI SSE stream if the client requested `stream: true`.

See [`profiles/ronanlabs.example.json`](profiles/ronanlabs.example.json) for per-model presets (`GLM-5.4`, `GLM-5.3`, `Qwen4-35B-A3B`, `gpt-oss:120b`, `Nemotron-3-Nano`).

## Honest limits

- `verified` (`2+1`) does **not** help on open-ended prose, tasks where Pass 1 is already ~99% accurate and mistakes are cheap, or setups where the model hits the token ceiling on >40% of calls.
- Total GPU tokens are roughly ~1.9–2.0× a single `deep` pass; parallel execution hides most of the wall-clock latency, not the compute.

## License

MIT
