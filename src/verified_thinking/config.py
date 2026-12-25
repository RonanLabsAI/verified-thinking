"""Configuration, mode resolution, and per-model profile matching."""

from __future__ import annotations

from dataclasses import dataclass, field
from fnmatch import fnmatch
import json
from pathlib import Path
from typing import Any

VALID_MODES = ("fast", "deep", "verified")
VALID_ABSTAIN_POLICIES = ("best_effort", "empty", "http_422")
VALID_PROSE_POLICIES = ("downgrade", "abstain")


@dataclass(frozen=True)
class ModeParams:
    """Per-request parameters applied when forwarding to an upstream OpenAI server."""

    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    reasoning_effort: str | None = None
    thinking_budget: int | None = None
    clear_thinking_budget: bool = False
    extra_body: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "ModeParams":
        if not raw:
            return cls()
        return cls(
            temperature=raw.get("temperature"),
            top_p=raw.get("top_p"),
            max_tokens=raw.get("max_tokens"),
            reasoning_effort=raw.get("reasoning_effort"),
            thinking_budget=raw.get("thinking_budget"),
            clear_thinking_budget=bool(raw.get("clear_thinking_budget", False)),
            extra_body=dict(raw.get("extra_body") or {}),
        )


@dataclass(frozen=True)
class ModelProfile:
    """Per-model overrides matched by exact name or fnmatch glob."""

    match: str
    modes: tuple[str, ...] = VALID_MODES
    fast: ModeParams = field(default_factory=ModeParams)
    deep: ModeParams = field(default_factory=ModeParams)
    verified: ModeParams = field(default_factory=ModeParams)
    comparator: str = "auto"
    abstain_policy: str = "best_effort"
    prose_policy: str = "downgrade"

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ModelProfile":
        modes_raw = raw.get("modes", VALID_MODES)
        modes = tuple(m for m in modes_raw if m in VALID_MODES) or ("fast",)
        abstain = raw.get("abstain_policy", "best_effort")
        if abstain not in VALID_ABSTAIN_POLICIES:
            raise ValueError(f"Invalid abstain_policy: {abstain!r}")
        prose = raw.get("prose_policy", "downgrade")
        if prose not in VALID_PROSE_POLICIES:
            raise ValueError(f"Invalid prose_policy: {prose!r}")
        return cls(
            match=str(raw["match"]),
            modes=modes,
            fast=ModeParams.from_dict(raw.get("fast")),
            deep=ModeParams.from_dict(raw.get("deep")),
            verified=ModeParams.from_dict(raw.get("verified")),
            comparator=str(raw.get("comparator", "auto")),
            abstain_policy=abstain,
            prose_policy=prose,
        )


DEFAULT_FAST = ModeParams(
    temperature=0.0,
    thinking_budget=512,
)

DEFAULT_DEEP = ModeParams(
    temperature=0.6,
    top_p=0.95,
    max_tokens=10240,
    reasoning_effort="high",
    clear_thinking_budget=True,
)


@dataclass(frozen=True)
class ProxyConfig:
    """Top-level server configuration."""

    upstream_url: str
    api_key: str = ""
    host: str = "127.0.0.1"
    port: int = 4040
    timeout_seconds: float = 600.0
    max_body_bytes: int = 16 * 1024 * 1024
    default_mode: str = "deep"
    comparator: str = "auto"
    abstain_policy: str = "best_effort"
    prose_policy: str = "downgrade"
    fast: ModeParams = DEFAULT_FAST
    deep: ModeParams = DEFAULT_DEEP
    profiles: tuple[ModelProfile, ...] = ()

    def normalized_upstream(self) -> str:
        url = self.upstream_url.rstrip("/")
        if url.endswith("/v1"):
            return url
        return f"{url}/v1"

    def profile_for(self, base_model: str) -> ModelProfile | None:
        for profile in self.profiles:
            if profile.match == base_model or fnmatch(base_model, profile.match):
                return profile
        return None

    def supported_modes_for(
        self,
        base_model: str,
        upstream_entry: dict[str, Any] | None = None,
    ) -> tuple[str, ...]:
        profile = self.profile_for(base_model)
        if profile is not None:
            return profile.modes
        if upstream_entry:
            caps = upstream_entry.get("capabilities")
            if isinstance(caps, dict) and caps.get("thinking_applicable") is False:
                return ("fast",)
        return VALID_MODES

    def mode_params_for(self, base_model: str, mode: str) -> ModeParams:
        """Resolve effective parameters for (base_model, mode).

        Verified mode inherits deep mode defaults unless explicitly overridden.
        """
        base = self.fast if mode == "fast" else self.deep
        profile = self.profile_for(base_model)
        if profile is None:
            return base
        override = profile.fast if mode == "fast" else profile.deep
        merged = _merge_mode_params(base, override)
        if mode == "verified":
            merged = _merge_mode_params(merged, profile.verified)
        return merged


def _merge_mode_params(base: ModeParams, override: ModeParams) -> ModeParams:
    extra = dict(base.extra_body)
    extra.update(override.extra_body)
    clear_budget = override.clear_thinking_budget or (
        base.clear_thinking_budget and override.thinking_budget is None
    )
    return ModeParams(
        temperature=override.temperature if override.temperature is not None else base.temperature,
        top_p=override.top_p if override.top_p is not None else base.top_p,
        max_tokens=override.max_tokens if override.max_tokens is not None else base.max_tokens,
        reasoning_effort=(
            override.reasoning_effort
            if override.reasoning_effort is not None
            else base.reasoning_effort
        ),
        thinking_budget=(
            override.thinking_budget
            if override.thinking_budget is not None
            else (None if clear_budget else base.thinking_budget)
        ),
        clear_thinking_budget=clear_budget,
        extra_body=extra,
    )


def parse_model_and_mode(
    raw_model: str,
    thinking_level: Any = None,
    default_mode: str = "deep",
) -> tuple[str, str]:
    """Split optional `:fast` / `:deep` / `:verified` suffix or explicit `thinking_level`.

    Explicit `thinking_level` overrides any suffix; unknown suffixes (e.g. Ollama `:30b`)
    are preserved intact as part of the model name.
    """
    model = str(raw_model or "").strip()
    suffix_mode: str | None = None
    if ":" in model:
        head, tail = model.rsplit(":", 1)
        lowered = tail.lower()
        if head and lowered in VALID_MODES:
            model = head
            suffix_mode = lowered

    if thinking_level is not None:
        explicit = str(thinking_level).strip().lower()
        if explicit not in VALID_MODES:
            raise ValueError(
                f"Invalid thinking_level {thinking_level!r}; expected one of {', '.join(VALID_MODES)}"
            )
        return model, explicit

    return model, suffix_mode or default_mode


def load_profiles_file(path: str | Path) -> dict[str, Any]:
    """Load a JSON (or YAML if PyYAML is installed) config file."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Loading .yaml profiles requires PyYAML; use a .json config file for zero-dependency mode."
            ) from exc
        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"Profile config {p} must contain a JSON/YAML object")
    return data


def build_config(
    *,
    upstream_url: str,
    api_key: str = "",
    host: str = "127.0.0.1",
    port: int = 4040,
    timeout_seconds: float = 600.0,
    default_mode: str = "deep",
    comparator: str = "auto",
    abstain_policy: str = "best_effort",
    prose_policy: str = "downgrade",
    config_file: str | Path | None = None,
) -> ProxyConfig:
    raw: dict[str, Any] = load_profiles_file(config_file) if config_file else {}
    fast = _merge_mode_params(DEFAULT_FAST, ModeParams.from_dict(raw.get("fast")))
    deep = _merge_mode_params(DEFAULT_DEEP, ModeParams.from_dict(raw.get("deep")))
    profiles = tuple(ModelProfile.from_dict(item) for item in raw.get("profiles", []))

    eff_default = str(raw.get("default_mode", default_mode)).lower()
    if eff_default not in VALID_MODES:
        raise ValueError(f"Invalid default_mode: {eff_default!r}")
    eff_abstain = str(raw.get("abstain_policy", abstain_policy))
    if eff_abstain not in VALID_ABSTAIN_POLICIES:
        raise ValueError(f"Invalid abstain_policy: {eff_abstain!r}")
    eff_prose = str(raw.get("prose_policy", prose_policy))
    if eff_prose not in VALID_PROSE_POLICIES:
        raise ValueError(f"Invalid prose_policy: {eff_prose!r}")

    return ProxyConfig(
        upstream_url=upstream_url or str(raw.get("upstream_url", "")),
        api_key=api_key,
        host=host,
        port=port,
        timeout_seconds=timeout_seconds,
        default_mode=eff_default,
        comparator=str(raw.get("comparator", comparator)),
        abstain_policy=eff_abstain,
        prose_policy=eff_prose,
        fast=fast,
        deep=deep,
        profiles=profiles,
    )
