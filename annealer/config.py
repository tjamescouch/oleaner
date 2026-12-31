from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

# Core-Lean automation (no Mathlib needed). Add "linarith", "aesop", "norm_num",
# "positivity" etc. in your config when working against Mathlib.
CORE_TACTICS = ["rfl", "decide", "omega", "simp", "simp_all", "trivial"]

# Extra description-length cost per automation call. Without this, the
# annealer "cheats" by collapsing everything into heavy automation and the
# result is as opaque as what it started with.
DEFAULT_AUTOMATION_COST = {
    "rfl": 0.0, "trivial": 0.5, "decide": 1.0, "omega": 1.0, "simp": 2.0,
    "simp_all": 3.0, "linarith": 2.0, "norm_num": 2.0, "positivity": 2.0,
    "aesop": 6.0, "ring": 1.5, "field_simp": 1.5, "gcongr": 1.5, "nlinarith": 4.0, "exact?": 50.0,
}


@dataclass
class Config:
    tactics: list[str] = field(default_factory=lambda: list(CORE_TACTICS))
    automation_cost: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_AUTOMATION_COST))
    w_tokens: float = 1.0          # cost per token of proof text
    w_nesting: float = 4.0         # cost per level of `have` nesting, per have
    w_decl: float = 0.0            # fixed overhead per theorem (tokens already count headers)

    steps: int = 400
    t_start: float = 6.0
    t_end: float = 0.2
    freeze_after: int = 25         # rejected/failed moves on a decl before it's frozen
    seed: int = 0
    max_restarts: int = 3          # jump back to best state when moves run out early
    reheat_cycles: int = 0         # melt (explode) best proof & re-contract once moves and restarts run out
    polish_budget: int = 200
    protect_public: bool = False
    protected_names: list[str] = field(default_factory=list)       # kernel calls for the final zero-temperature descent

    llm_prob: float = 0.0          # probability a proposal comes from the LLM
    llm_model: str = "claude-sonnet-5-5"
    llm_max_tokens: int = 4000

    gpgpu: bool = False            # enable @ocompute.omnijit GPGPU + parallel-tempering engine
    via: str = "auto"              # ocompute placement policy ("auto", "metal", "cpu", "shard(metal, cpu)", ...)
    replicas: int = 4              # parallel-tempering temperature chains (T_1 < ... < T_R)
    top_k_check: int = 4           # top-k GPU-ranked candidates checked per replica per epoch
    workers: int = 4               # concurrent Lean 4 kernel checker workers
    oborg_url: str | None = None   # optional LAN :8790 oBorg collective URL for pre-filter shards

    check_timeout: float = 120.0
    forbidden: list[str] = field(default_factory=lambda: [
        "sorry", "admit", "axiom", "native_decide", "implemented_by", "extern", "unsafe",
        "set_option", "decreasing_by",
    ])

    @classmethod
    def load(cls, path: str | Path | None) -> "Config":
        cfg = cls()
        if path is None:
            return cfg
        import tomllib
        data = tomllib.loads(Path(path).read_text())
        for k, v in data.items():
            if not hasattr(cfg, k):
                raise ValueError(f"unknown config key: {k}")
            if k == "automation_cost":
                cfg.automation_cost.update(v)
            else:
                setattr(cfg, k, v)
        return cfg

    def to_dict(self) -> dict:
        return asdict(self)
