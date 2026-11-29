"""LLM proposal distribution.

Rule-based moves can only undo what the scrambler did. The LLM proposes the
moves rules can't: generalize a lemma, notice two lemmas are instances of one,
restate a step so automation can close it. Its output is never trusted: it
becomes a `replace_decl` move, which passes through the same invariants and
kernel check as everything else.

Requires `pip install anthropic` and ANTHROPIC_API_KEY.
"""
from __future__ import annotations

import re

from .moves import Move
from .proof import LeanFile

SYSTEM = """You are helping restructure a Lean 4 proof development so that its \
conceptual content is easy to see. You propose ONE local rewrite of ONE named \
theorem. Goals, in order: (1) factor out reusable lemmas, especially ones used \
more than once or that generalize; (2) replace routine glue with standard \
automation; (3) keep the genuinely hard steps explicit and well named. \
Never use sorry, admit, axiom, native_decide or set_option. Never change the \
statement of the theorem named as the TARGET. You may change statements of \
other lemmas if every use still works. Output only a single ```lean code block \
containing the replacement for the requested theorem: any new helper lemmas \
first, then the theorem itself (same name). No imports, no other text."""

STRATEGIES = [
    "Extract a reusable helper lemma from it.",
    "Generalize it (weaker hypotheses or more general statement) if that would let other proofs reuse it.",
    "Shorten it using standard automation where the steps are routine.",
    "Split it into two or three named lemmas that each capture one idea.",
]


class LLMProposer:
    def __init__(self, model: str, max_tokens: int = 4000, client=None):
        if client is None:
            import anthropic  # deferred so the core works without the SDK
            client = anthropic.Anthropic()
        self.client = client
        self.model = model
        self.max_tokens = max_tokens
        self.calls = 0
        self.failures = 0

    def propose(self, f: LeanFile, target: str, frozen: set[str], rng) -> Move | None:
        live = [d for d in f.decls() if d.name not in frozen]
        if not live:
            return None
        d = rng.choice(live)
        strategy = rng.choice(STRATEGIES)
        prompt = (
            f"TARGET theorem (statement must not change): {target}\n\n"
            f"Full file:\n```lean\n{f.render()}\n```\n\n"
            f"Rewrite the theorem `{d.name}`. {strategy}"
        )
        self.calls += 1
        try:
            msg = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=SYSTEM,
                messages=[{"role": "user", "content": prompt}],
            )
            text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        except Exception as e:  # network, quota, ...
            self.failures += 1
            print(f"  [llm] request failed: {e}")
            return None
        m = re.search(r"```(?:lean4?|)\s*\n(.*?)```", text, flags=re.S)
        if not m:
            self.failures += 1
            return None
        return Move("replace_decl", d.name, {"text": m.group(1), "strategy": strategy[:30]})
