from pathlib import Path

from annealer.anneal import Annealer
from annealer.checker import MockChecker
from annealer.config import Config
from annealer.energy import energy
from annealer.explode import explode
from annealer.proof import LeanFile

from toy_oracle import oracle

ROOT = Path(__file__).resolve().parent.parent
REV = (ROOT / "examples" / "Rev.lean").read_text()


def test_explode_rev_roundtrips_under_oracle():
    f = LeanFile.parse(REV)
    melted = explode(f, "rev_rev", MockChecker(oracle))
    assert melted.names() == ["rev_rev"]
    assert oracle(melted.render())
    assert energy(melted, Config()).total > energy(f, Config()).total


def test_explode_shatters_compound_rewrites():
    src = (
        "theorem t (a b c : Nat) (h1 : a = b) (h2 : b = c) : a = c := by\n"
        "  rw [h1, h2]\n"
    )
    f = LeanFile.parse(src)
    melted = explode(f, "t", checker=None)
    lines = [ln.strip() for ln in melted.get("t").tactic_lines()]
    assert lines == ["rw [h1]", "rw [h2]"]


def test_explode_prunes_dead_helper_and_hoists_inner_have():
    src = (
        "theorem unused_helper : True := trivial\n\n"
        "theorem main_thm : True := by\n"
        "  have outer : True := by\n"
        "    have inner_step : True := trivial\n"
        "    exact inner_step\n"
        "  exact outer\n"
    )
    f = LeanFile.parse(src)
    melted = explode(f, "main_thm", checker=None)
    assert melted.names() == ["main_thm"]
    rendered = melted.get("main_thm").render()
    assert rendered.index("have inner_step") < rendered.index("have outer")


def test_reheat_preserves_or_improves_best_energy():
    f = LeanFile.parse(REV)
    melted = explode(f, "rev_rev", MockChecker(oracle))
    cfg = Config(steps=60, seed=7, reheat_cycles=1)
    a = Annealer(melted, "rev_rev", MockChecker(oracle), cfg)
    out = a.run()
    assert oracle(out.render())
    assert energy(out, cfg).total <= energy(melted, cfg).total
