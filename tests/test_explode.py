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


def _run_rev(**kw):
    a = Annealer(LeanFile.parse(REV), "rev_rev", MockChecker(oracle), Config(steps=600, seed=7, max_restarts=0, **kw))
    out = a.run()
    return a, out


def test_reheat_runs_when_moves_run_out():
    cold, _ = _run_rev()
    assert not any(e.get("event") == "reheat_explode" for e in cold.history)

    a, out = _run_rev(reheat_cycles=2)
    events = [e["event"] for e in a.history if "event" in e]
    assert events.count("reheat_explode") == a.reheats == 2
    assert oracle(out.render())
    # the best proof found before the first reheat is never lost
    assert energy(out, a.cfg).total <= cold.best_E


def test_reheat_is_skipped_when_it_would_drop_a_public_theorem():
    a, out = _run_rev(reheat_cycles=2, protect_public=True)
    assert a.reheats == 0
    assert any(e.get("event") == "reheat_skipped" for e in a.history)
    assert set(LeanFile.parse(REV).names()) <= set(out.names())
