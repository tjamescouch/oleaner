"""Unit tests for multi-theorem bitvector compaction, LZMA energy, and spectral/WL DAG analysis."""
from __future__ import annotations

from annealer.bitvector_file import (
    compact_lean_file_bitvector,
    deletion_baseline_bitvector,
    render_with_decl_line_spans,
)
from annealer.config import Config
from annealer.energy import compressed_energy, objective_score
from annealer.proof import LeanFile
from annealer.spectral_dag import (
    alpha_normalize_proof_body,
    fiedler_partition_dag,
    find_isomorphic_proof_clusters,
    parse_module_imports,
)


def test_compressed_energy_strips_comments_and_rewards_compaction() -> None:
    src_a = """theorem foo (n : Nat) : n + 0 = n := by
  -- noisy machine comment that should not count
  have h1 : n + 0 = n := by simp
  exact h1
"""
    src_a_comment_free = """theorem foo (n : Nat) : n + 0 = n := by
  have h1 : n + 0 = n :=   by   simp
  exact h1
"""
    src_b = """theorem foo (n : Nat) : n + 0 = n := by simp
"""
    fa = LeanFile.parse(src_a)
    fa2 = LeanFile.parse(src_a_comment_free)
    fb = LeanFile.parse(src_b)
    cfg = Config()
    assert compressed_energy(fa) == compressed_energy(fa2)
    assert objective_score(fb, cfg, "compressed") < objective_score(fa, cfg, "compressed")


def test_bitvector_compacts_multiple_theorems_simultaneously_with_span_isolation() -> None:
    src = """theorem t_good_rw (a b : Nat) (h1 : a = b) (h2 : b = a) : a = a := by
  rw [h1]
  rw [h2]

theorem t_reject_me (n : Nat) : n = n := by
  have h_keep : n = n := rfl
  exact h_keep

theorem t_good_exact (x : Nat) (hx : x = x) : x = x := by
  exact hx
"""

    orig_lf = LeanFile.parse(src)
    orig_rej_body = orig_lf.get("t_reject_me").body

    def mock_json_checker(candidate_src: str) -> tuple[bool, set[int], str]:
        lf_c = LeanFile.parse(candidate_src)
        _, spans = render_with_decl_line_spans(lf_c)
        errs: set[int] = set()
        d_rw = lf_c.get("t_good_rw")
        if d_rw is not None and ("h1" not in d_rw.body or "h2" not in d_rw.body):
            errs.add(spans["t_good_rw"][0])
        d_rej = lf_c.get("t_reject_me")
        if d_rej is not None and d_rej.body != orig_rej_body:
            errs.add(spans["t_reject_me"][0])
        return (len(errs) == 0), errs, ""

    res = compact_lean_file_bitvector(src, mock_json_checker, cfg=Config(), max_rounds=4)
    assert "rw [h1, h2]" in res.source
    assert "theorem t_good_exact (x : Nat) (hx : x = x) : x = x := hx" in res.source
    assert "have h_keep : n = n := rfl" in res.source
    assert res.saved_tokens > 0
    assert res.saved_lines >= 2
    assert res.kernel_calls <= 6


def test_deletion_baseline_respects_public_protection_and_fallback() -> None:
    src = """private theorem dead_a : True := trivial

private theorem secret_helper : True := trivial

theorem public_api : True := by
  exact trivial
"""

    def mock_checker(candidate_src: str) -> tuple[bool, set[int], str]:
        ok = "secret_helper" in candidate_src
        return ok, (set() if ok else {1}), ""

    out_src, removed, calls = deletion_baseline_bitvector(src, mock_checker, protect_public=True)
    assert removed == ["dead_a"]
    assert "dead_a" not in out_src
    assert "secret_helper" in out_src
    assert "theorem public_api" in out_src
    assert calls >= 2


def test_spectral_fiedler_cut_and_alpha_normalized_clone_clusters() -> None:
    modules = {
        "Mod.A1": "import Mod.A2\ntheorem p1 (x : Nat) : x = x := by\n  have ha : x = x := rfl\n  have hb : x = x := ha\n  rw [hb]\n  exact ha\n",
        "Mod.A2": "import Mod.A3\nimport Mod.B1\ntheorem a2 : True := trivial\n",
        "Mod.A3": "import Mod.A1\ntheorem a3 : True := trivial\n",
        "Mod.B1": "import Mod.B2\ntheorem q1 (x : Nat) : x = x := by\n  have u1 : x = x := rfl\n  have u2 : x = x := u1\n  rw [u2]\n  exact u1\n",
        "Mod.B2": "import Mod.B3\ntheorem b2 : True := trivial\n",
        "Mod.B3": "import Mod.B1\ntheorem b3 : True := trivial\n",
    }

    imports = parse_module_imports(modules)
    part = fiedler_partition_dag(imports)
    assert part.cut_edges == 1
    assert {tuple(part.part_a), tuple(part.part_b)} == {
        ("Mod.A1", "Mod.A2", "Mod.A3"),
        ("Mod.B1", "Mod.B2", "Mod.B3"),
    }
    assert 0.0 < part.fiedler_lambda2 < 0.5

    assert alpha_normalize_proof_body("have ha : x = x := rfl\nexact ha") == alpha_normalize_proof_body(
        "have u1 : x = x := rfl\nexact u1"
    )
    clusters = find_isomorphic_proof_clusters(modules, min_lines=4, min_cluster_size=2)
    assert len(clusters) == 1
    assert clusters[0].members == [("Mod.A1", "p1"), ("Mod.B1", "q1")]
