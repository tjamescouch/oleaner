from annealer.moves import enumerate_moves
from annealer.proof import LeanFile, iter_tactic_blocks


SAMPLE_BRANCH_PROOF = """theorem sample_branch (X P Q : Nat) (h : X <= P) : X <= P + Q := by
  rcases Nat.eq_zero_or_pos Q with h0 | hpos
  · have h_unused : 1 <= 1 := by rfl
    have h_single := h
    exact Nat.le_add_right_of_le h_single
  · have := h
    simp only [Nat.add_comm] at this
    exact this
"""


def test_iter_tactic_blocks_discovers_bullets_and_untyped_haves():
    f = LeanFile.parse(SAMPLE_BRANCH_PROOF)
    d = f.get("sample_branch")
    assert d is not None
    tl = d.tactic_lines()
    assert tl is not None
    blocks = iter_tactic_blocks(tl)
    paths = [b.path for b in blocks]
    assert "root" in paths
    assert "root.b0" in paths
    assert "root.b1" in paths
    for b in blocks:
        assert b.replace(b.lines) == tl


def test_delete_step_and_inline_have_inside_bullet():
    f = LeanFile.parse(SAMPLE_BRANCH_PROOF)
    mvs = enumerate_moves(f, ["rfl", "omega", "simp"], set(), "sample_branch", protect_public=True)
    kinds = {m.kind for m in mvs}
    assert "delete_step" in kinds
    assert "inline_have" in kinds
    assert "collapse_suffix" in kinds

    del_mvs = [m for m in mvs if m.kind == "delete_step" and m.args.get("block") == "root.b0" and m.args.get("step") == 0]
    assert len(del_mvs) == 1
    f2, _ = del_mvs[0].apply(f)
    assert "h_unused" not in f2.render()
    assert "· have h_single := h" in f2.render()

    mvs2 = enumerate_moves(f2, ["rfl", "omega", "simp"], set(), "sample_branch", protect_public=True)
    inl_mvs = [m for m in mvs2 if m.kind == "inline_have" and m.args.get("block") == "root.b0" and m.args.get("mode") == "term"]
    assert len(inl_mvs) == 1
    f3, _ = inl_mvs[0].apply(f2)
    assert "h_single" not in f3.render()
    assert "· exact Nat.le_add_right_of_le h" in f3.render()


def test_simpa_fusion_inside_bullet():
    f = LeanFile.parse(SAMPLE_BRANCH_PROOF)
    mvs = enumerate_moves(f, ["rfl", "omega", "simp"], set(), "sample_branch", protect_public=True)
    simpa_mvs = [m for m in mvs if m.kind == "inline_have" and m.args.get("block") == "root.b1" and m.args.get("mode") == "simpa"]
    assert len(simpa_mvs) == 1
    f2, _ = simpa_mvs[0].apply(f)
    assert "· simpa only [Nat.add_comm] using h" in f2.render()


def test_collapse_suffix_compound_mathlib_closer():
    src = """theorem sq_branch (X P Q : Int) : X <= P := by
  · have h2 := foo X P
    have e1 : a = b := by ring
    have e2 : c = d := by ring
    rw [e1, e2] at h2
    linarith
"""
    f = LeanFile.parse(src)
    mvs = enumerate_moves(f, ["rfl", "ring", "linarith", "nlinarith", "positivity"], set(), "sq_branch", protect_public=True)
    cs = [
        m for m in mvs
        if m.kind == "collapse_suffix"
        and m.args.get("block") == "root.b0"
        and m.args.get("start_step") == 1
        and m.args.get("closer") == "field_simp at *\nnlinarith"
    ]
    assert len(cs) == 1
    f2, _ = cs[0].apply(f)
    rendered = f2.render()
    assert "· have h2 := foo X P" in rendered
    assert "field_simp at *" in rendered
    assert "nlinarith" in rendered
    assert "e1" not in rendered and "e2" not in rendered
