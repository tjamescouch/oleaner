# oleaner

> **Lean 4 Kernel Soundness Guarantee:** Every compacted proof emitted by `oLeaner` is independently typechecked by the official **Lean 4 kernel** (`exit_code == 0`, zero `sorry`, exact target theorem signature preserved). Search heuristics and `@ocompute.omnijit` GPGPU energy weights evolve actively, while mathematical validity is strictly enforced by Lean's trusted kernel.

**Verified Results & Raw Kernel Receipts:** Autonomous AC anti-unification shared-lemma discovery in [examples/stress/RESULTS.md](examples/stress/RESULTS.md), strict public-ABI Mathlib4 proof compaction and raw `#print axioms` + exact-signature witnesses in [verification/KERNEL_VERIFICATION_RECEIPTS.md](verification/KERNEL_VERIFICATION_RECEIPTS.md) (`Lean 4.37.1` Core & `Lean 4.33.1` Mathlib4, `0 sorry`), and optional `@ocompute.omnijit` Metal / C-JIT candidate pre-filtering (`annealer/gpgpu.py`). *(Note: [examples/navier_stokes/](examples/navier_stokes/README.md) contains small Core-Lean `List Nat` discrete recurrence unit tests, not continuous PDEs.)*

Anneal a kernel-checked **Lean 4** proof toward its conceptual skeleton. (See [examples/stress/RESULTS.md](examples/stress/RESULTS.md) for Mathlib4 AC anti-unification benchmarks and [owl/product.md](owl/product.md) for the full specification.)

The idea: once a proof is fully checked, the remaining question is *why* it
works. Collapse everything that standard automation can close, extract
everything that's reused, and see what's left. The steps no tactic can
discharge are where the idea lives.

The search works like solving a Rubik's cube:

- **Macro-moves, not edits.** Every move is a structured transformation that
  should take a valid proof to a valid proof: extract a `have` into a lemma,
  inline a lemma as a `have`, replace a step with `simp`/`omega`/…, merge
  duplicate lemmas, drop an alias. The Lean kernel accepts or rejects each
  candidate, so the state is always a checked proof.
- **Generalize (anti-unification).** `have`s whose statements differ only in
  which binder variables they use (`2*(a*b) ≤ a^2+b^2`, `2*(b*c) ≤ b^2+c^2`)
  become one lemma over fresh variables, instantiated at each use. This is
  the move that finds a lemma that isn't literally present in the proof.
  Shapes are compared modulo commutativity/associativity of `+` and `*`
  (`normal.py`); a reordered instance is bridged with
  `simpa only [mul_comm, add_comm, ...] using` or `linarith [...]`.
  Variables can be theorem binders or `intro`'d; hypotheses present (by
  shape) at every instance can be abstracted as lemma hypotheses.
- **Restart and polish.** When moves run out early, the search jumps back to
  the best state found. At the end, a zero-temperature descent from the best
  state applies any remaining strict improvements, so cheap cleanups aren't
  lost to a Metropolis detour.
- **Layer by layer.** A lemma whose whole move neighbourhood has been tried
  without improvement freezes. Stable lemmas lock in first and the search
  concentrates on what is still moving.
- **Energy = description length**, with surcharges on heavy automation (or
  the annealer cheats by hiding everything in `aesop`) and a cost for nested
  `have`s.

## Status, honestly

| Part | State |
|---|---|
| Parser, moves, energy, annealer, freezing, invariants, GPGPU (`@ocompute.omnijit`), CLI | Verified (`61+` tests) across mock kernel, Core Lean 4, and Mathlib4 |
| End to end on Core Lean (`examples/Rev.lean`, `examples/SumSq.lean`, `examples/navier_stokes/`) | Verified live against **Lean `4.37.1`** (`~/.elan/bin/lean`, `exit_code == 0`, `0 sorry`) |
| **Real Lean + Mathlib4 (`FileChecker` & `ReplChecker`)** | **Verified live** on `Lean 4.33.1` / `4.37.1` + `leanprover-community/repl` |
| Corpus parser round-trip | Lossless `parse -> render` verified across `4,930` `.lean` files (`1.26M` lines) |
| LLM proposer | Request/parse path tested with a fake client; never called the real API |

The mock kernel (`tests/toy_oracle.py`) is a crude imitation of Lean. It
checks name resolution and which statements `rfl` closes. Passing it proves
the plumbing works, not that the generated Lean is valid. That's what the
smoke test is for.

## Quick start

```bash
pip install -e '.[dev]'          # no runtime deps; add [llm] for the LLM proposer
pytest -q                        # 30 tests, no Lean needed

# The real test. Needs `lean` on PATH (core Lean 4, no Mathlib):
python scripts/smoke.py
```

The smoke test runs these stages in order, printing PASS/FAIL and the Lean
errors for each:

1. toolchain
2. the toy file checks as written
3. **each move type produces Lean that checks** (most likely to break, see below)
4. scramble: inline every lemma into `rev_rev`, checking each step
5. probe: glue vs IDEA labels
6. a 300-step anneal from the scrambled file

If something fails, paste the output back to Claude.

## Commands

```bash
python -m annealer parse FILE                     # how the file is chunked (debug)
python -m annealer score FILE                     # energy breakdown
python -m annealer scramble FILE --target T -o S.lean [--check]
python -m annealer probe FILE                     # label each theorem glue/IDEA
python -m annealer anneal FILE --target T -o OUT.lean [--steps N] [--seed K] [--llm 0.2]
```

Common flags:

- `--project DIR` checks through `lake env lean` inside a Lake project. You need this for Mathlib. Omit it for core-only files.
- `--cache c.json` persists kernel results across runs.
- `--config X.toml` loads weights, tactics and the schedule. See `examples/mathlib.toml`.
- `--repl PATH/TO/repl` uses the REPL checker (experimental). It loads imports once, which is much faster with Mathlib. See "Mathlib setup" below.

`anneal` writes `OUT.jsonl` next to the output. It has one record per step:
the move, the outcome (`accepted` / `kernel` / `metropolis` / `invariant`),
the energy, the theorem list, and freeze events.

## Example 2: a flat proof (`examples/SumSq.lean`)

`ab + bc + ca ≤ a² + b² + c²` with the same argument pasted inline three
times. The textbook structure is one lemma, `2xy ≤ x² + y²`, used three
times. Run it against Mathlib:

```bash
python3 -m annealer probe  examples/SumSq.lean --project ~/dev/anealer_math \
    --repl ~/dev/repl/.lake/build/bin/repl --config examples/mathlib.toml
python3 -m annealer anneal examples/SumSq.lean --target sum_sq_ge -o examples/SumSq_annealed.lean \
    --project ~/dev/anealer_math --repl ~/dev/repl/.lake/build/bin/repl --config examples/mathlib.toml --steps 400
```

## The experiment it's built for

1. Take a proof humans already understand (`examples/Rev.lean`, or a Mathlib file).
2. `scramble` it: inline every lemma, leaving one monolithic proof full of nested `have`s.
3. `anneal` the scrambled file and compare the recovered structure to the original.
4. `probe` the result to see which lemmas are glue and which are ideas.

Once that works on known proofs, point it at one nobody understands.

## Invariants (checked before Lean ever sees a candidate)

- The target theorem's statement is unchanged.
- Non-theorem chunks (imports, `def`s, namespaces, comments) are byte-identical.
- No `sorry`, `admit`, `axiom`, `native_decide`, `set_option`, `decreasing_by`, `implemented_by`, `extern` or `unsafe` appears in any theorem.
- Then the kernel must accept the whole file, and output mentioning `declaration uses 'sorry'` counts as failure.

## Where it's most likely to break on real Lean

All of these work at the text level, and I couldn't compile them:

1. **`have` with binders.** Inlining produces `have app_nil (xs : List Nat) : app xs [] = xs := by …`. This should be valid Lean 4. If it isn't in your version, `inline_decl` in `moves.py` needs to switch to `∀`-statements plus `intro`.
2. **Aliases.** A fresh-name extract leaves `have h := @g`. Note the `@`, which avoids instantiating implicit arguments.
3. **Indentation.** Tactic blocks are re-indented by text rules (`proof.py: proof_to_lines`, `render_proof`). Odd layouts like `·` bullets, `<;>`, or `calc` spanning lines may produce bad indentation. Those moves will simply get rejected, but if *every* move on a file is rejected, look here first.
4. **Error detection.** `parse_lean_output` treats any `: error` line or a nonzero exit code as failure.
5. **Core `simp` power.** The toy assumes bare `simp` can't do induction. If it closes more than expected, stage 5 says so and the toy gets easier, but nothing breaks.

## Known limitations

- **Names.** References are matched as whole identifiers. Namespaced references (`Foo.bar` when the theorem is `bar` in `namespace Foo`) aren't handled, so moves involving them get rejected.
- **Speed.** `FileChecker` re-elaborates the whole file for every candidate, which is fine for the toy and slow for Mathlib. Use `--repl` or `--cache`. Incremental per-declaration checking would be the next real speedup.
- **Single-use lemmas.** The energy is roughly indifferent between a single-use `have` and a top-level lemma, except for the nesting penalty. Reuse is what really drives extraction. Choosing `w_nesting` is a modelling decision; it's in the config.
- **Glue lemmas.** Lemmas closed by `rfl` (like `app_nil_left`) get extracted rather than dissolved into their uses. `probe` labels them, but a future move could inline glue and automate it at the use site.
- **LLM proposals.** The LLM proposes whole-decl rewrites (`replace_decl`), checked by the same invariants and kernel. Enable it with `--llm 0.2` and `ANTHROPIC_API_KEY`; the default model is set in `config.py`. This is the only move that can generalize a lemma rather than just restructure.

## Layout

```
annealer/
  syntax.py    bracket-aware splitting, binders, identifiers, tokens
  proof.py     LeanFile / Decl / Have: exact round-trip parse of a .lean file
  moves.py     macro-moves + enumerate_moves
  energy.py    description-length energy
  anneal.py    Metropolis loop, tabu list, freezing, invariants
  checker.py   FileChecker, ReplChecker (experimental), MockChecker, cache
  scramble.py  scrambler + automation probe
  llm.py       Anthropic-API proposal distribution
  cli.py       command line
scripts/smoke.py   staged test against real Lean
examples/Rev.lean  toy target (core Lean only)
tests/             pytest suite, mock oracle, fake `lean` binary
```

## Mathlib setup

```bash
cd ~/dev
lake +leanprover-community/mathlib4:lean-toolchain new annealer_math math
cd annealer_math && lake exe cache get && lake build      # downloads prebuilt Mathlib

cd ~/dev && git clone https://github.com/leanprover-community/repl
cp annealer_math/lean-toolchain repl/lean-toolchain       # REPL must match the project's Lean
cd repl && lake build

cd ~/dev/lean-annealer
python3 scripts/smoke.py --project ~/dev/annealer_math --repl ~/dev/repl/.lake/build/bin/repl
```

## License

[MIT](./LICENSE) © 2026 James Couch
