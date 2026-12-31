# oleaner

> ## What this is not
>
> - **It is not a result about Navier-Stokes, Beale-Kato-Majda, or any open problem.** The files under `examples/navier_stokes/` are toy arithmetic on lists of natural numbers with physics-sounding names. They prove nothing about fluid equations.
> - **It has not been shown to shorten real proofs in a meaningful way.** On the toy files, the whole energy drop is matched by deleting lemmas that nothing uses. On the three real Mathlib files tried, the changes were 14 lines out of 115, 4 out of 97 and 1 out of 142.
> - **"Energy" is not proof length.** It is this tool's own score. A lower score is not evidence of a better proof.
> - **It is not shown to be fast.** There are no logs of GPU speedups, multi-machine runs or cluster runs. In the one benchmark that was rerun, the GPU path was slower than plain NumPy.
> - **It is not a verified tool.** Lean checks each output file. Nothing checks the tool itself, and Lean accepting a file says nothing about whether the change was worth making.
>
> What it is: an experimental simulated-annealing loop that rewrites Lean 4 proofs with text-level moves and keeps only candidates Lean accepts. Results so far are small.

> **What is checked.** The annealer accepts a candidate only after Lean (`lean`, `lake env lean` or the REPL) accepts the whole file with exit code 0, no errors and no `sorry` warning, and after a text-level check that the target theorem's statement is unchanged and no forbidden token appears. That is a check on each output file. It is not a proof that the tool is correct. With `protect_public` off (the default), other theorems in the file can be changed or deleted.

**What has been run, and what has not.** Details and commands are in [verification/KERNEL_VERIFICATION_RECEIPTS.md](verification/KERNEL_VERIFICATION_RECEIPTS.md).

- Five small Mathlib inputs built around one inequality: [examples/stress/RESULTS.md](examples/stress/RESULTS.md). A shared lemma is found in three of five. Rerun on 2026-12-30 with identical output.
- Three files from a public Mathlib project, with recorded runs: 115 lines to 101, 97 to 93 and 142 to 141. Existing public theorems keep their signatures, but the third output adds a new public theorem, `hsq`. See section 5 of the receipts.
- [examples/navier_stokes/](examples/navier_stokes/README.md) holds toy `List Nat` files. They prove nothing about Navier-Stokes or Beale-Kato-Majda, and their energy drop is fully explained by deleting unused lemmas.
- The optional GPU prefilter (`annealer/gpgpu.py`) runs, but in the one benchmark rerun it was slower than the plain NumPy fallback. There are no logs of multi-machine or cluster runs.

Simulated annealing over Lean 4 proofs, where every accepted state has been checked by Lean. The aim is to move a proof toward a shorter, more structured form. (See [owl/product.md](owl/product.md) for the design notes. Parts of those notes describe plans, not code.)

The idea: once a proof is fully checked, the remaining question is *why* it
works. Collapse everything that standard automation can close, extract
everything that's reused, and see what's left. The working guess is that the
steps no tactic can discharge are where the idea lives. That guess has only
been tried on the small examples in this repository.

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

| Part | State (as of 2026-12-30) |
|---|---|
| Parser, moves, energy, annealer, freezing, invariants, CLI | 74 pytest tests, all passing or skipped. Most run against the mock kernel, not Lean. Two tests call real `lean` and are skipped if it is missing. No test runs Mathlib. |
| End to end on Core Lean (`examples/Rev.lean`) | `scripts/smoke.py` passes all six stages on Lean 4.37.1. |
| Mathlib (`FileChecker`, `ReplChecker`) | `scripts/stress.py` rerun on Lean 4.33.1 with Mathlib `0df444a` and `leanprover-community/repl`. Output identical to the committed `RESULTS.md`. Beyond that, three upstream files have been tried (see receipts). |
| Parser round trip | `LeanFile.parse(src).render() == src` held for 4,930 of 4,930 `.lean` files in two public repositories when rerun on this machine. The repository has no script or log for this. A round trip shows nothing is lost. It does not show that theorems were split correctly. |
| GPU prefilter (`@ocompute.omnijit`) | 16 tests pass with `ocompute` on the path (3 are skipped without it). In `scripts/benchmark_gpgpu.py` the Metal backend was slower than the NumPy fallback. Not shown to speed up any real run. `cross-compile` emits CUDA, WGSL and JS source through `ocompute`. None of that output has been run. |
| Multi-machine dispatch (`cluster_dispatch.py`) | The oBorg client is tested against a local stand-in server. The LAN SSH checker has no test that runs it. No run on a second machine is recorded. |
| LLM proposer | Request/parse path tested with a fake client; never called the real API |

The mock kernel (`tests/toy_oracle.py`) is a crude imitation of Lean. It
checks name resolution and which statements `rfl` closes. Passing it proves
the plumbing works, not that the generated Lean is valid. That's what the
smoke test is for.

## Quick start

```bash
pip install -e '.[dev]'          # add [llm] for the LLM proposer
pip install numpy                # needed by annealer/gpgpu.py and its tests; not listed in pyproject.toml
pytest -q                        # 74 tests at this commit; the ones that need `lean` or `ocompute` skip without them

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
python -m annealer anneal FILE --target T -o OUT.lean [--steps N] [--seed K] [--llm 0.2] [--reheat N]
python -m annealer explode FILE --target T -o OUT.lean [--check]   # inline lemmas, split rw lists, hoist haves
python -m annealer cross-compile [--out-dir DIR]                   # needs ocompute; writes generated kernel sources
python -m annealer dag-audit DIR [--min-tokens N]                  # Dual-Oracle cross-file import-DAG clone & LCA audit
```

Common flags:

- `--project DIR` checks through `lake env lean` inside a Lake project. You need this for Mathlib. Omit it for core-only files.
- `--cache c.json` persists kernel results across runs.
- `--config X.toml` loads weights, tactics and the schedule. See `examples/mathlib.toml`.
- `--repl PATH/TO/repl` uses the REPL checker (experimental). It loads imports once, so each check avoids the import cost. See "Mathlib setup" below.
- `--gpgpu`, `--via`, `--replicas`, `--workers`, `--top-k`, `--oborg-url` select the parallel-tempering path in `cluster_dispatch.py`. It needs `numpy`, and `ocompute` for anything other than the NumPy fallback.
- `--reheat N` (or `reheat_cycles` in the config file) runs up to N explode-and-recontract cycles once moves and restarts run out. The best proof so far is kept. It does nothing if the step limit is reached first, and it cannot be used with `--gpgpu`. With `protect_public` a cycle is skipped, and logged, when it would remove a public theorem.
- `protect_public = true` in the config file keeps every non-private theorem and its statement. There is no command-line flag for it. It does not stop the annealer from adding new public theorems.

`anneal` writes `OUT.jsonl` next to the output. It has one record per step:
the move, the outcome (`accepted` / `kernel` / `metropolis` / `invariant`),
the energy, the theorem list, and freeze events.

## Example 2: a flat proof (`examples/SumSq.lean`)

`ab + bc + ca ≤ a² + b² + c²` with the same argument pasted inline three
times. The textbook structure is one lemma, `2xy ≤ x² + y²`, used three
times. Run it against Mathlib:

```bash
python3 -m annealer probe  examples/SumSq.lean --project ~/dev/annealer_math \
    --repl ~/dev/repl/.lake/build/bin/repl --config examples/mathlib.toml
python3 -m annealer anneal examples/SumSq.lean --target sum_sq_ge -o examples/SumSq_annealed.lean \
    --project ~/dev/annealer_math --repl ~/dev/repl/.lake/build/bin/repl --config examples/mathlib.toml --steps 400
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

This list was written before the code had been run on real Lean. Since then `scripts/smoke.py` stage 3 passes on Lean 4.37.1 for `examples/Rev.lean`, which covers items 1 and 2 on that one file. The list is kept as the first places to look when moves fail on other files:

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
- **LLM proposals.** The LLM proposes whole-decl rewrites (`replace_decl`), checked by the same invariants and kernel. Enable it with `--llm 0.2` and `ANTHROPIC_API_KEY`; the default model is set in `config.py`. It is the only move that can restate a lemma freely. The rule-based `generalize` move only abstracts over variables.

## Layout

```
annealer/
  syntax.py            bracket-aware splitting, binders, identifiers, tokens
  proof.py             LeanFile / Decl / Have: exact round-trip parse of a .lean file
  normal.py            statement shapes modulo renaming and AC of + and *
  moves.py             macro-moves + enumerate_moves
  energy.py            description-length energy
  anneal.py            Metropolis loop, tabu list, freezing, invariants
  explode.py           inline lemmas, split rw lists, hoist haves (used by --reheat)
  checker.py           FileChecker, ReplChecker (experimental), MockChecker, cache
  scramble.py          scrambler + automation probe
  llm.py               Anthropic-API proposal distribution
  gpgpu.py             optional ocompute/NumPy candidate prefilter and scoring
  cluster_dispatch.py  parallel-tempering annealer and multi-worker checker (--gpgpu)
  bitvector_file.py    simultaneous multi-theorem bitvector compactor and deletion baseline
  spectral_dag.py      Fiedler normalized-Laplacian DAG cut and alpha-normalized clone scan
  cross_file_dag.py    Stage-2 cross-file import-DAG anti-unification, LCA solver, and transactional verifier
  cli.py               command line
scripts/smoke.py            staged test against real Lean
scripts/stress.py           five Mathlib inputs, writes examples/stress/RESULTS.md
scripts/benchmark_gpgpu.py  timing script for the prefilter
examples/Rev.lean           toy target (core Lean only)
examples/navier_stokes/     toy List Nat files (not about Navier-Stokes)
verification/               Lean outputs and reproduction notes
owl/                        design notes, partly plans
tests/                      pytest suite, mock oracle, fake `lean` binary
```

## Mathlib setup

```bash
cd ~/dev
lake +leanprover-community/mathlib4:lean-toolchain new annealer_math math
cd annealer_math && lake exe cache get && lake build      # downloads prebuilt Mathlib

cd ~/dev && git clone https://github.com/leanprover-community/repl
cp annealer_math/lean-toolchain repl/lean-toolchain       # REPL must match the project's Lean
cd repl && lake build

cd ~/dev/oleaner
python3 scripts/smoke.py --project ~/dev/annealer_math --repl ~/dev/repl/.lake/build/bin/repl
```

## License

[MIT](./LICENSE) © 2026 James Couch
