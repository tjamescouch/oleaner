"""Command line: `python -m annealer <command> ...`"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .anneal import Annealer
from .checker import FileChecker, ReplChecker
from .config import Config
from .energy import energy
from .proof import Decl, LeanFile, iter_have_depths, parse_haves
from .scramble import probe, scramble


def _checker(args, cfg: Config, f: LeanFile | None = None):
    project = Path(args.project) if args.project else None
    cache = Path(args.cache) if getattr(args, "cache", None) else None
    if getattr(args, "repl", None):
        if project is None or f is None:
            sys.exit("--repl needs --project")
        header = ""
        for c in f.chunks:
            if isinstance(c, Decl):
                break
            header += c
        return ReplChecker(project, header, Path(args.repl), cfg.check_timeout, cache)
    return FileChecker(project, cfg.check_timeout, cache)


def cmd_parse(args):
    f = LeanFile.parse(Path(args.file).read_text())
    assert f.render() == Path(args.file).read_text(), "round-trip failed"
    for c in f.chunks:
        if isinstance(c, Decl):
            lines = c.tactic_lines()
            print(f"theorem {c.name}  [{ 'tactic' if lines is not None else 'term'}]  :{c.binders_and_type()[1][:70]}")
            if lines is not None:
                for h, depth in iter_have_depths(lines):
                    print(f"    {'  ' * depth}have {h.name} : {h.type[:60]}")
        else:
            first = c.strip().split("\n")[0][:60]
            if first:
                print(f"(raw) {first}")


def cmd_score(args):
    cfg = Config.load(args.config)
    f = LeanFile.parse(Path(args.file).read_text())
    e = energy(f, cfg)
    print(json.dumps({**e.__dict__, "total": e.total}, indent=2))


def cmd_explode(args):
    from .explode import explode
    cfg = Config.load(args.config)
    f = LeanFile.parse(Path(args.file).read_text())
    checker = _checker(args, cfg, f) if args.check else None
    out = explode(f, args.target, checker, verbose=print)
    Path(args.out).write_text(out.render())
    print(f"wrote {args.out}: {len(out.decls())} theorem(s), E={energy(out, cfg).total:.1f}")
    if checker:
        r = checker.check(out.render())
        print("exploded file", "CHECKS" if r.ok else f"FAILS: {r.errors[:2]}")
        checker.close()

def cmd_scramble(args):
    cfg = Config.load(args.config)
    f = LeanFile.parse(Path(args.file).read_text())
    checker = _checker(args, cfg, f) if args.check else None
    out = scramble(f, args.target, checker)
    Path(args.out).write_text(out.render())
    print(f"wrote {args.out}: {len(out.decls())} theorem(s), E={energy(out, cfg).total:.1f}")
    if checker:
        r = checker.check(out.render())
        print("scrambled file", "CHECKS" if r.ok else f"FAILS: {r.errors[:2]}")
        checker.close()


def cmd_probe(args):
    cfg = Config.load(args.config)
    f = LeanFile.parse(Path(args.file).read_text())
    checker = _checker(args, cfg, f)
    base = checker.check(f.render())
    if not base.ok:
        sys.exit(f"input file does not check: {base.errors[:3]}")
    for r in probe(f, checker, cfg.tactics):
        tag = f"glue  (closed by {r.closed_by})" if r.closed_by else "IDEA"
        print(f"{r.name:30s} {r.tokens:5d} tok   {tag}")
    checker.close()


def cmd_anneal(args):
    cfg = Config.load(args.config)
    if args.steps:
        cfg.steps = args.steps
    if args.seed is not None:
        cfg.seed = args.seed
    if getattr(args, 'reheat', None) is not None:
        cfg.reheat_cycles = args.reheat
    proposer = None
    if args.llm:
        from .llm import LLMProposer
        cfg.llm_prob = args.llm
        proposer = LLMProposer(cfg.llm_model, cfg.llm_max_tokens)
    f = LeanFile.parse(Path(args.file).read_text())
    checker = _checker(args, cfg, f)
    base = checker.check(f.render())
    if not base.ok:
        sys.exit(f"input file does not check: {base.errors[:3]}")
    log = Path(args.log) if args.log else Path(args.out).with_suffix(".jsonl")
    a = Annealer(f, args.target, checker, cfg, proposer, log)
    print(f"start E={a.E:.1f}  decls={f.names()}")

    def progress(i, a):
        print(f"  step {i:4d}  T={a.temperature(i):5.2f}  E={a.E:7.1f}  best={a.best_E:7.1f}  "
              f"decls={len(a.state.decls())}  frozen={len(a.frozen)}  "
              f"kernel={a.checker.calls} (+{a.checker.hits} cached)")

    best = a.run(progress)
    checker.close()
    Path(args.out).write_text(best.render())
    s = a.stats
    print(f"done. best E={a.best_E:.1f}  accepted={s.accepted} kernel_rejects={s.kernel_rejects} "
          f"metropolis_rejects={s.metropolis_rejects} invariant_rejects={s.invariant_rejects}")
    print(f"wrote {args.out}  (log: {log})")
    print("final theorems:", best.names())


def main(argv=None):
    p = argparse.ArgumentParser(prog="annealer", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, needs_target=False):
        sp.add_argument("file")
        sp.add_argument("--config")
        sp.add_argument("--project", help="Lake project root (omit for bare `lean`, core-only files)")
        sp.add_argument("--cache", help="JSON cache of kernel results")
        sp.add_argument("--repl", metavar="REPL_BIN",
                        help="path to a built leanprover-community/repl binary (experimental, faster)")
        if needs_target:
            sp.add_argument("--target", required=True)

    sp = sub.add_parser("parse", help="show how the file is chunked (debugging)")
    sp.add_argument("file")
    sp.set_defaults(fn=cmd_parse)

    sp = sub.add_parser("score", help="print the energy breakdown")
    sp.add_argument("file")
    sp.add_argument("--config")
    sp.set_defaults(fn=cmd_score)

    sp = sub.add_parser("explode", help="melt lemmas, shatter multi-rewrites, and hoist nested haves")
    common(sp, True)
    sp.add_argument("-o", "--out", required=True)
    sp.add_argument("--check", action="store_true", help="kernel-check each explosion step")
    sp.set_defaults(fn=cmd_explode)

    sp = sub.add_parser("scramble", help="inline every lemma into the target")
    common(sp, True)
    sp.add_argument("-o", "--out", required=True)
    sp.add_argument("--check", action="store_true", help="kernel-check each inlining step")
    sp.set_defaults(fn=cmd_scramble)

    sp = sub.add_parser("probe", help="label each theorem glue (automation closes it) or IDEA")
    common(sp)
    sp.set_defaults(fn=cmd_probe)

    sp = sub.add_parser("anneal", help="run the annealer")
    common(sp, True)
    sp.add_argument("-o", "--out", required=True)
    sp.add_argument("--steps", type=int)
    sp.add_argument("--seed", type=int)
    sp.add_argument("--log")
    sp.add_argument("--reheat", type=int, help="explode-and-recontract cycles when stuck at local minima")
    sp.add_argument("--llm", type=float, default=0.0, metavar="P",
                    help="fraction of proposals from the LLM (needs ANTHROPIC_API_KEY)")
    sp.set_defaults(fn=cmd_anneal)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
