"""Run a harness cell again from the arguments it recorded.

Every cell JSON keeps the full argument list it was run with under "args". This rebuilds that command for the current
code and prints it, or runs it with --run. Paths are mapped to this repository, so a checkpoint is taken from the cell
bundle (or the local archive), and the held-out shapes from data/val_formations.

usage: python rerun_cell.py CELL.json [--out NEW.json] [--port P] [--run]
  CELL.json   a cell from the bundle, e.g. $KILOBOT_CELLS/pa_08_cpu_comparators/evals/o_silent_r1.json
  --out       where the new cell is written (default results/rerun/<name>.json under the repository)
  --run       run it (from python/) instead of only printing the command

Cells on --device cpu reproduce bit for bit on the same code. CUDA cells reproduce in distribution, not bit for bit.
Cells from before the wheel-slip task (phase174_t2) used options that may have changed since.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PYDIR = os.path.join(ROOT, "python")
sys.path.insert(0, os.path.join(PYDIR, "tools"))
_BUNDLE = os.path.join(HERE, "data", "kilobot-gnn-cells")   # where get_cells.sh unpacks the bundle
CELLS = os.path.abspath(os.environ.get("KILOBOT_CELLS") or
                        (_BUNDLE if os.path.isdir(_BUNDLE) else os.path.join(ROOT, "data", "experiments")))


def map_weights(w):
    for marker, prefix in (("/data/experiments/", ""), ("/results/tb/", "tensorboard_runs/")):
        if marker in w:
            return os.path.join(CELLS, prefix + w.split(marker, 1)[1])
    return w


def map_formations(f):
    if f.rstrip("/").endswith("bc_v2/val_formations"):
        return os.path.join(ROOT, "data", "val_formations")
    if "/data/experiments/" in f:               # the 200-robot cells use a pool of larger drawings, kept with the cells
        return os.path.join(CELLS, f.split("/data/experiments/", 1)[1])
    return f


def command(args, out, port):
    import eval_closed_loop
    ap = eval_closed_loop.build_parser()
    argv = [out]
    for act in ap._actions:
        if not act.option_strings or act.dest == "help" or act.dest not in args:
            continue
        v = args[act.dest]
        if act.dest == "weights" and v:
            v = map_weights(v)
        elif act.dest == "formations":
            v = map_formations(v)
        elif act.dest == "base_port" and port is not None:
            v = port
        if v is None:
            continue
        opt = act.option_strings[-1]
        if act.nargs == 0:                      # store_true / store_false
            if bool(v) != bool(act.const):
                continue
            argv.append(opt)
        elif isinstance(v, list) and not v:
            continue
        elif isinstance(v, list):
            for x in v:
                argv += [opt, str(x)]
        else:
            argv += [opt, str(v)]
    unknown = sorted(set(args) - {a.dest for a in ap._actions} - {"out"})
    return argv, unknown


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cell")
    ap.add_argument("--out", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--run", action="store_true")
    a = ap.parse_args()
    args = json.load(open(a.cell))["args"]
    out = os.path.abspath(a.out or os.path.join(ROOT, "results", "rerun", os.path.basename(a.cell)))
    argv, unknown = command(args, out, a.port)
    if unknown:
        print("note: options this code no longer has, ignored: %s" % ", ".join(unknown), file=sys.stderr)
    cmd = [sys.executable, "-u", "tools/eval_closed_loop.py"] + argv
    print("cd %s && %s" % (shlex.quote(PYDIR), " ".join(shlex.quote(c) for c in cmd)))
    if a.run:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        env = dict(os.environ)
        if args.get("device") == "cpu":
            env.setdefault("OMP_NUM_THREADS", "4")
            env.setdefault("MKL_NUM_THREADS", "4")
        sys.exit(subprocess.call(cmd, cwd=PYDIR, env=env))


if __name__ == "__main__":
    main()
