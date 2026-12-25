"""Pack the harness cells the analysis reads into a data bundle for download.

The bundle keeps the experiment archive's folder layout, so the analysis reads it unchanged once KILOBOT_CELLS points at
it. Only manifest.txt's files are copied, and two kinds are trimmed of data the analysis never reads.

  harness JSONs   the per-tick robot positions inside samples[].per_arena are dropped (final states and every
                  metric are kept, so render_eval.py can still draw the final frame but not the animation)
  probe logs      (*.probe.npz, one row per received message) the trajectory array is dropped. The credit-gate
                  cells (ev_06_credit_gate) keep every row and the 13 columns the toy-model calibration reads.
                  Elsewhere only the fused messages are used, so only those rows are kept, with the receiver's
                  error before and after for the listen-once cells (pb_01_listen_once).

With --logs only the credit-gate folder (ev_06_credit_gate/evals, about 720 MB) is packed, whole and untrimmed. That is
the optional second download. It unpacks over the first one and replaces its trimmed copies, and upstream/credits.py
and upstream/harm.py read it to recompute analysis.json and harm.json, which the default bundle already contains.

usage: python make_bundle.py OUT_DIR [--archive DIR] [--logs] [--tar]
  OUT_DIR     where the bundle is written (it must not exist)
  --archive   the experiment archive to read (default ../../data/experiments)
  --logs      pack the complete credit-gate probe logs instead of the bundle
  --tar       also write OUT_DIR.tar.gz (its top folder is always kilobot-gnn-cells)
"""
import argparse
import gzip
import io
import json
import os
import shutil
import tarfile
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOP = "kilobot-gnn-cells"
LOGS = "ev_06_credit_gate/evals/"
FULL_COLS = ["worker", "tick", "arena", "recv", "sender", "fused", "stopped",
             "claim_conf", "claim_err", "conf0", "err0", "ll0", "ll1"]


def trim_json(src, dst):
    d = json.load(open(src))
    if isinstance(d, dict):
        for s in d.get("samples") or []:
            for a in s.get("per_arena") or []:
                a.pop("pos", None)
    json.dump(d, open(dst, "w"), separators=(",", ":"))


def trim_probe(src, dst, keep_all, errors=False):
    z = np.load(src)
    fields = [str(f) for f in z["event_fields"]]
    ev = z["events"]
    if keep_all:
        cols = FULL_COLS
    else:
        ev = ev[(ev[:, fields.index("fused")] > 0.5) & (ev[:, fields.index("stopped")] < 0.5)]
        cols = ["fused", "stopped"] + (["err0", "err1"] if errors else [])
    save_npz(dst, events=ev[:, [fields.index(c) for c in cols]], event_fields=np.array(cols))


def save_npz(dst, **arrays):
    # np.savez_compressed with fixed timestamps, so the same input always gives the same bytes
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
        for name, arr in arrays.items():
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.asanyarray(arr), allow_pickle=False)
            info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, buf.getvalue())


def write_tar(src_dir, out_path):
    # a reproducible .tar.gz: sorted entries, no timestamps or owners, so its checksum only changes with its content
    def clean(ti):
        ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname = 0, 0, 0, "", ""
        ti.mode = 0o755 if ti.isdir() else 0o644
        return ti
    paths = {TOP: src_dir}
    for root, dirs, names in os.walk(src_dir):
        for n in dirs + names:
            full = os.path.join(root, n)
            paths[os.path.join(TOP, os.path.relpath(full, src_dir))] = full
    with open(out_path, "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz, \
            tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as t:
        for rel in sorted(paths):
            t.add(paths[rel], arcname=rel, recursive=False, filter=clean)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--archive", default=os.path.join(HERE, "..", "..", "data", "experiments"))
    ap.add_argument("--logs", action="store_true")
    ap.add_argument("--tar", action="store_true")
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit("%s exists" % a.out)
    if a.logs:
        listing = "credit_logs.txt"
        files = sorted(LOGS + f for f in os.listdir(os.path.join(a.archive, LOGS)) if f.endswith((".json", ".probe.npz")))
    else:
        listing = "manifest.txt"
        files = [l.strip() for l in open(os.path.join(HERE, listing)) if l.strip()]
    for rel in files:
        src, dst = os.path.join(a.archive, rel), os.path.join(a.out, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if a.logs:
            shutil.copy2(src, dst)
        elif rel.endswith(".probe.npz"):
            trim_probe(src, dst, keep_all=rel.startswith("ev_06_credit_gate/"),
                       errors=rel.startswith("pb_01_listen_once/"))
        elif rel.endswith(".json"):
            trim_json(src, dst)
        else:
            shutil.copy2(src, dst)
    with open(os.path.join(a.out, listing), "w") as f:
        f.write("".join(rel + "\n" for rel in files))
    print("wrote %d files to %s" % (len(files), a.out))
    if a.tar:
        write_tar(a.out, a.out.rstrip("/") + ".tar.gz")
        print("wrote", a.out.rstrip("/") + ".tar.gz")


if __name__ == "__main__":
    main()
