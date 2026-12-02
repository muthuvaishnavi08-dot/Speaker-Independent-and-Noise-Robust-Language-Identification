#!/usr/bin/env python3
"""
How much does accuracy vary from speaker to speaker?  (answers: "why did MY voice fail when the average is 89%?")

Reads preds.npz written by 09_train_aug.py (folder final3) and prints, for every language, the accuracy of each
TEST speaker (mean over the 5 training seeds): minimum, 10th percentile, median, maximum, and how many speakers
fall below 70% / 80%. A single live speaker is one draw from this distribution.

Usage:  python 15_speaker_variability.py --preds final3/preds.npz [--variant noise_cons_nap] [--cond clean]
"""
import argparse
import numpy as np

LANGS = ["hindi", "kannada", "malayalam", "tamil", "telugu"]


def per_speaker(P, variant, s, c):
    y, spk = P[f"y|{s}|{c}"], P[f"spk|{s}|{c}"]
    keys = [k for k in P.files if k.startswith(f"{variant}|") and k.endswith(f"|{s}|{c}")]
    if not keys:
        return None
    ok = np.mean([(P[k] == y) for k in keys], axis=0)               # mean over seeds, per segment
    out = {}
    for sp in np.unique(spk):
        m = spk == sp
        out[str(sp)] = (int(y[m][0]), float(ok[m].mean()), int(m.sum()))
    return out


def report(P, variant, s, c):
    r = per_speaker(P, variant, s, c)
    if r is None:
        print(f"{variant}: not found for {s}/{c}")
        return
    print(f"\n{variant}  |  {s} / {c}  |  {len(r)} speakers")
    print(f"{'language':10s} {'speakers':>8s} {'min':>6s} {'p10':>6s} {'median':>7s} {'max':>6s} {'<70%':>6s} {'<80%':>6s}")
    allv = []
    for k, l in enumerate(LANGS):
        v = np.array([a for (lang, a, n) in r.values() if lang == k]) * 100
        if len(v) == 0:
            continue
        allv += list(v)
        print(f"{l:10s} {len(v):8d} {v.min():6.1f} {np.percentile(v, 10):6.1f} {np.median(v):7.1f} {v.max():6.1f} "
              f"{(v < 70).sum():6d} {(v < 80).sum():6d}")
    v = np.array(allv)
    print(f"{'all':10s} {len(v):8d} {v.min():6.1f} {np.percentile(v, 10):6.1f} {np.median(v):7.1f} {v.max():6.1f} {(v < 70).sum():6d} {(v < 80).sum():6d}")
    worst = sorted(((a, sp, LANGS[lang]) for sp, (lang, a, n) in r.items()))[:5]
    print("lowest 5 speakers:", ", ".join(f"{l} spk {sp}: {100 * a:.0f}%" for a, sp, l in worst))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--variant", nargs="+", default=["base", "noise_cons_nap"])
    ap.add_argument("--set", default="test_clean")
    ap.add_argument("--cond", default="clean")
    a = ap.parse_args()
    P = np.load(a.preds)
    for v in a.variant:
        report(P, v, a.set, a.cond)
