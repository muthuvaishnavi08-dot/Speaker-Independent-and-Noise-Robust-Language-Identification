#!/usr/bin/env python3
"""
Test the system on YOUR OWN recordings and see exactly where it goes wrong.

Folder layout (language = folder name, any number of WAV/MP3/FLAC files per language, ideally from several people):
    my_recordings/tamil/clip1.wav, clip2.wav ...
    my_recordings/telugu/...        my_recordings/hindi/...        my_recordings/kannada/...     my_recordings/malayalam/...
    my_recordings/other/english1.wav ...                     (optional: languages we did NOT train; expected answer = 'other')

For every file it prints and saves: duration, how much speech was found, level, estimated SNR, the baseline and final
predictions WITH and WITHOUT silence trimming, and the independent second opinion (VoxLingua107) if speechbrain is installed.

Usage (from the streamlit_demo folder, models/ must be filled):
    python diagnose_recordings.py --folder my_recordings
    python diagnose_recordings.py --folder my_recordings --no-gate
    python diagnose_recordings.py --folder my_recordings --mock       # plumbing test only (random numbers!)
"""
import argparse
import csv
from pathlib import Path

import numpy as np

import lid_core as core

EXT = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".webm", ".mp4", ".wma", ".amr"}   # m4a etc. need ffmpeg
LABELS = core.LANGS + ["other"]


def find_files(folder):
    """every audio file below `folder`; its language is the first folder name on the way that is a language (or 'other')"""
    found, ignored = [], []
    for p in sorted(Path(folder).rglob("*")):
        if not p.is_file():
            continue
        parts = p.relative_to(folder).parts[:-1]
        lang = next((x.lower() for x in parts if x.lower() in LABELS), None)
        if p.suffix.lower() not in EXT:
            ignored.append((p, "file type not supported"))
        elif lang is None:
            ignored.append((p, "not inside a language folder (tamil, telugu, hindi, kannada, malayalam, other)"))
        else:
            found.append((lang, p))
    return found, ignored



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    ap.add_argument("--models", default="models")
    ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--out", default="diagnosis")
    a = ap.parse_args()
    folder = Path(a.folder)
    print(f"Looking for recordings in: {folder.resolve()}")
    if not folder.exists():
        print("This folder does not exist. Create it in the same place as this script and put one folder per language inside it.")
        return
    found, ignored = find_files(folder)
    if not found:
        print("\nNo usable audio files found.")
        shown = list(folder.iterdir())[:20]
        print("What is inside the folder:", [x.name for x in shown] if shown else "NOTHING (it is empty)")
        for p, why in ignored[:15]:
            print(f"  ignored: {p.relative_to(folder)}  ->  {why}")
        print("\nHow it should look:  my_recordings/tamil/clip1.wav   my_recordings/telugu/clip1.wav  ...")
        print("Supported types: " + ", ".join(sorted(EXT)) + "  (m4a/aac/opus/webm need ffmpeg: conda install -c conda-forge ffmpeg)")
        return
    counts = {}
    for l, _ in found:
        counts[l] = counts.get(l, 0) + 1
    print(f"Found {len(found)} audio files:", counts)
    for p, why in ignored[:10]:
        print(f"  ignored: {p.relative_to(folder)}  ->  {why}")
    out = Path(a.out); out.mkdir(exist_ok=True)
    if a.mock:
        systems, enc = {"Final": core.MockHead(1), "Baseline": core.MockHead(2)}, core.MockEncoder()
    else:
        m = Path(a.models)
        std = m / "standardization.npz"
        systems = {"Final": core.Head(m / "head_noise_cons_nap.pt", std), "Baseline": core.Head(m / "head_base.pt", std)}
        enc = core.Encoder(systems["Final"].layers)
    gate = None
    if not a.no_gate:
        try:
            gate = core.MockGate("agree") if a.mock else (core.Gate() if core.gate_available() else None)
        except Exception as e:                       # e.g. no internet / Windows permission problem: continue without the guard
            print(f"(the second-opinion model could not be loaded: {type(e).__name__}: {str(e)[:120]} -> continuing without it)")
            gate = None
        if gate is None:
            print("(no second opinion. To enable it: pip install speechbrain)")
    rows, labels = [], LABELS
    conf = {n: np.zeros((6, 6), int) for n in ("Final", "Final+trim")}
    for truth, f in found:
        try:
            audio, sr = core.decode_audio(f.read_bytes())
            x = core.to_16k_mono(audio, sr)
            q = core.audio_quality(x)
            xt, _, vi = core.speech_only(x)
            r_raw, r_trim = core.analyse(x, systems, enc), core.analyse(xt, systems, enc)
            g = gate.predict(xt) if gate else None
        except Exception as e:
            print("ERROR", f.name, "-", e)
            continue
        row = dict(file=f"{truth}/{f.name}", truth=truth, seconds=round(q["duration"], 1), speech_s=round(vi["speech_s"], 1),
                   level_dbfs=round(q["rms_db"], 0), snr_db=None if vi["snr_db"] is None else round(vi["snr_db"], 0))
        for nm, r in (("raw", r_raw), ("trim", r_trim)):
            for sysname in ("Baseline", "Final"):
                p = r["mean"][sysname]
                row[f"{sysname}_{nm}"] = f"{core.LANGS[int(p.argmax())]} ({100 * p.max():.0f}%)"
        pf = r_trim["mean"]["Final"]
        d = core.decide(pf, g)
        pred = "other" if d["status"] == "other" else core.LANGS[int(pf.argmax())]
        row["final_trim_decision"] = d["status"] if d["status"] != "ok" else pred
        row["second_opinion"] = "" if not g else "; ".join(f"{x['name']} {100 * x['prob']:.0f}%" for x in g[:2])
        rows.append(row)
        ti = labels.index(truth)
        conf["Final"][ti, int(r_raw["mean"]["Final"].argmax())] += 1
        conf["Final+trim"][ti, labels.index(pred)] += 1
        print(f"{row['file']:34s} {row['seconds']:5.1f}s speech {row['speech_s']:5.1f}s snr {row['snr_db']} | base {row['Baseline_trim']:16s}"
              f" final raw {row['Final_raw']:16s} final trim {row['Final_trim']:16s} | {row['final_trim_decision']:10s} | {row['second_opinion']}")
    if not rows:
        print("\nNone of the files could be read (see the ERROR lines above)."); return
    with open(out / "diagnosis.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("\n=== accuracy on your recordings (rows = true, columns = predicted) ===")
    for name, cm in conf.items():
        n_known = cm[:5].sum()
        print(f"\n{name}: {np.trace(cm[:5, :5])}/{n_known} correct on the five trained languages"
              + (f" | 'other' clips flagged as other: {cm[5, 5]}/{cm[5].sum()}" if cm[5].sum() else ""))
        print(" " * 11 + " ".join(f"{l[:6]:>7s}" for l in labels))
        for i, l in enumerate(labels):
            if cm[i].sum():
                print(f"{l:10s} " + " ".join(f"{cm[i, j]:7d}" for j in range(6)))
    print(f"\nSaved {out / 'diagnosis.csv'}")


if __name__ == "__main__":
    main()
