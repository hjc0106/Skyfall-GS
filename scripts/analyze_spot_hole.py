#!/usr/bin/env python3
"""Summarise spot_hole.py output: per-pair levels + paired deltas vs a common reference arm.

Usage: analyze_spot_hole.py IN.json OUT.md
Hole/spot values are fractions of the reference arm's content pixels; shown in percent.
"""
import json, statistics, sys, random
from pathlib import Path


def pct(x):
    return 100.0 * x


def summarise(vals):
    n = len(vals)
    s = sorted(vals)
    mean = sum(vals) / n
    return {
        "n": n,
        "mean_pct": pct(mean),
        "median_pct": pct(statistics.median(vals)),
        "max_pct": pct(s[-1]),
        "p95_pct": pct(s[min(n - 1, int(round(0.95 * (n - 1))))]),
        "n_frames_gt_0": sum(1 for v in vals if v > 0),
        "n_frames_gt_0p1pct": sum(1 for v in vals if v > 1e-3),
    }


def block_bootstrap_ci(deltas, block=10, reps=2000, seed=0):
    rnd = random.Random(seed)
    n = len(deltas)
    nb = (n + block - 1) // block
    means = []
    for _ in range(reps):
        acc = []
        for _ in range(nb):
            start = rnd.randrange(n)
            for j in range(block):
                acc.append(deltas[(start + j) % n])
        means.append(sum(acc) / len(acc))
    means.sort()
    return means[int(0.025 * reps)], means[int(0.975 * reps)]


def main():
    src = Path(sys.argv[1]); dst = Path(sys.argv[2])
    data = json.loads(src.read_text())
    pairs = list(data)
    lines = ["# hole / spot check (300 orbit frames, r328_e17)", "",
             "Fractions are of the reference arm's content pixels, shown in percent.", "",
             "| pair | hole mean % | hole max % | hole frames >0.1% | spot mean % | spot max % | spot frames >0.1% | spot14 mean % |",
             "|---|---|---|---|---|---|---|---|"]
    rows = {}
    for k in pairs:
        v = data[k]
        h, s, s14 = v["hole"], v["spot"], v["spot14"]
        rows[k] = {"hole": summarise(h), "spot": summarise(s), "spot14": summarise(s14)}
        r = rows[k]
        lines.append("| %s | %.4f | %.4f | %d | %.4f | %.4f | %d | %.4f |" % (
            k, r["hole"]["mean_pct"], r["hole"]["max_pct"], r["hole"]["n_frames_gt_0p1pct"],
            r["spot"]["mean_pct"], r["spot"]["max_pct"], r["spot"]["n_frames_gt_0p1pct"],
            r["spot14"]["mean_pct"]))
    for ref in sorted({k.split("|")[1] for k in pairs}):
        fam = [k for k in pairs if k.split("|")[1] == ref]
        if len(fam) < 2:
            continue
        base = next((k for k in fam if k.split("|")[0] in ("baseline138080", "baseline")), fam[0])
        lines += ["", "Paired deltas vs " + base + " (same reference arm " + ref + "; per-frame, 300 frames, blocks of 10):", "",
                  "| model | hole delta % (mean, 95% CI) | spot delta % (mean, 95% CI) | frames with hole delta >0 |",
                  "|---|---|---|---|"]
        for k in fam:
            if k == base:
                continue
            out = {}
            for metric in ("hole", "spot"):
                d = [a - b for a, b in zip(data[k][metric], data[base][metric])]
                lo, hi = block_bootstrap_ci(d)
                out[metric] = (pct(sum(d) / len(d)), pct(lo), pct(hi))
            lines.append("| %s | %+.4f [%+.4f, %+.4f] | %+.4f [%+.4f, %+.4f] | %d/300 |" % (
                k.split("|")[0], out["hole"][0], out["hole"][1], out["hole"][2],
                out["spot"][0], out["spot"][1], out["spot"][2],
                sum(1 for a, b in zip(data[k]["hole"], data[base]["hole"]) if a - b > 0)))
    dst.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
