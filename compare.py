"""Paired AUC intervals and Holm-adjusted Wald tests with whole-learner resampling."""

import argparse
import json
from pathlib import Path
from hashlib import sha256

import numpy as np
from numba import njit
from scipy.stats import norm
from prepare import jsonl


def predictions(path):
    entries = {}
    for r in jsonl(path):
        key = (str(r["id"]), str(r.get("session", "")), int(r["turn"]))
        if key in entries:
            raise ValueError(f"Duplicate event {key} in {path}")
        y, p = r["y"], float(r["p"])
        if y not in (0, 1) or not np.isfinite(p) or not 0 <= p <= 1:
            raise ValueError(f"Invalid prediction in {path}")
        entries[key] = (int(y), p)
    if not entries:
        raise ValueError(f"Empty file {path}")
    return entries


@njit(cache=True)
def weighted_auc(groups, y, ties, w):
    correct = 0.0
    neg = 0.0
    pos = 0.0
    ng = 0.0
    pg = 0.0
    for i in range(len(y)):
        v = w[groups[i]]
        if y[i]:
            pg += v
        else:
            ng += v
        if ties[i]:
            correct += pg * (neg + 0.5 * ng)
            pos += pg
            neg += ng
            pg = 0.0
            ng = 0.0
    return correct / (pos * neg) if pos and neg else np.nan


def layout(keys, values, groupids):
    p = np.array([values[k][1] for k in keys])
    order = np.argsort(p, kind="stable")
    scores = p[order]
    ties = np.r_[scores[1:] != scores[:-1], True]
    y = np.array([values[keys[i]][0] for i in order], dtype=np.int8)
    return groupids[order], y, ties


def calculate(spec, reps, seed, base):
    names = list(spec["systems"])
    ref = spec["reference"]
    runs = []
    clusters = {}
    events = {}
    if ref not in names or len(names) < 2:
        raise ValueError("Supply a reference and at least one comparator")
    paths = list(spec["systems"].values())
    if not paths[0] or any(len(p) != len(paths[0]) for p in paths):
        raise ValueError("Unequal replicate counts")
    strata = spec.get("strata", list(range(len(paths[0]))))
    if len(strata) != len(paths[0]):
        raise ValueError("Expected one stratum per replicate")
    for j, stratum in enumerate(strata):
        first = predictions(base / paths[0][j])
        keys = sorted(first)
        labels = [first[k][0] for k in keys]
        digest = sha256()
        for key, label in zip(keys, labels):
            digest.update(json.dumps((key, label), separators=(",", ":")).encode())
        if digest.digest() != events.setdefault(stratum, digest.digest()):
            raise ValueError(
                "Repeated seeds in a stratum must use identical events and labels"
            )
        learners = sorted({k[0] for k in keys})
        lookup = {uid: i for i, uid in enumerate(learners)}
        if stratum in clusters and learners != clusters[stratum]:
            raise ValueError("Shared resampling stratum needs the same learners")
        clusters[stratum] = learners
        groups = np.array([lookup[k[0]] for k in keys], dtype=np.int64)
        ordered = [layout(keys, first, groups)]
        for files in paths[1:]:
            pred = predictions(base / files[j])
            if pred.keys() != first.keys() or any(
                pred[k][0] != v for k, v in zip(keys, labels)
            ):
                raise ValueError("Unpaired predictions")
            ordered.append(layout(keys, pred, groups))
        runs.append((stratum, ordered))

    def auc(w):
        return np.mean(
            [
                [weighted_auc(*series, w[k]) for series in layouts]
                for k, layouts in runs
            ],
            axis=0,
        )

    ones = {k: np.ones(len(ids), dtype=np.int64) for k, ids in clusters.items()}
    point = auc(ones)
    if not np.isfinite(point).all():
        raise ValueError("A replicate has only one outcome class")
    rng = np.random.default_rng(seed)
    boot = []
    attempts = 0
    while len(boot) < reps and attempts < max(100, reps * 20):
        attempts += 1
        weights = {
            k: np.bincount(rng.integers(0, len(v), len(v)), minlength=len(v))
            for k, v in clusters.items()
        }
        row = auc(weights)
        if np.isfinite(row).all():
            boot.append(row)
    if len(boot) < max(2, reps):
        raise ValueError("Too few valid draws")
    boot = np.array(boot)
    ri = names.index(ref)
    result = []
    for j, name in enumerate(names):
        if j == ri:
            continue
        delta = point[ri] - point[j]
        draws = boot[:, ri] - boot[:, j]
        se = draws.std(ddof=1)
        p = float(2 * norm.sf(abs(delta) / se)) if se > 0 else float(delta == 0)
        result.append(
            {
                "reference": ref,
                "comparator": name,
                "reference_auc": point[ri],
                "comparator_auc": point[j],
                "delta": delta,
                "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
                "se": se,
                "p": p,
                "valid_resamples": len(boot),
            }
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resamples", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    results = []
    for family, s in json.loads(args.spec.read_text()).items():
        for r in calculate(s, args.resamples, args.seed, args.spec.parent):
            results.append({"dataset": family, **r})
    prev = 0.0
    for i, r in enumerate(sorted(results, key=lambda e: e["p"])):
        prev = max(prev, min(1.0, (len(results) - i) * r["p"]))
        r["p_holm"] = prev
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
