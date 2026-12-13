"""Held-out drift, plasticity, retention, spectral selectivity and online timing."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.sparse.csgraph import shortest_path

from bundle import gpu
from run import load, restore, measure
from session import Session


def exclusions(ds, expert):
    if expert is None:
        return ds["prox"].numpy() >= 0.02
    ids = {name: i for i, name in enumerate(ds["skills"])}
    edges = np.zeros((len(ids), len(ids)), dtype=bool)
    with expert.open(encoding="utf-8-sig", newline="") as src:
        for row in csv.DictReader(src):
            if row["source"] in ids and row["target"] in ids:
                edges[ids[row["source"]], ids[row["target"]]] = True
    if not edges.any():
        raise ValueError("No expert edges matched the bundle")
    reach = np.isfinite(shortest_path(edges, directed=True, unweighted=True))
    return reach | reach.T


@torch.no_grad()
def at(model, state, t, q, sid):
    w = model.enter(state, torch.tensor([t], device="cuda"))
    return model.readout(
        w, torch.tensor([q], device="cuda"), torch.tensor([sid], device="cuda")
    )["p"].item()


def stability(model, ds, streams, args):
    excluded = exclusions(ds, args.expert)
    sets = ds["sets"]
    scored = defaultdict(list)
    shift = []
    matched_shift = []
    gap = defaultdict(list)
    probes = {}
    for s in ds["sequences"]:
        if s["split"] != "train":
            continue
        for q, k in zip(s["q"], s["set"]):
            if len(sets[k]) == 1:
                probes.setdefault(sets[k][0], (int(q), int(k)))
    for s in streams:
        learner = Session(model)
        last = {}
        active = set()
        pending = {}
        for i, (q, k, t, y, tag) in enumerate(
            zip(s["q"], s["set"], s["t"], s["y"], s["tag"])
        ):
            q, k, t, y = int(q), int(k), float(t), int(y)
            keys = set(sets[k])
            start = i >= args.warm and (i - args.warm) % args.burst == 0
            if start:
                before = learner.state
                entry_time = t
                active = set()
            turn = learner.predict(q, k, t)
            p = turn.reading["p"].item()
            if s["timed"]:
                previous = [last[c] for c in keys if c in last]
                if previous:
                    idx = int(
                        np.searchsorted([1, 24, 168], t - max(previous), side="right")
                    )
                    gap[("lt_1h", "1h_1d", "1d_1w", "ge_1w")[idx]].append((y, p))
            for c in keys:
                last[c] = t
            for name, (mask, deadline) in list(pending.items()):
                if i > deadline:
                    del pending[name]
                elif (
                    all(mask[c] for c in keys)
                    if name == "unrelated"
                    else any(mask[c] for c in keys)
                ):
                    scored[name].append((y, p))
                    del pending[name]
            learner.observe(y, int(tag))
            if i < args.warm:
                continue
            active.update(keys)
            if (i - args.warm + 1) % args.burst:
                continue
            distant = ~excluded[list(active)].any(axis=0)
            distant[list(active)] = False
            eligible = [c for c in sorted(probes) if distant[c]]
            if eligible:
                # Deterministic probes and identical clocks across checkpoints.
                rng = np.random.default_rng(
                    np.random.SeedSequence([args.seed, i, len(s["q"])])
                )
                for c in rng.choice(
                    eligible, min(len(eligible), args.probes), replace=False
                ):
                    qi, si = probes[c]
                    after = at(model, learner.state, t, qi, si)
                    shift.append(abs(after - at(model, before, entry_time, qi, si)))
                    matched_shift.append(abs(after - at(model, before, t, qi, si)))
            same = np.zeros(len(distant), bool)
            same[list(active)] = True
            pending = {
                "unrelated": (distant, i + args.burst),
                "same_kc": (same, i + args.burst),
            }

    def stats(pairs):
        return measure(*zip(*pairs)) if pairs else {"n": 0, "auc": None}

    return {
        "drift_pairs": len(shift),
        "mean_absolute_shift": float(np.mean(shift)) if shift else None,
        "clock_matched_absolute_shift": float(np.mean(matched_shift))
        if matched_shift
        else None,
        "post_burst": {k: stats(scored[k]) for k in ("same_kc", "unrelated")},
        "same_skill_gap": {
            k: stats(gap[k]) for k in ("lt_1h", "1h_1d", "1d_1w", "ge_1w")
        },
    }


@torch.no_grad()
def spectrum(model):
    keys = model.canonical()
    active = []
    off = []
    for sid, kcs in enumerate(model.sets):
        if len(kcs) != 1:
            continue
        k = kcs[0]
        P = model.bank.get(torch.tensor([sid]))[0]
        gain = torch.linalg.vector_norm(keys @ P, dim=1)
        active.append(gain[k])
        off.append(gain[model.prox[k] < 0.02])
    others = torch.cat(off)
    return {
        "active_gain_mean": torch.stack(active).mean().item(),
        "distant_pairs": others.numel(),
        "distant_gain_median": others.median().item() if others.numel() else None,
    }


def timing(model, streams, args):
    learner = Session(model)
    size = sum(v.element_size() * v.numel() for v in learner.state)
    result = {}
    longest = max(streams, key=lambda s: len(s["q"]))
    for length in args.lengths:
        if length <= 0:
            raise ValueError("History lengths must be positive")
        learner = Session(model)

        def step(j):
            i = j % len(longest["q"])
            learner.predict(int(longest["q"][i]), int(longest["set"][i]), float(j))
            learner.observe(int(longest["y"][i]), int(longest["tag"][i]))

        for j in range(length + args.warm):
            step(j)
        times = []
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for j in range(args.steps):
            now = perf_counter()
            step(j + length + args.warm)
            torch.cuda.synchronize()
            times.append((perf_counter() - now) * 1000)
        result[length] = {
            "mean_ms": float(np.mean(times)),
            "p95_ms": float(np.percentile(times, 95)),
            "updates_per_second": 1000 / float(np.mean(times)),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        }
    return {
        "device": torch.cuda.get_device_name(),
        "state_bytes": size,
        "lengths": result,
        "timed_updates": args.steps,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["stability", "spectrum", "timing"])
    for k in ("bundle", "checkpoint", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--expert", type=Path)
    p.add_argument("--burst", type=int, default=20)
    p.add_argument("--warm", type=int)
    p.add_argument("--probes", type=int, default=10)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--limit", type=int)
    p.add_argument(
        "--lengths", type=int, nargs="+", default=[100, 200, 400, 800, 1000, 10000]
    )
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.warm is None:
        a.warm = 100 if a.mode == "timing" else 5
    if min(a.steps, a.burst, a.probes) <= 0 or a.warm < 0:
        raise ValueError("Invalid audit sizes")
    gpu()
    ds = load(a.bundle)
    model = restore(ds, a.checkpoint)
    streams = [s for s in ds["sequences"] if s["split"] == "test"][: a.limit]
    if a.mode == "stability" and ds.get("protocol") in ("ednet", "forward"):
        raise ValueError("Use run.py evaluate for simultaneous or forward-time cohorts")
    if a.mode == "stability":
        result = stability(model, ds, streams, a)
    elif a.mode == "timing":
        result = timing(model, streams, a)
    else:
        result = spectrum(model)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    a.out.write_text(json.dumps(result, indent=2), encoding="utf8")
