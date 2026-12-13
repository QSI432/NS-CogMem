"""Controlled 24-skill mastery trajectories with an exact four-skill chain filter."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np


def transitions(practiced, transfer):
    bits = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype(bool)
    matrix = np.zeros((16, 16))
    for old, state in enumerate(bits):
        target = practiced if not state[practiced] else practiced + 1
        probability = 0.16 if not state[practiced] else (0.08 if transfer else 0.0)
        if target < 4 and not state[target]:
            matrix[old, old | 1 << target] += probability
            matrix[old, old] += 1 - probability
        else:
            matrix[old, old] = 1
    return matrix


def generate(args):
    rng = np.random.default_rng(args.seed)
    n = args.train + args.valid + args.test
    nc = 24
    bits = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype(bool)
    trans = [transitions(i, args.transfer) for i in range(4)]
    prior = (0.2 ** bits.sum(1)) * (0.8 ** (4 - bits.sum(1)))
    args.out.mkdir(parents=True, exist_ok=False)
    splits = {}
    truth = []
    successor = []
    practices = []
    responses = []
    sq = 0.0
    count = 0
    target_sq = 0.0
    target_n = 0
    with (args.out / "events.jsonl").open("w", encoding="utf8") as f:
        for i in range(n):
            uid = f"learner-{i}"
            split = (
                "train"
                if i < args.train
                else ("valid" if i < args.train + args.valid else "test")
            )
            splits[uid] = split
            state = rng.random(nc) < 0.2
            posterior = np.tile(prior, (6, 1))
            targets = np.zeros(nc, dtype=bool)
            latent = []
            sub = []
            turns = []
            last = None
            for j in range(200):
                if j % 20 == 0:
                    k = int(rng.integers(nc if last is None else nc - 1))
                    if last is not None and k >= last:
                        k += 1
                    last = k
                c, b = divmod(k, 4)
                # Membership depends only on the observed practice schedule.
                targets[k] = False
                if split == "test":
                    estimate = (posterior @ bits).ravel()
                    delta = (estimate - state) ** 2
                    sq += float(delta.sum())
                    count += nc
                    target_sq += float(delta[targets].sum())
                    target_n += int(targets.sum())
                    latent.append(np.packbits(state))
                    sub.append(np.packbits(targets))
                known = state[k]
                y = int(rng.random() < (0.9 if known else 0.15))
                turns.append(
                    {"item": f"item-{k}", "kcs": [f"skill-{k}"], "t": j, "y": y}
                )
                emission = np.where(bits[:, b], 0.9, 0.15)
                post = posterior[c] * (emission if y else 1 - emission)
                posterior[c] = (post / post.sum()) @ trans[b]
                if b < 3 and args.transfer:
                    targets[k + 1] = True
                if not known:
                    state[k] = rng.random() < 0.16
                elif b < 3 and args.transfer:
                    if not state[k + 1]:
                        state[k + 1] = rng.random() < 0.08
            f.write(json.dumps({"id": uid, "timed": False, "turns": turns}) + "\n")
            if split == "test":
                truth.append(latent)
                successor.append(sub)
                practices.append([int(e["item"].split("-")[1]) for e in turns])
                responses.append([e["y"] for e in turns])
    with (args.out / "edges.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source", "target", "weight"])
        for k in range(nc):
            if k % 4 != 3:
                w.writerow([f"skill-{k}", f"skill-{k + 1}", 1])
    np.savez_compressed(
        args.out / "test-latents.npz",
        truth=truth,
        successor=successor,
        practices=np.asarray(practices, dtype=np.uint8),
        responses=np.asarray(responses, dtype=np.uint8),
        seed=args.seed,
        transfer=args.transfer,
        ids=np.array([k for k, v in splits.items() if v == "test"]),
    )
    (args.out / "splits.json").write_text(json.dumps(splits))
    (args.out / "oracle.json").write_text(
        json.dumps(
            {
                "seed": args.seed,
                "transfer": args.transfer,
                "all_rmse": float(np.sqrt(sq / count)),
                "successor_n": target_n,
                "successor_rmse": float(np.sqrt(target_sq / target_n))
                if target_n
                else None,
            },
            indent=2,
        )
    )


def evaluate(args):
    import torch
    from bundle import gpu
    from run import load, restore
    from session import Session

    gpu()
    ds = load(args.bundle)
    model = restore(ds, args.checkpoint)
    ids = ds["skills"]
    sets = ds["sets"]
    qs = torch.tensor(
        [ds["items"].index(f"item-{k}") for k in range(24)], device="cuda"
    )
    ss = torch.tensor(
        [sets.index((ids.index(f"skill-{k}"),)) for k in range(24)], device="cuda"
    )
    streams = {s["id"]: s for s in ds["sequences"] if s["split"] == "test"}
    sq = 0.0
    cnt = 0
    subsq = 0.0
    subcnt = 0
    with np.load(args.latents, allow_pickle=False) as data:
        if len(data["ids"]) != len(streams) or set(data["ids"]) != set(streams):
            raise ValueError("Latent file differs from test fold")
        if not {"practices", "responses", "seed", "transfer"}.issubset(data.files):
            raise ValueError(
                "Regenerate the simulation to include the practice and response history"
            )
        practices, responses = data["practices"], data["responses"]
        seed, transfer = int(data["seed"]), bool(data["transfer"])
        truth = np.unpackbits(data["truth"], axis=-1)
        mask = np.unpackbits(data["successor"], axis=-1).astype(bool)
        ids_test = data["ids"]
    shape = (len(streams), 200)
    if (
        truth.shape != (*shape, 24)
        or mask.shape != truth.shape
        or practices.shape != shape
        or responses.shape != shape
        or practices.max() >= 24
    ):
        raise ValueError("Invalid simulation dimensions or practice IDs")
    item_ids, set_ids = qs.cpu().numpy(), ss.cpu().numpy()
    for i, uid in enumerate(ids_test):
        s = streams[uid]
        if (
            not np.array_equal(s["q"], item_ids[practices[i]])
            or not np.array_equal(s["set"], set_ids[practices[i]])
            or not np.array_equal(s["y"], responses[i])
            or not np.array_equal(s["t"], np.arange(200))
        ):
            raise ValueError(f"Mismatched simulation events for {uid}")
    for i, uid in enumerate(ids_test):
        s = streams[uid]
        session = Session(model)
        for j, (q, k, t, y) in enumerate(zip(s["q"], s["set"], s["t"], s["y"])):
            port = session.predict(int(q), int(k), float(t))
            with torch.no_grad():
                p = model.readout(port.decayed.expand(24, -1, -1), qs, ss)["p"]
                error = ((p - 0.15) / 0.75).clamp(0, 1).cpu().numpy() - truth[i, j]
            sq += float((error**2).sum())
            cnt += 24
            err = error[mask[i, j]]
            subsq += float((err**2).sum())
            subcnt += err.size
            session.observe(int(y))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "seed": seed,
                "transfer": transfer,
                "all_rmse": float(np.sqrt(sq / cnt)),
                "successor_n": subcnt,
                "successor_rmse": float(np.sqrt(subsq / subcnt)) if subcnt else None,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    cmd = p.add_subparsers(dest="cmd", required=True)
    gen = cmd.add_parser("generate")
    gen.add_argument("--transfer", action="store_true")
    gen.add_argument("--seed", type=int, default=0)
    for n, v in (("train", 4000), ("valid", 1000), ("test", 1000)):
        gen.add_argument("--" + n, type=int, default=v)
    ev = cmd.add_parser("evaluate")
    for k in ("bundle", "checkpoint", "latents"):
        ev.add_argument("--" + k, type=Path, required=True)
    for c in (ev, gen):
        c.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.cmd == "generate":
        if min(a.train, a.valid, a.test) <= 0:
            raise ValueError("Specify positive split sizes")
        generate(a)
    else:
        evaluate(a)
