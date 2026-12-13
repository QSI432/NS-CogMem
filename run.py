"""Phase-one training, sequential held-out evaluation and paired predictions."""

import argparse
from array import array
import json
from pathlib import Path
from random import Random
import numpy as np
import torch
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss
from bundle import gpu
from memory import Memory


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    torch.save(obj, temp)
    temp.replace(path)


def measure(y, p):
    y = np.asarray(y)
    p = np.asarray(p)
    if not len(y):
        raise ValueError("No eligible observations")
    bins = np.minimum((p * 15).astype(int), 14)
    ece = 0.0
    for i in range(15):
        mask = bins == i
        if mask.any():
            ece += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return {
        "n": len(y),
        "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "accuracy": float(accuracy_score(y, p >= 0.5)),
        "brier": float(np.mean((y - p) ** 2)),
        "nll": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])),
        "ece15": float(ece),
    }


def packs(group, chunk, window=512):
    sizes = [len(s["q"]) for s in group]
    pos = [0] * len(group)
    while pos != sizes:
        end = [min(start + window, n) for start, n in zip(pos, sizes)]
        for i, s in enumerate(group):
            attempts = s.get("attempt")
            if attempts is not None:
                # Keep an entire simultaneous testlet on one side of a truncation.
                while end[i] < sizes[i] and attempts[end[i]] == attempts[end[i] - 1]:
                    end[i] += 1
        while pos != end:
            slots = []
            for i, (s, j, stop) in enumerate(zip(group, pos, end)):
                k = min(j + chunk, stop)
                if s.get("attempt") is not None and j < stop:
                    k = j + 1
                    while k < stop and s["attempt"][k] == s["attempt"][j]:
                        k += 1
                elif s["timed"] and k > j + 1:
                    gaps = np.flatnonzero(np.diff(s["t"][j:k]) > 1.0)
                    if len(gaps):
                        k = j + 1 + int(gaps[0])
                slots.append((j, k))
            length = max(b - a for a, b in slots)
            arrays = {
                f: np.zeros((len(group), length), dtype=d)
                for f, d in (
                    ("q", int),
                    ("set", int),
                    ("t", np.float32),
                    ("y", np.float32),
                    ("tag", int),
                    ("valid", bool),
                )
            }
            arrays["tag"].fill(-1)
            for i, (s, (a, b)) in enumerate(zip(group, slots)):
                n = b - a
                arrays["t"][i].fill(s["t"][max(0, b - 1)])
                for f in ("q", "set", "t", "y", "tag"):
                    arrays[f][i, :n] = s[f][a:b]
                arrays["valid"][i, :n] = True
                pos[i] = b
            tensors = tuple(
                torch.from_numpy(v) if f == "set" else torch.from_numpy(v).cuda()
                for f, v in arrays.items()
            )
            yield tensors, slots, pos == end


def restore(bundle, path):
    ck = load(path)
    if ck["fingerprint"] != bundle["fingerprint"]:
        raise ValueError("Checkpoint belongs to a different fold")
    model = Memory(bundle, **ck["config"]).cuda()
    model.load_state_dict(ck["model"])
    model.eval()
    model.refresh()
    return model


def score_attempt(model, state, tensors):
    q, si, t, _, _, _ = tensors
    if q.shape[1] == 1:
        state, _, read = model.chunk(state, tensors)
        return state.detached(), read["p"].detach()
    # All answers become available together. First predict every question
    # from the same entrance memory, then commit feedback in recorded order.
    with torch.no_grad():
        entry = model.enter(state, t[:, 0])
        prob = model.readout(entry[:, None], q, si.to(q.device))["p"]
    for j in range(q.shape[1]):
        state, _, _ = model.chunk(state, tuple(x[:, j : j + 1] for x in tensors))
        state = state.detached()
    return state, prob


def evaluate(model, streams, batch_size, output=None, eligible_items=None):
    model.eval()
    all_p = array("f")
    all_y = array("b")
    cohorts = {}
    if not streams:
        raise ValueError("Empty evaluation split")
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".partial") if output else None
    fp = temp.open("w", encoding="utf8") if temp else None
    try:
        for begin in range(0, len(streams), batch_size):
            group = streams[begin : begin + batch_size]
            state = model.initial(
                torch.tensor([s["t"][0] for s in group], device="cuda")
            )
            for tensors, slots, _ in packs(group, 1):
                state, pred = score_attempt(model, state, tensors)
                prob = pred.cpu().numpy()
                for i, (a, b) in enumerate(slots):
                    s = group[i]
                    for j in range(max(a, s.get("score_from", 0)), b):
                        if (
                            eligible_items is not None
                            and s["q"][j] not in eligible_items
                        ):
                            continue
                        y, p = int(s["y"][j]), float(prob[i, j - a])
                        all_y.append(y)
                        all_p.append(p)
                        if fp:
                            row = {
                                "id": s.get("learner", s["id"]),
                                "turn": j,
                                "y": y,
                                "p": p,
                                "time": float(s["t"][j]),
                                "set": int(s["set"][j]),
                            }
                            cohort = None
                            if s.get("attempt") is not None:
                                row["attempt"] = int(s["attempt"][j])
                                if a >= 1000:
                                    cohort = "long"
                            elif s.get("forward"):
                                cohort = "returning" if s["score_from"] else "new"
                            if cohort:
                                row["cohort"] = cohort
                                if cohort not in cohorts:
                                    cohorts[cohort] = (array("b"), array("f"))
                                cy, cp = cohorts[cohort]
                                cy.append(y)
                                cp.append(p)
                            fp.write(json.dumps(row) + "\n")
    finally:
        if fp:
            fp.close()
    result = measure(all_y, all_p)
    if cohorts:
        result["cohorts"] = {name: measure(*data) for name, data in cohorts.items()}
    if output:
        temp.replace(output)
    return result


def train(args, ds):
    rng = Random(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    config = dict(
        dk=args.dk,
        dh=64,
        mode=args.projection,
        ridge=args.ridge,
        fourpl=not args.no_4pl,
        forget=not args.no_decay,
        diagnostic=not args.no_diagnostic,
    )
    model = Memory(ds, **config).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    trainset = [s for s in ds["sequences"] if s["split"] == "train"]
    valid = [s for s in ds["sequences"] if s["split"] == "valid"]
    if args.multisession:
        from trajectories import training_streams

        trainset = training_streams(ds, trainset)
        valid = training_streams(ds, valid)
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()) and not args.resume:
        raise FileExistsError("Choose a fresh output directory or resume")
    history = []
    best = -float("inf")
    first = 0
    if args.resume:
        ck = load(args.out / "last.pt")
        if (
            ck["config"] != config
            or ck["fingerprint"] != ds["fingerprint"]
            or ck["chunk"] != args.chunk
            or ck["seed"] != args.seed
            or ck["batch"] != args.batch
            or ck["multisession"] != args.multisession
        ):
            raise ValueError("Resume settings differ from saved run")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        rng.setstate(ck["rng"])
        history = ck["history"]
        first = ck["epoch"] + 1
        best = ck["best"]
    for ep in range(first, args.epochs):
        model.train()
        model.refresh()
        order = list(range(len(trainset)))
        rng.shuffle(order)
        for start in range(0, len(order), args.batch):
            group = [trainset[k] for k in order[start : start + args.batch]]
            state = model.initial(
                torch.tensor([s["t"][0] for s in group], device="cuda")
            )
            total = 0.0
            count = 0
            for tensors, slots, boundary in packs(group, args.chunk):
                state, loss, _ = model.chunk(state, tensors)
                total = total + loss
                count += sum(b - a for a, b in slots)
                if boundary:
                    opt.zero_grad(set_to_none=True)
                    (total / count + 0.05 * model.alignment()).backward()
                    opt.step()
                    state = state.detached()
                    total = 0.0
                    count = 0
        model.eval()
        model.refresh()
        stats = evaluate(model, valid, args.batch)
        score = stats["auc"] if stats["auc"] is not None else -stats["nll"]
        history.append({"epoch": ep, **stats})
        print(json.dumps(history[-1]), flush=True)
        ck = dict(
            model=model.state_dict(), config=config, fingerprint=ds["fingerprint"]
        )
        if score > best:
            best = score
            save(args.out / "best.pt", ck)
        save(
            args.out / "last.pt",
            dict(
                **ck,
                optimizer=opt.state_dict(),
                history=history,
                rng=rng.getstate(),
                epoch=ep,
                chunk=args.chunk,
                seed=args.seed,
                batch=args.batch,
                multisession=args.multisession,
                best=best,
            ),
        )
        (args.out / "validation.json").write_text(
            json.dumps(history, indent=2), encoding="utf8"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    tr = sub.add_parser("train")
    ev = sub.add_parser("evaluate")
    for cmd in (tr, ev):
        cmd.add_argument("--bundle", type=Path, required=True)
        cmd.add_argument("--out", type=Path, required=True)
        cmd.add_argument("--batch", type=int, default=64)
    tr.add_argument("--dk", type=int, default=128)
    tr.add_argument("--ridge", type=float, default=0.1)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--epochs", type=int, default=50)
    tr.add_argument(
        "--chunk", type=int, help="Default: 1 for dialogue, 16 for structured logs"
    )
    tr.add_argument("--resume", action="store_true")
    tr.add_argument("--multisession", action="store_true")
    tr.add_argument(
        "--projection",
        choices=("ridge", "hard", "identity", "grad-only"),
        default="ridge",
    )
    for flag in ("no-4pl", "no-decay", "no-diagnostic"):
        tr.add_argument("--" + flag, action="store_true")
    ev.add_argument("--checkpoint", type=Path, required=True)
    ev.add_argument("--cold-only", action="store_true")
    args = p.parse_args()
    gpu()
    if (
        args.batch < 1
        or (getattr(args, "chunk", None) is not None and args.chunk < 1)
        or getattr(args, "epochs", 1) < 1
    ):
        raise ValueError("Positive sizes required")
    ds = load(args.bundle)
    if args.command == "train":
        if args.chunk is None:
            dialogue = any(s["notes"] for s in ds["sequences"] if s["split"] == "train")
            args.chunk = 1 if dialogue else 16
        train(args, ds)
    else:
        model = restore(ds, args.checkpoint)
        metrics = evaluate(
            model,
            [s for s in ds["sequences"] if s["split"] == "test"],
            args.batch,
            args.out / "predictions.jsonl",
            set(ds["cold_items"]) if args.cold_only else None,
        )
        (args.out / "metrics.json").write_text(
            json.dumps(metrics, indent=2), encoding="utf8"
        )
