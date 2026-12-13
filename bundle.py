"""Create a reproducible fold with immutable item and concept features."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from curriculum import curriculum
from prepare import jsonl

ENCODER = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
REVISION = "4328cf26390c98c5e3c738b4460a05b95f4911f5"


def gpu():
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")


def encode(model, texts):
    if not texts:
        return torch.empty(0, 768)
    return (
        model.encode(
            texts,
            device="cuda",
            batch_size=64,
            convert_to_tensor=True,
            show_progress_bar=False,
        )
        .detach()
        .cpu()
        .float()
    )


def build(args):
    gpu()
    if not 0 <= args.fold < 5:
        raise ValueError("fold must be 0..4")
    ids = []
    official = {}
    protocols = set()
    stems = set()
    for s in jsonl(args.events):
        if s.get("split") == "comta":
            continue
        uid = str(s["id"])
        ids.append(uid)
        protocols.add(s.get("protocol", "standard"))
        if args.unseen_fraction:
            stems.update(str(e["item"]) for e in s["turns"])
        if s.get("split"):
            official[uid] = s["split"]
    if len(set(ids)) != len(ids) or not ids:
        raise ValueError("Expected unique, nonempty learner streams")
    if official and len(official) != len(ids):
        raise ValueError("Mixed split conventions")
    if len(protocols) != 1:
        raise ValueError("Build one evaluation protocol per bundle")
    protocol = protocols.pop()
    if args.manifest:
        splits = json.loads(args.manifest.read_text(encoding="utf8"))
        if set(splits) != set(ids):
            raise ValueError("Split manifest IDs differ from input")
    else:
        order = sorted(ids)
        Random(args.seed).shuffle(order)
        splits = {}
        for i, uid in enumerate(order):
            splits[uid] = official.get(uid, "test" if i % 5 == args.fold else "train")
        train = sorted(u for u in ids if splits[u] == "train")
        Random(args.seed + args.fold).shuffle(train)
        if "valid" not in official.values():
            for u in train[: max(1, len(train) // 10)]:
                splits[u] = "valid"
    if "valid" in official.values() and splits != official:
        raise ValueError(
            "The supplied protocol already defines validation and test membership"
        )
    if set(splits.values()) != {"train", "valid", "test"}:
        raise ValueError("Expected train, valid and test splits")
    if official and any(
        (official[u] == "test") != (s == "test") for u, s in splits.items()
    ):
        raise ValueError("Manifest changes the official test fold")
    if not 0 <= args.unseen_fraction < 1:
        raise ValueError("Invalid held-out stem fraction")
    if official and args.unseen_fraction:
        raise ValueError("Stem holdout is for structured benchmarks")
    withheld = set(
        Random(args.seed).sample(
            sorted(stems), round(len(stems) * args.unseen_fraction)
        )
    )
    items = {}
    item_text = []
    skills = {}
    sets = {}
    tags = {}
    # Index training distractors before reading any held-out learner. Otherwise
    # the same answer can be silently dropped depending on input row order.
    for s in jsonl(args.events):
        if s.get("split") == "comta" or splits[str(s["id"])] != "train":
            continue
        for e in s["turns"]:
            if not e["y"] and e.get("tag") and str(e["item"]) not in withheld:
                tags.setdefault(e["tag"], len(tags))
    seq = []
    train_sets = set()
    if not 0 <= args.train_noise <= 1 or not 0 <= args.edge_dropout <= 1:
        raise ValueError("Noise rates must be probabilities")
    corruption = np.random.default_rng(args.seed)
    for s in jsonl(args.events):
        if s.get("split") == "comta":
            continue
        uid = str(s["id"])
        split = splits[uid]
        qidx = []
        sidx = []
        ys = []
        times = []
        midx = []
        notes = []
        for e in s["turns"]:
            if split != "test" and str(e["item"]) in withheld:
                continue
            ks = tuple(
                sorted(set(skills.setdefault(str(c), len(skills)) for c in e["kcs"]))
            )
            if not ks:
                raise ValueError("Missing question KCs")
            si = sets.setdefault(ks, len(sets))
            q = str(e["item"])
            qi = items.setdefault(q, len(items))
            text = str(e.get("text") or "")
            if qi == len(item_text):
                item_text.append(text)
            elif item_text[qi] != text:
                raise ValueError(f"Inconsistent item metadata: {q}")
            if split == "train":
                train_sets.add(si)
            if e["y"] not in (0, 1):
                raise ValueError("Expected binary response")
            tg = e.get("tag") if not e["y"] and (split == "train" or not text) else None
            mi = tags.get(tg, -1)
            flip = (
                split == "train"
                and args.train_noise > 0
                and corruption.random() < args.train_noise
            )
            qidx.append(qi)
            sidx.append(si)
            ys.append(int(e["y"]) ^ int(flip))
            times.append(float(e["t"]))
            midx.append(-1 if flip else mi)
            if "prompt" in e:
                notes.append((e["prompt"], e.get("student", "")))
        if not times and withheld:
            continue
        times = np.asarray(times, np.float64)
        if not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) < 0):
            raise ValueError("Timestamps must be finite and nondecreasing")
        if not 0 <= int(s.get("score_from", 0)) < len(times):
            raise ValueError(f"Invalid scoring boundary for {uid}")
        if notes and len(notes) != len(times):
            raise ValueError(f"Missing dialogue context for {uid}")
        seq.append(
            dict(
                id=uid,
                split=split,
                timed=bool(s["timed"]),
                q=np.array(qidx, np.int32),
                set=np.array(sidx, np.int32),
                y=np.array(ys, np.int8),
                t=(times - times[0]).astype(np.float32),
                tag=np.array(midx, np.int32),
                notes=notes,
                score_from=int(s.get("score_from", 0)),
                forward=protocol == "forward",
                learner=s.get("learner", uid),
                attempt=np.asarray([e["attempt"] for e in s["turns"]], np.int32)
                if protocol == "ednet"
                else None,
                resolution=s.get("resolution"),
                final_probe=(
                    {**s["final_probe"], "t": float(s["final_probe"]["t"] - times[0])}
                    if s.get("final_probe")
                    else None
                ),
            )
        )
    counts = {}
    for split in ("train", "valid", "test"):
        members = [s for s in seq if s["split"] == split]
        if not members:
            raise ValueError(f"No examples retained for {split}")
        counts[split] = {
            "streams": len(members),
            "events": sum(len(s["q"]) for s in members),
            "scored_events": sum(len(s["q"]) - s["score_from"] for s in members),
        }
    for i in skills.values():
        sets.setdefault((i,), len(sets))
    if len(skills) < args.groups:
        raise ValueError("Use --groups no larger than the KC inventory")
    model = (
        None
        if args.id_only
        else SentenceTransformer(ENCODER, revision=REVISION, device="cuda")
    )
    rng = torch.Generator().manual_seed(args.seed)

    def features(values):
        return (
            torch.nn.functional.normalize(
                torch.randn(len(values), 768, generator=rng), dim=-1
            )
            if args.id_only
            else encode(model, list(values))
        )

    has_text = [bool(s) for s in item_text]
    if any(has_text) and not all(has_text):
        raise ValueError("Prepare separate bundles for text and ID item banks")
    ds = dict(
        skills=list(skills),
        sets=list(sets),
        items=list(items),
        texts=item_text,
        tags=list(tags),
        skill_emb=features(skills),
        item_emb=features(item_text) if all(has_text) and not args.id_only else None,
        tag_emb=features(tags) if tags and all(has_text) and not args.id_only else None,
        sequences=seq,
        protocol=protocol,
        train_sets=sorted(train_sets),
        groups=args.groups,
        id_only=args.id_only,
        fold=args.fold,
        seed=args.seed,
        cold_items=sorted(items[stem] for stem in withheld if stem in items),
    )
    model = None
    ds["adj"], ds["prox"], ds["domain"] = curriculum(
        ds, args.edges, args.id_only, args.groups, args.seed, args.edge_dropout
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    token = sha256()
    for k in (
        "skills",
        "items",
        "sets",
        "tags",
        "fold",
        "seed",
        "id_only",
        "train_sets",
        "cold_items",
        "protocol",
    ):
        token.update(json.dumps(ds[k], ensure_ascii=False).encode())
    for k in ("prox", "adj", "domain", "skill_emb", "item_emb", "tag_emb"):
        if ds[k] is not None:
            token.update(memoryview(ds[k].contiguous().numpy()).cast("B"))
    for s in seq:
        token.update(
            json.dumps(
                [s["id"], s["split"], s["timed"], s["score_from"], s["learner"]]
            ).encode()
        )
        if s["attempt"] is not None:
            token.update(s["attempt"].tobytes())
        token.update(
            json.dumps(
                [s["notes"], s["resolution"], s["final_probe"]], ensure_ascii=False
            ).encode()
        )
        for k in ("q", "set", "y", "t", "tag"):
            token.update(s[k].tobytes())
    ds["fingerprint"] = token.hexdigest()
    ds["counts"] = counts
    temp = args.out.with_suffix(".partial")
    torch.save(ds, temp)
    temp.replace(args.out)
    args.out.with_suffix(".splits.json").write_text(
        json.dumps(splits, ensure_ascii=False), encoding="utf8"
    )
    args.out.with_suffix(".counts.json").write_text(
        json.dumps({"fingerprint": ds["fingerprint"], "splits": counts}, indent=2),
        encoding="utf8",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--events", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--groups", type=int, default=8)
    p.add_argument("--edges", type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--id-only", action="store_true")
    p.add_argument("--train-noise", type=float, default=0.0)
    p.add_argument("--edge-dropout", type=float, default=0.0)
    p.add_argument("--unseen-fraction", type=float, default=0.0)
    build(p.parse_args())
