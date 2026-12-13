"""Routed tracing, external-domain evaluation and matched history controls."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from random import Random
from trajectories import combined
import torch
from torch.nn import functional as F
from sentence_transformers import SentenceTransformer
from bridge import trained_tutor, forecast
from bundle import ENCODER, REVISION, encode, gpu
from prepare import jsonl
from run import load, restore, measure
from session import Session


class ExternalKeys:
    """Map novel stems to cached semantic embeddings and novel KC names to training anchors."""

    def __init__(self, ds, model):
        if model.item is None or ds["id_only"]:
            raise ValueError("Text transfer needs a semantic, text-rich checkpoint")
        self.model = model
        self.encoder = SentenceTransformer(ENCODER, revision=REVISION, device="cuda")
        self.skills = {s: i for i, s in enumerate(ds["skills"])}
        self.base = F.normalize(ds["skill_emb"].cuda(), dim=-1)
        self.emb = {}
        self.sets = {tuple(v): i for i, v in enumerate(model.sets)}

    def embedding(self, text):
        if text not in self.emb:
            self.emb[text] = encode(self.encoder, [text])[0]
        return self.emb[text]

    def closest(self, text):
        return int(
            (self.base @ F.normalize(self.embedding(text).cuda(), dim=0)).argmax()
        )

    def resolve(self, text, kcs=None):
        ids = []
        for kc in kcs or (text,):
            if kc not in self.skills:
                self.skills[kc] = self.closest(kc)
            ids.append(self.skills[kc])
        ids = tuple(sorted(set(ids)))
        if ids not in self.sets:
            m = self.model
            self.sets[ids] = len(m.sets)
            m.sets.append(ids)
            w = max(len(ids), m.members.shape[1])
            if w > m.members.shape[1]:
                n = w - m.members.shape[1]
                m.members = torch.cat(
                    (m.members, m.members[:, :1].expand(-1, n)), dim=1
                )
                m.mask = F.pad(m.mask, (0, n), value=False)
            row = torch.tensor([list(ids) + [ids[0]] * (w - len(ids))], device="cuda")
            m.members = torch.cat((m.members, row))
            m.mask = torch.cat(
                (m.mask, torch.arange(w, device="cuda")[None, :] < len(ids))
            )
        return self.sets[ids], self.embedding(text)


def main(args):
    if args.manifest and args.mode not in ("multi", "resolution"):
        raise ValueError("--manifest is supported for multi and resolution only")
    if args.per_class < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError("Expected positive sample sizes")
    gpu()
    ds = load(args.bundle)
    model = restore(ds, args.checkpoint)
    tutor = None
    if args.bridge:
        tutor = trained_tutor(args.bridge, ds, args.checkpoint)
    if args.mode == "comta":
        if args.events is None:
            raise ValueError("Supply a local evaluation file via --events")
        external = ExternalKeys(ds, model)
        streams = []
        for r in jsonl(args.events):
            if r.get("split") != "comta":
                continue
            turns = []
            for e in r["turns"]:
                sid, emb = external.resolve(e["text"], e["kcs"])
                turns.append((0, sid, emb, e["t"], e["y"], e["prompt"], -1))
            streams.append({"id": r["id"], "external": turns})
        paths = [[s] for s in streams]
    else:
        streams = [s for s in ds["sequences"] if s["split"] == "test"]
        paths = (
            combined(ds, streams, args.manifest)
            if args.mode == "multi"
            else [[s] for s in streams]
        )
    rng = Random(args.seed)
    if args.mode == "resolution":
        if tutor is None:
            raise ValueError("Resolution requires --bridge")
        external = ExternalKeys(ds, model)
        classes = defaultdict(list)
        for p in paths:
            label = p[0].get("resolution")
            if p[0].get("final_probe") and label in (
                "Yes",
                "No",
                "Yes, but I had to reveal the answer",
            ):
                classes[label == "Yes"].append(p)
        if min(len(classes[c]) for c in (True, False)) < args.per_class:
            raise ValueError(
                "Insufficient eligible dialogues in a resolution class for --per-class"
            )
        if args.manifest:
            selected = json.loads(args.manifest.read_text(encoding="utf8"))
            lookup = {p[0]["id"]: p for group in classes.values() for p in group}
            if (
                not isinstance(selected, list)
                or not all(isinstance(uid, str) and uid in lookup for uid in selected)
                or len(set(selected)) != len(selected)
            ):
                raise ValueError(
                    "Resolution manifest must list unique eligible test IDs"
                )
            paths = [lookup[uid] for uid in selected]
            if (
                len(paths) != 2 * args.per_class
                or sum(p[0]["resolution"] == "Yes" for p in paths) != args.per_class
            ):
                raise ValueError(
                    "Resolution manifest must be balanced at the requested size"
                )
        else:
            paths = sum(
                (rng.sample(classes[c], args.per_class) for c in (False, True)), []
            )
            rng.shuffle(paths)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode in ("multi", "resolution"):
        ids = [[s["id"] for s in path] for path in paths]
        selected_ids = ids if args.mode == "multi" else [p[0] for p in ids]
        (args.out / "manifest.json").write_text(
            json.dumps(selected_ids, indent=2), encoding="utf8"
        )
    if args.limit:
        paths = paths[: args.limit]
    scores = []
    outcomes = []
    calls = 0
    temp = args.out / "predictions.partial"
    with temp.open("w", encoding="utf8") as fp:
        for sessions in paths:
            learner = Session(model)
            offset = 0.0
            trajectory = "|".join(s["id"] for s in sessions)
            for s in sessions:
                if "external" in s:
                    turns = s["external"]
                else:
                    turns = [
                        (
                            int(q),
                            int(k),
                            None,
                            float(t),
                            int(y),
                            "\n".join(filter(None, [ds["texts"][q], s["notes"][j][0]]))
                            if s["notes"]
                            else ds["texts"][q],
                            int(s["tag"][j]),
                        )
                        for j, (q, k, t, y) in enumerate(
                            zip(s["q"], s["set"], s["t"], s["y"])
                        )
                    ]
                if args.mode == "resolution":
                    final = s["final_probe"]
                    sid, emb = external.resolve(final["text"])
                    turns = turns[: final["history"]] + [
                        (
                            0,
                            sid,
                            emb,
                            final["t"],
                            None,
                            final["text"],
                            -1,
                        )
                    ]
                for j, (q, k, emb, t, y, prompt, tag) in enumerate(turns):
                    current = Session(model, offset + t) if args.prior_only else learner
                    turn = current.predict(q, k, offset + t, emb)
                    resolution = args.mode == "resolution"
                    emit = not resolution or j == len(turns) - 1
                    if emit:
                        if resolution:
                            from session import probes

                            with torch.no_grad():
                                prefix = tutor.prefix(probes(model, turn))
                                x = tutor.inputs(
                                    prefix,
                                    prompt,
                                    "Will the learner resolve the problem independently without the tutor revealing the answer? Answer Yes or No.",
                                )
                                logits = (
                                    tutor.lm(inputs_embeds=x, use_cache=False)
                                    .logits[0, -1, tutor.yn]
                                    .float()
                                )
                                p = logits.softmax(0)[1].item()
                                routed = True
                            target = int(s["resolution"] == "Yes")
                        elif tutor:
                            p, routed = forecast(
                                tutor, current, turn, prompt, args.threshold
                            )
                            target = y
                        else:
                            p = turn.reading["p"].item()
                            routed = False
                            target = y
                        scores.append(p)
                        outcomes.append(target)
                        calls += routed
                        fp.write(
                            json.dumps(
                                {
                                    "id": trajectory,
                                    "session": s["id"],
                                    "turn": j,
                                    "p": p,
                                    "y": target,
                                    "slow": routed,
                                }
                            )
                            + "\n"
                        )
                    if not args.prior_only and y is not None:
                        learner.observe(y, tag)
                offset += turns[-1][3] + 1
    result = measure(outcomes, scores)
    temp.replace(args.out / "predictions.jsonl")
    result.update(trajectories=len(paths), slow_calls=calls, prior_only=args.prior_only)
    (args.out / "metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("test", "multi", "resolution", "comta"))
    for n in ("bundle", "checkpoint", "out"):
        p.add_argument("--" + n, required=True, type=Path)
    for n in ("bridge", "events", "manifest"):
        p.add_argument("--" + n, type=Path)
    p.add_argument("--threshold", type=float, default=0.62)
    p.add_argument("--prior-only", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--per-class", type=int, default=105)
    p.add_argument("--limit", type=int)
    main(p.parse_args())
