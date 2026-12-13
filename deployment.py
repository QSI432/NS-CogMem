"""Chronological Junyi cohorts and joint pre-feedback EdNet-KT1 bundles."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from random import Random

import numpy as np

from prepare import jsonl, rows


def ednet(args):
    questions = {}
    for row in rows(args.catalog):
        answer = row["correct_answer"].strip().lower()
        tags = [
            tag.strip()
            for tag in row["tags"].split(";")
            if tag.strip() not in ("", "-1")
        ]
        if tags and answer in {"a", "b", "c", "d"}:
            questions[row["question_id"]] = (answer, tags)
    files = sorted(args.logs.rglob("u*.csv"))
    Random(args.seed).shuffle(files)
    for i, path in enumerate(files):
        split = (
            "train"
            if i < len(files) * 8 // 10
            else ("valid" if i < len(files) * 9 // 10 else "test")
        )
        attempts = defaultdict(list)
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                q = row["question_id"]
                response = row["user_answer"].strip().lower()
                if q not in questions or response not in {"a", "b", "c", "d"}:
                    continue
                answer, tags = questions[q]
                attempt = row.get("solving_id") or row.get("bundle_id")
                if not attempt:
                    raise ValueError(f"Missing attempt identifier in {path}")
                timestamp = int(row["timestamp"])
                # Some exports label the solving ID as bundle_id. Timestamp disambiguates repeats.
                key = row.get("solving_id") or (attempt, timestamp)
                attempts[key].append((timestamp, q, tags, int(response == answer)))
        if not attempts:
            continue
        ordered = sorted(
            attempts.values(), key=lambda records: min(e[0] for e in records)
        )
        origin = min(e[0] for e in ordered[0])
        turns = []
        for group, records in enumerate(ordered):
            t = (min(e[0] for e in records) - origin) / 3600000
            for _, q, tags, y in records:
                turns.append({"item": q, "kcs": tags, "t": t, "y": y, "attempt": group})
        yield {
            "id": path.stem,
            "timed": True,
            "split": split,
            "turns": turns,
            "protocol": "ednet",
        }


def forward_time(args):
    # Global cutoffs operate in hours since the Unix epoch. Never split a timestamp tie.
    stamps = np.fromiter(
        (s["origin"] + e["t"] for s in jsonl(args.events) for e in s["turns"]),
        dtype=np.float64,
    )
    if len(stamps) < 10 or not np.isfinite(stamps).all():
        raise ValueError("Expected timestamped Junyi events with absolute origins")
    a, b = int(0.7 * len(stamps)) - 1, int(0.8 * len(stamps)) - 1
    stamps.partition([a, b])
    first, second = float(stamps[a]), float(stamps[b])
    if first >= second or second >= stamps.max():
        raise ValueError("Timestamp ties leave an empty split")
    known_items = set()
    known_skills = set()
    for s in jsonl(args.events):
        for e in s["turns"]:
            if s["origin"] + e["t"] <= first:
                known_items.add(e["item"])
                known_skills.update(e["kcs"])
    for s in jsonl(args.events):
        turns = s["turns"]
        times = [s["origin"] + e["t"] for e in turns]
        train_end, valid_end = map(
            int, np.searchsorted(times, [first, second], side="right")
        )
        for e in turns[train_end:]:
            if e["item"] not in known_items:
                e["item"] = "<unknown item>"
            e["kcs"] = [k if k in known_skills else "<unknown skill>" for k in e["kcs"]]
        for split, start, end in (
            ("train", 0, train_end),
            ("valid", train_end, valid_end),
            ("test", valid_end, len(turns)),
        ):
            if end > start:
                yield {
                    "id": f"{split}:{s['id']}",
                    "learner": s["id"],
                    "split": split,
                    "timed": True,
                    "turns": turns[:end],
                    "score_from": start,
                    "cutoffs": [first, second],
                    "protocol": "forward",
                }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    cmd = p.add_subparsers(dest="dataset", required=True)
    ed = cmd.add_parser("ednet")
    ed.add_argument("--logs", type=Path, required=True)
    ed.add_argument("--catalog", type=Path, required=True)
    ed.add_argument("--seed", type=int, default=42)
    jy = cmd.add_parser("junyi")
    jy.add_argument("--events", type=Path, required=True)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(".partial")
    counts = defaultdict(int)
    converter = ednet if args.dataset == "ednet" else forward_time
    with temp.open("w", encoding="utf8") as fp:
        for record in converter(args):
            counts[record["split"]] += len(record["turns"]) - record.get(
                "score_from", 0
            )
            fp.write(json.dumps(record, allow_nan=False) + "\n")
    if set(counts) != {"train", "valid", "test"}:
        raise ValueError("Expected three nonempty splits")
    temp.replace(args.out)
    print(dict(counts))
