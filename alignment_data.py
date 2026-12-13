"""Generate and independently check near-transfer tutoring supervision."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from random import Random
from urllib.request import urlopen
from openai import OpenAI
from math_verify import parse, verify
from prepare import jsonl, rows as csv_rows, fetch
from run import load

BENCH_REV = "6faed173ec2bef55cb899b2a3e0f93982f9cb176"
TEACHER = "Qwen/Qwen2.5-72B-Instruct"
TEACHER_REV = "495f39366efef23836d0cfae4fbe635880d2be31"


def bench_rows(hard=False):
    filename = "mathdial_bridge_hard.json" if hard else "mathdial_bridge.json"
    url = f"https://raw.githubusercontent.com/eth-lre/mathtutorbench/{BENCH_REV}/datasets/{filename}"
    with urlopen(url, timeout=90) as f:
        return json.load(f)


def tokens(s):
    return set(re.findall(r"\w+", s.casefold()))


def overlap(a, b):
    return len(a & b) / max(1, len(a | b))


def math_value(s):
    if not isinstance(s, str) or not s.strip():
        return []
    s = s.rsplit("####", 1)[-1].strip().strip("$").strip()
    return parse("$" + s + "$", fallback_mode="no_fallback")


def generate(args):
    if args.count <= 0:
        raise ValueError("--count must be positive")
    ds = load(args.bundle)
    pool = {s["id"]: s for s in ds["sequences"] if s["split"] == "train"}
    rows = list(jsonl(args.events))
    blocked = list(csv_rows(fetch(args.cache, "mathdial_test_atc.csv")))
    exclude = [tokens(r["question"]) for r in blocked if r.get("question")]
    excluded_ids = {str(r["qid"]) for r in blocked if r.get("qid")}
    for hard in (False, True):
        for sample in bench_rows(hard):
            exclude.append(tokens(sample["problem"]))
            if sample.get("qid") is not None:
                excluded_ids.add(str(sample["qid"]))
    config = {
        "fold": ds["fingerprint"],
        "teacher": args.teacher,
        "teacher_revision": args.revision,
        "seed": args.seed,
    }
    source = [
        r for r in rows if r["id"] in pool and r.get("reference") and r.get("problem")
    ]
    for row in source:
        stream = pool[row["id"]]
        if row["split"] != "train" or any(
            ds["texts"][q] != row["problem"] for q in stream["q"]
        ):
            raise ValueError("The alignment events and training bundle do not match")
    rng = Random(args.seed)
    rng.shuffle(source)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    progress = args.out.with_suffix(".inprogress.jsonl")
    if args.out.exists():
        raise FileExistsError(args.out)
    existing = list(jsonl(progress)) if progress.exists() else []
    if any(r["config"] != config for r in existing):
        raise ValueError("Resume settings differ")
    if len(existing) > args.count:
        raise ValueError("Existing partial corpus exceeds --count")
    accepted = {r["dialogue_id"] for r in existing}
    unique = {r["transcript_hash"] for r in existing}
    eligible = []
    for r in source:
        if str(r.get("problem_id", "")) in excluded_ids:
            continue
        term = tokens(r["problem"])
        if any(overlap(term, e) > 0.4 for e in exclude):
            continue
        gold = math_value(r["reference"].strip().splitlines()[-1])
        if gold:
            eligible.append((r, gold))
    client = OpenAI(
        base_url=args.url, api_key=os.getenv("NS_TEACHER_KEY", "local"), timeout=180.0
    )
    with progress.open("a", encoding="utf8") as out:
        styles = (
            "careful but uncertain",
            "confident with a misconception",
            "asks for a hint",
            "checks every step",
        )
        for attempt in range(4 * len(eligible)):
            r, gold = eligible[attempt % len(eligible)]
            variant = attempt // len(eligible)
            key = f"{r['id']}:{variant}"
            if len(accepted) >= args.count:
                break
            if key in accepted:
                continue
            sample_seed = Random(f"{args.seed}:{key}").randrange(1 << 30)
            text = (
                client.chat.completions.create(
                    model=args.teacher,
                    temperature=0.7,
                    seed=sample_seed,
                    max_tokens=1100,
                    response_format={"type": "json_object"},
                    messages=[
                        {
                            "role": "system",
                            "content": "Write a short tutoring dialogue on the supplied math task. "
                            "Return JSON with solution (the independently solved final LaTeX value) and turns (2 to 4). "
                            "Each turn has student (an attempted answer and reasoning), answer (its final proposed "
                            "LaTeX value), and hint (a non-revealing response). Include both mistakes and progress. "
                            "End each student's text on a separate line with 'Final answer: ' and the exact LaTeX value in the answer field.",
                        },
                        {
                            "role": "user",
                            "content": r["problem"]
                            + "\nLearner profile: "
                            + styles[variant],
                        },
                    ],
                )
                .choices[0]
                .message.content
            )
            try:
                v = json.loads(text)
                solution = math_value(v["solution"])
                if (
                    not solution
                    or not verify(gold, solution)
                    or not 2 <= len(v["turns"]) <= 4
                ):
                    continue
                turns = []
                for i, t in enumerate(v["turns"]):
                    predicted = math_value(t["answer"])
                    if not predicted or not all(
                        isinstance(t[k], str) and t[k].strip()
                        for k in ("student", "hint")
                    ):
                        break
                    last_line = t["student"].strip().splitlines()[-1]
                    label, sep, value = last_line.partition(":")
                    if not sep or label.casefold().strip() != "final answer":
                        break
                    spoken = math_value(value)
                    if not spoken or not verify(predicted, spoken):
                        break
                    si = min(i, len(pool[r["id"]]["q"]) - 1)
                    turns.append(
                        {
                            "source_turn": si,
                            "prompt": r["problem"],
                            "student": t["student"],
                            "hint": t["hint"],
                            "y": int(verify(gold, predicted)),
                            "attempt": t["answer"],
                        }
                    )
                if len(turns) != len(v["turns"]):
                    continue
            except (TypeError, ValueError, KeyError):
                continue
            digest = hashlib.sha256(
                json.dumps(turns, sort_keys=True).encode()
            ).hexdigest()
            if digest in unique:
                continue
            out.write(
                json.dumps(
                    {
                        "dialogue_id": key,
                        "transcript_hash": digest,
                        "source_id": r["id"],
                        "problem_id": r.get("problem_id"),
                        "config": config,
                        "solution": v["solution"],
                        "turns": turns,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            out.flush()
            accepted.add(key)
            unique.add(digest)
    if len(accepted) < args.count:
        raise ValueError(
            f"Only {len(accepted)} eligible verified dialogues. Partial output is retained; supply more eligible training problems or select a smaller target."
        )
    progress.replace(args.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("events", "bundle", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--count", type=int, default=1500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--url", default="http://localhost:8000/v1")
    p.add_argument("--teacher", default=TEACHER)
    p.add_argument("--revision", default=TEACHER_REV)
    p.add_argument("--cache", type=Path, default=Path("data/source"))
    generate(p.parse_args())
