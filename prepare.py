"""Question-level imports and causal dialogue annotations."""

import argparse
import ast
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen
import shutil

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
DIALOGUE_REV = "c61f335f89005161b6ef439872cc1735bee26745"
BASE = f"https://raw.githubusercontent.com/umass-ml4ed/dialogue-kt/{DIALOGUE_REV}/data/annotated"


def jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def fetch(directory, name):
    location = directory / name
    if not location.exists():
        directory.mkdir(parents=True, exist_ok=True)
        temp = location.with_suffix(".part")
        with urlopen(f"{BASE}/{name}", timeout=120) as src, temp.open("wb") as out:
            shutil.copyfileobj(src, out)
        temp.replace(location)
    return location


def rows(path, **options):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        header = f.readline()
        f.seek(0)
        options.setdefault("delimiter", "\t" if "\t" in header else ",")
        yield from csv.DictReader(f, **options)


def dialogue(args):
    if args.comta:
        files = [(args.comta, "comta")]
    else:
        files = [
            (fetch(args.cache, "mathdial_train_atc.csv"), "train"),
            (fetch(args.cache, "mathdial_test_atc.csv"), "test"),
        ]
    for path, split in files:
        for i, row in enumerate(rows(path)):
            d = ast.literal_eval(row["dialogue"])
            a = ast.literal_eval(row["annotation"])
            if not d or "error" in a:
                continue
            meta = ast.literal_eval(row["meta_data"])
            turns = []
            # The query contains the problem and/or teacher's pre-reply turn only.
            problem = row.get("question", "").strip()
            final_probe = None
            for j, t in enumerate(d):
                label = a.get(f"turn {t['turn']}", {})
                kcs = label.get("kcs") or []
                correct = label.get("correct")
                teacher = str(t.get("teacher") or "").strip()
                question = problem or teacher
                if j == len(d) - 1 and question:
                    final_probe = {
                        "history": len(turns),
                        "text": question,
                        "t": len(turns),
                    }
                if j == len(d) - 1 and kcs:
                    if correct is not None and "expected_result" in meta:
                        correct = meta["expected_result"] == "Answer Accepted"
                    elif correct is not None:
                        correct = {"Yes": True, "No": False}.get(
                            meta.get("self_correctness")
                        )
                if correct not in (False, True) or not kcs:
                    continue
                if not question:
                    continue
                item = hashlib.sha256(question.encode()).hexdigest()[:24]
                event = {
                    "item": item,
                    "text": question,
                    "kcs": kcs,
                    "y": int(correct),
                    "t": len(turns),
                    "prompt": teacher,
                    "student": t.get("student", ""),
                }
                if (
                    split == "train"
                    and not correct
                    and row.get("teacher_described_confusion", "").strip()
                ):
                    event["tag"] = row["teacher_described_confusion"].strip()
                turns.append(event)
            if turns:
                yield {
                    "id": f"{split}-{i}",
                    "split": split,
                    "timed": False,
                    "turns": turns,
                    "problem_id": row.get("qid", ""),
                    "resolution": meta.get("self_correctness"),
                    "problem": problem,
                    "reference": row.get("ground_truth", ""),
                    "final_probe": final_probe,
                }


def epoch_hours(s):
    t = str(s).strip()
    try:
        v = float(t)
    except ValueError:
        dt = datetime.fromisoformat(t.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp() / 3600
    unit = 1e6 if abs(v) > 1e14 else (1e3 if abs(v) > 1e11 else 1.0)
    return v / (3600 * unit)


def from_logs(events, minimum=1):
    learners = defaultdict(list)
    for uid, time, event in events:
        learners[str(uid)].append((time, event))
    for uid, records in learners.items():
        if len(records) < minimum:
            continue
        timed = records[0][0] is not None
        if timed:
            records.sort(key=lambda pair: pair[0])
        origin = records[0][0]
        turns = []
        for i, (ts, event) in enumerate(records):
            if timed != (ts is not None):
                raise ValueError(f"Mixed timestamp units for {uid}")
            event["t"] = (
                max(turns[-1]["t"] if turns else 0.0, ts - origin) if timed else i
            )
            turns.append(event)
        yield {"id": uid, "turns": turns, "timed": timed}


def assist(args):
    def events():
        grouped = {}
        for r in rows(args.logs):
            if r.get("original", "1").strip() in ("0", "0.0"):
                continue
            skill = r.get("skill_name", "").strip() or r.get("skill_id", "").strip()
            if not skill or skill.lower() in ("nan", "na", "null"):
                continue
            key = (r["user_id"], int(r["order_id"]))
            rec = grouped.setdefault(
                key, {"item": r["problem_id"], "kcs": [], "y": int(r["correct"])}
            )
            if (rec["item"], rec["y"]) != (r["problem_id"], int(r["correct"])):
                raise ValueError(f"Inconsistent duplicated question {key}")
            if skill not in rec["kcs"]:
                rec["kcs"].append(skill)
        for (u, _), r in sorted(grouped.items()):
            yield u, None, r

    yield from from_logs(events())


def junyi(args):
    topics = {r["name"]: r["topic"] for r in rows(args.catalog) if r.get("topic")}
    if args.topics:
        allowed = set(args.topics.read_text(encoding="utf8").splitlines())
        topics = {k: v for k, v in topics.items() if v in allowed}

    def events():
        for r in rows(args.logs):
            item = r.get("exercise") or r.get("exercise_name")
            if item not in topics:
                continue
            y = str(r["correct"]).lower()
            if y not in ("0", "1", "true", "false"):
                continue
            try:
                end = float(r["time_done"])
                duration = float(r["time_taken"])
            except (TypeError, ValueError):
                continue
            if not math.isfinite(end) or not math.isfinite(duration) or duration < 0:
                continue
            uid = r.get("user_id") or r.get("uuid")
            if not uid:
                raise ValueError("Junyi logs require a user_id or uuid column")
            # Preserve completion order when clamping reconstructed starts.
            yield (
                uid,
                epoch_hours(end),
                {
                    "start": epoch_hours(end) - duration / 3600,
                    "item": item,
                    "kcs": [topics[item]],
                    "y": int(y in ("true", "1")),
                },
            )

    for seq in from_logs(events(), 20):
        previous = 0.0
        origin = seq["turns"][0]["start"]
        seq["origin"] = origin
        for turn in seq["turns"]:
            previous = max(previous, turn.pop("start") - origin)
            turn["t"] = previous
        yield seq


def eedi(args):
    subjects = {
        int(r["SubjectId"]): (r["Name"], r["ParentId"]) for r in rows(args.subjects)
    }
    if args.graph_out:
        args.graph_out.parent.mkdir(parents=True, exist_ok=True)
        with args.graph_out.open("w", newline="", encoding="utf8") as f:
            w = csv.writer(f)
            w.writerow(["source", "target", "weight"])
            for name, parent in subjects.values():
                try:
                    k = int(float(parent))
                except (TypeError, ValueError):
                    continue
                if k in subjects and subjects[k][0] != name:
                    w.writerow([subjects[k][0], name, 1])
    question = {}
    for r in rows(args.catalog):
        ids = ast.literal_eval(r["SubjectId"])
        expanded = set()
        for k in ids:
            k = int(k)
            while k in subjects and k not in expanded:
                expanded.add(k)
                try:
                    k = int(float(subjects[k][1]))
                except (ValueError, TypeError):
                    break
        question[r["QuestionId"]] = [subjects[k][0] for k in sorted(expanded)]
    dates = {
        r["AnswerId"]: r["DateAnswered"]
        for r in rows(args.answers)
        if r.get("DateAnswered")
    }

    def events():
        for r in rows(args.logs):
            q = r["QuestionId"]
            aid = r["AnswerId"]
            if aid not in dates or not question.get(q):
                continue
            y = int(r["IsCorrect"])
            e = {"item": q, "y": y, "kcs": question[q]}
            if not y:
                e["tag"] = q + "::" + r["AnswerValue"]
            yield r["UserId"], epoch_hours(dates[aid]), e

    yield from from_logs(events())


def xes(args):
    # The release indexes question content and route descriptions separately.
    catalog = json.loads(args.catalog.read_text(encoding="utf8"))
    if args.kc_routes:
        skills = json.loads(args.kc_routes.read_text(encoding="utf8"))
        skills = {
            str(k): (" / ".join(map(str, v)) if isinstance(v, list) else str(v))
            for k, v in skills.items()
        }
        items = {str(k): v["content"] for k, v in catalog.items()}
    else:
        skills = catalog["skills"]
        items = catalog["items"]

    def events():
        for path in args.logs:
            for r in rows(path):
                fields = [
                    r[k].split(",")
                    for k in ("questions", "concepts", "responses", "timestamps")
                ]
                if len(set(map(len, fields))) != 1:
                    raise ValueError("Unequal question-level sequence lengths")
                mask = r.get("selectmasks", "")
                use = mask.split(",") if mask else ["1"] * len(fields[0])
                if len(use) != len(fields[0]):
                    raise ValueError("selectmasks length mismatch")
                for (q, ks, y, t), m in zip(zip(*fields), use):
                    if y not in ("0", "1") or q == "-1" or m in ("0", "-1"):
                        continue
                    yield (
                        r["uid"],
                        epoch_hours(t),
                        {
                            "item": q,
                            "text": items[q],
                            "kcs": [skills[k] for k in ks.split("_")],
                            "y": int(y),
                        },
                    )

    yield from from_logs(events())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="source", required=True)
    d = sub.add_parser("dialogue")
    d.add_argument("--cache", type=Path, default=Path("data/source"))
    d.add_argument(
        "--comta", type=Path, help="Local authorized evaluation copy of comta_atc.csv"
    )
    for name in ("assist", "junyi", "eedi", "xes"):
        parser = sub.add_parser(name)
        parser.add_argument(
            "--logs", type=Path, nargs="+" if name == "xes" else None, required=True
        )
        if name != "assist":
            parser.add_argument("--catalog", required=True, type=Path)
        if name == "junyi":
            parser.add_argument("--topics", type=Path)
        if name == "xes":
            parser.add_argument("--kc-routes", type=Path)
        if name == "eedi":
            parser.add_argument("--graph-out", type=Path)
            parser.add_argument("--answers", required=True, type=Path)
            parser.add_argument("--subjects", required=True, type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    staging = args.output.with_suffix(".partial")
    count = 0
    with staging.open("w", encoding="utf8") as f:
        for seq in {
            "dialogue": dialogue,
            "assist": assist,
            "eedi": eedi,
            "junyi": junyi,
            "xes": xes,
        }[args.source](args):
            f.write(json.dumps(seq, ensure_ascii=False, allow_nan=False) + "\n")
            count += 1
    if not count:
        raise ValueError("No eligible sequences")
    staging.replace(args.output)
    print(f"{count} sequences")
