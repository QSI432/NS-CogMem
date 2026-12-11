"""Cognitive-prefix tutoring with official downstream prompts and scoring adapters."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from urllib.request import urlopen

import torch
import yaml
from math_verify import parse, verify
from alignment_data import math_value
from bridge import trained_tutor
from bundle import gpu
from dialogues import ExternalKeys
from prepare import jsonl
from run import load, restore
from session import Session, probes

MATH_URL = "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl"
TASKS = (
    "student_solution_correctness",
    "mistake_location",
    "mistake_correction",
    "scaffolding_generation",
    "scaffolding_generation_hard",
    "pedagogy_following_hard",
)


def norm(text):
    return " ".join(str(text).casefold().split())


def histories(path):
    bank = defaultdict(list)
    if path:
        for r in jsonl(path):
            if r.get("split") != "test":
                continue
            for e in r["turns"]:
                if e.get("student"):
                    bank[(norm(r["problem"]), norm(e["student"]))].append(e)
    return bank


def prefix_for(model, tutor, external, question, conversation, bank):
    learner = Session(model)
    previous = [
        e["text"] for e in conversation if e.get("user", "").casefold() == "student"
    ]
    # The final learner utterance belongs to the task being scored.
    if conversation and conversation[-1].get("user", "").casefold() == "student":
        previous = previous[:-1]
    used = 0
    for utterance in previous:
        options = bank.get((norm(question), norm(utterance)), [])
        signatures = {(e["y"], tuple(sorted(e["kcs"]))) for e in options}
        if len(signatures) != 1:
            continue
        e = options[0]
        si, emb = external.resolve(e["text"], e["kcs"])
        learner.predict(0, si, float(used), emb)
        learner.observe(e["y"])
        used += 1
    si, emb = external.resolve(question)
    turn = learner.predict(0, si, float(used), emb)
    with torch.no_grad():
        return tutor.prefix(probes(model, turn)), used


def math500(model, tutor, external, args):
    with urlopen(MATH_URL, timeout=120) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if len(rows) != 500:
        raise ValueError("Unexpected MATH-500 snapshot")
    n = 0
    correct = 0
    with (args.out / "math500.jsonl").open("w", encoding="utf8") as out:
        for row in rows[: args.limit]:
            prefix, _ = prefix_for(model, tutor, external, row["problem"], [], {})
            answer = tutor.respond(
                prefix,
                row["problem"],
                "",
                "Solve the problem. Put the final answer inside a LaTeX boxed expression.",
                args.max_tokens,
            )
            gold = math_value(row["answer"])
            candidate = parse(answer, fallback_mode="no_fallback")
            hit = bool(gold and candidate and verify(gold, candidate))
            correct += hit
            n += 1
            out.write(
                json.dumps({"id": row["unique_id"], "response": answer, "correct": hit})
                + "\n"
            )
    return {"n": n, "accuracy": correct / n}


def bench(model, tutor, external, args):
    if args.benchmark is None:
        raise ValueError("Provide the pinned MathTutorBench checkout")
    root = args.benchmark.resolve()
    sys.path.insert(0, str(root))
    from tasks.base import TaskConfig
    from registry import TaskRegistry

    cfg = yaml.safe_load(
        (root / "configs" / (args.task + ".yaml")).read_text(encoding="utf8")
    )
    if cfg["dataset_path"].startswith("datasets/"):
        cfg["dataset_path"] = str(root / cfg["dataset_path"])
    config = TaskConfig(**cfg)
    task = TaskRegistry.get_task(config.name)(config)
    bank = histories(args.history)
    pred = []
    targets = []
    generations = []
    matched = 0
    total_prior = 0
    with (args.out / (config.name + ".jsonl")).open("w", encoding="utf8") as out:
        for i, ex in enumerate(task.get_test_examples()[: args.limit]):
            ex["shots"] = config.few_shot_samples
            convo = ex.get("conversation_json") or []
            if not convo:
                for line in str(ex.get("dialog_history", "")).splitlines():
                    who, sep, what = line.partition(":")
                    if sep and who.strip().lower() in ("teacher", "student", "tutor"):
                        convo.append({"user": who.strip(), "text": what.strip()})
                if ex.get("student_chat_solution"):
                    convo.append(
                        {"user": "Student", "text": ex["student_chat_solution"]}
                    )
            pref, used = prefix_for(model, tutor, external, ex["question"], convo, bank)
            matched += used > 0
            total_prior += used
            prompt = task.get_system_prompt(ex)
            response = tutor.respond(
                pref,
                prompt,
                "",
                "Follow the task instructions and output format.",
                args.max_tokens,
            )
            stops = [config.stop] if isinstance(config.stop, str) else config.stop or []
            for stop in stops:
                if stop:
                    response = response.split(stop, 1)[0]
            prediction = task.parse_response(response)
            pred.append(prediction)
            targets.append(task.format_ground_truth(ex))
            out.write(
                json.dumps({"id": i, "generated": response, "history_updates": used})
                + "\n"
            )
            if "scaffolding" in config.name or "pedagogy" in config.name:
                generations.append(
                    {
                        "problem": ex["question"],
                        "reference_solution": ex.get("reference_solution", ""),
                        "dialog_history": ex["conversation_json"],
                        "dialog_formatted": ex["dialog_history"],
                        "ground_truth_response": ex["ground_truth_response"],
                        "generated_teacher_utterance": prediction,
                    }
                )
    metric = task.compute_metrics(pred, targets)
    scores = {config.name: metric}
    if generations:
        (args.out / ("generations-NSCogMem-" + config.name + ".json")).write_text(
            json.dumps(generations), encoding="utf8"
        )
        dest = args.out / "results-NSCogMem.yaml"
        aggregate = yaml.safe_load(dest.read_text()) or {} if dest.exists() else {}
        aggregate.update(scores)
        dest.write_text(yaml.safe_dump(aggregate), encoding="utf8")
    return {
        "task": config.name,
        "n": len(pred),
        "matched_examples": matched,
        "history_updates": total_prior,
        "official_task_metrics": metric,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("math500", *TASKS))
    for n in ("bundle", "checkpoint", "bridge", "out"):
        p.add_argument("--" + n, type=Path, required=True)
    p.add_argument("--benchmark", type=Path)
    p.add_argument("--history", type=Path)
    p.add_argument("--limit", type=int)
    p.add_argument("--max-tokens", type=int, default=768)
    args = p.parse_args()
    if (args.limit is not None and args.limit <= 0) or args.max_tokens < 1:
        raise ValueError("Expected positive limits")
    gpu()
    ds = load(args.bundle)
    model = restore(ds, args.checkpoint)
    tutor = trained_tutor(args.bridge, ds, args.checkpoint)
    external = ExternalKeys(ds, model)
    args.out.mkdir(exist_ok=True, parents=True)
    result = (math500 if args.task == "math500" else bench)(
        model, tutor, external, args
    )
    (args.out / (args.task + "-metrics.json")).write_text(
        json.dumps(result, indent=2), encoding="utf8"
    )
