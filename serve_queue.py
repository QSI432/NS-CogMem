"""Stage held-out cognitive prompts and decode them in a separate batched vLLM runtime."""

import argparse
import json
import os
from pathlib import Path

import torch


def stage(args):
    from bridge import trained_tutor
    from bundle import gpu
    from run import load, restore
    from session import Session, entropy, probes

    gpu()
    ds = load(args.bundle)
    if ds.get("protocol", "standard") != "standard":
        raise ValueError(
            "Use run.py evaluate for grouped or chronological deployment data"
        )
    model = restore(ds, args.checkpoint)
    tutor = trained_tutor(args.bridge, ds, args.checkpoint)
    dest = args.out
    dest.mkdir(parents=True, exist_ok=False)
    merged = tutor.lm.merge_and_unload()
    merged.save_pretrained(dest / "decoder")
    tutor.tok.save_pretrained(dest / "decoder")
    tutor.lm = merged.eval()
    shard = []
    seqno = 0

    def flush():
        nonlocal seqno
        if shard:
            torch.save(shard, dest / f"batch-{seqno:06d}.pt")
            seqno += 1
            shard.clear()

    with (dest / "fast.jsonl").open("w", encoding="utf8") as fp:
        for s in (s for s in ds["sequences"] if s["split"] == "test"):
            session = Session(model)
            for j, (q, k, t, y, tag) in enumerate(
                zip(s["q"], s["set"], s["t"], s["y"], s["tag"])
            ):
                turn = session.predict(int(q), int(k), float(t))
                p = turn.reading["p"][0]
                teacher, student = s["notes"][j] if s["notes"] else ("", "")
                request = (
                    (entropy(p).item() > args.threshold)
                    if args.action == "mac"
                    else bool(student and int(y) == 0)
                )
                event = {
                    "id": s["id"],
                    "turn": j,
                    "p": p.item(),
                    "y": int(y),
                    "slow": request,
                }
                fp.write(json.dumps(event) + "\n")
                if request:
                    system = "Will the learner answer this question correctly? Answer Yes or No."
                    prompt = "\n".join(filter(None, [ds["texts"][q], teacher]))
                    if args.action == "hint":
                        system = "Give one diagnostic, non-revealing tutoring hint."
                        prompt += "\nLearner: " + student
                    with torch.no_grad():
                        prefix = tutor.prefix(probes(model, turn))
                        emb = tutor.inputs(prefix, prompt, system)[0].cpu()
                    shard.append({"id": s["id"], "turn": j, "embedding": emb})
                    if len(shard) == args.batch:
                        flush()
                session.observe(int(y), int(tag))
    flush()
    (dest / "queue.json").write_text(
        json.dumps(
            {
                "action": args.action,
                "shards": seqno,
                "yn": tutor.yn,
                "threshold": args.threshold,
            }
        )
    )


def decode(args):
    # vLLM 0.10.2 handles embedded prompts in its V0 engine.
    os.environ["VLLM_USE_V1"] = "0"
    from vllm import LLM, SamplingParams

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    src = args.queue
    config = json.loads((src / "queue.json").read_text())
    yn = config["yn"]
    llm = LLM(
        model=str(src / "decoder"),
        enable_prompt_embeds=True,
        generation_config="vllm",
        enable_prefix_caching=False,
        dtype="bfloat16",
        max_model_len=args.context,
    )
    mac = config["action"] == "mac"
    params = (
        SamplingParams(
            temperature=1.0, max_tokens=1, logprobs=2, allowed_token_ids=yn, seed=0
        )
        if mac
        else SamplingParams(temperature=0.0, max_tokens=args.tokens)
    )

    def responses():
        for i in range(config["shards"]):
            batch = torch.load(
                src / f"batch-{i:06d}.pt", map_location="cpu", weights_only=True
            )
            output = llm.generate(
                [{"prompt_embeds": r["embedding"]} for r in batch],
                params,
                use_tqdm=False,
            )
            for row, result in zip(batch, output, strict=True):
                gen = result.outputs[0]
                if mac:
                    lp = gen.logprobs[0]
                    if not all(k in lp for k in yn):
                        raise RuntimeError(
                            "Decoder did not return both allowed Yes/No tokens"
                        )
                    value = torch.softmax(torch.tensor([lp[k].logprob for k in yn]), 0)[
                        1
                    ].item()
                else:
                    value = gen.text
                yield row["id"], row["turn"], value

    decoded = iter(responses())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(".partial")
    with (
        (src / "fast.jsonl").open(encoding="utf8") as fast,
        temp.open("w", encoding="utf8") as fp,
    ):
        for line in fast:
            row = json.loads(line)
            if row["slow"]:
                uid, t, val = next(decoded)
                if (uid, t) != (row["id"], row["turn"]):
                    raise ValueError("Queue order mismatch")
                if mac:
                    row["p_fast"] = row["p"]
                    row["p"] = (val + row["p"]) / 2
                else:
                    row["hint"] = val
            fp.write(json.dumps(row) + "\n")
        if next(decoded, None) is not None:
            raise ValueError("Extra rows in queue")
    temp.replace(args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest="command", required=True)
    a = subs.add_parser("stage")
    for name in ("bundle", "checkpoint", "bridge", "out"):
        a.add_argument("--" + name, type=Path, required=True)
    a.add_argument("--action", choices=["mac", "hint"], default="mac")
    a.add_argument("--threshold", type=float, default=0.62)
    a.add_argument("--batch", type=int, default=16)
    b = subs.add_parser("decode")
    b.add_argument("--queue", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--context", type=int, default=4096)
    b.add_argument("--tokens", type=int, default=160)
    args = parser.parse_args()
    if args.command == "stage":
        if args.batch <= 0:
            raise ValueError("Batch size must be positive")
        stage(args)
    else:
        decode(args)
