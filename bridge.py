"""Frozen Qwen2.5 decoding with a Perceiver prefix and rank-16 LoRA."""

import argparse
import hashlib
import json
from pathlib import Path
from random import Random
import torch
from torch import nn
from torch.nn import functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoTokenizer, AutoModelForCausalLM

from bundle import gpu
from prepare import jsonl
from run import load, restore
from session import Session, entropy, probes

MODEL = "Qwen/Qwen2.5-7B-Instruct"
REV = "a09a35458c702b33eeacc393d103063234e8bc28"


def checksum(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def trained_tutor(weights, ds, checkpoint):
    info = json.loads((weights / "config.json").read_text())
    if (info["fingerprint"], info["checkpoint_sha256"]) != (
        ds["fingerprint"],
        checksum(checkpoint),
    ):
        raise ValueError("Bridge and tracer must use the same checkpoint and fold")
    return Tutor(weights)


class Prefix(nn.Module):
    def __init__(self, hidden, dh=64, length=8):
        super().__init__()
        d = 192
        self.input = nn.Linear(dh + 1, d)
        self.queries = nn.Parameter(torch.randn(length, d) * 0.02)
        self.layers = nn.ModuleList(
            nn.ModuleList(
                [
                    nn.LayerNorm(d),
                    nn.MultiheadAttention(d, 6, batch_first=True),
                    nn.Sequential(
                        nn.LayerNorm(d),
                        nn.Linear(d, 2 * d),
                        nn.SiLU(),
                        nn.Linear(2 * d, d),
                    ),
                ]
            )
            for _ in range(2)
        )
        self.out = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 896), nn.SiLU(), nn.Linear(896, hidden)
        )

    def forward(self, vectors):
        kv = self.input(vectors)[None, :, :]
        q = self.queries[None, :, :]
        for norm, attn, ff in self.layers:
            q = q + attn(norm(q), kv, kv, need_weights=False)[0]
            q = q + ff(q)
        return self.out(q)


class Tutor:
    def __init__(self, weights=None, length=8):
        self.tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
        base = AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REV, torch_dtype=torch.bfloat16, device_map={"": "cuda"}
        )
        hidden = base.config.hidden_size
        if weights:
            info = json.loads((weights / "config.json").read_text())
            length = info["length"]
            self.lm = PeftModel.from_pretrained(base, weights / "lora").eval()
        else:
            self.lm = get_peft_model(
                base,
                LoraConfig(
                    r=16,
                    lora_alpha=32,
                    lora_dropout=0.0,
                    target_modules=[
                        "q_proj",
                        "k_proj",
                        "v_proj",
                        "o_proj",
                        "gate_proj",
                        "up_proj",
                        "down_proj",
                    ],
                    task_type="CAUSAL_LM",
                ),
            )
        self.prefix = Prefix(hidden, length=length).cuda()
        if weights:
            self.prefix.load_state_dict(load(weights / "prefix.pt"))
            self.prefix.eval()
        yes = self.tok.encode(" Yes", add_special_tokens=False)
        no = self.tok.encode(" No", add_special_tokens=False)
        if len(yes) != 1 or len(no) != 1:
            raise ValueError("Tokenizer must supply single Yes/No tokens")
        self.yn = [no[0], yes[0]]

    def inputs(self, prefix, prompt, system):
        ids = self.tok.apply_chat_template(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            add_generation_prompt=True,
            return_tensors="pt",
        ).cuda()
        tok = self.lm.get_input_embeddings()(ids)
        return torch.cat((prefix.to(tok.dtype), tok), dim=1)

    def probability(self, prefix, prompt):
        x = self.inputs(
            prefix,
            prompt,
            "Will the learner answer this question correctly? Answer Yes or No.",
        )
        logits = (
            self.lm(inputs_embeds=x, use_cache=False).logits[0, -1, self.yn].float()
        )
        return logits.softmax(-1)[1].clamp(1e-6, 1 - 1e-6)

    def hint_loss(self, prefix, prompt, student, hint):
        x = self.inputs(
            prefix,
            prompt + "\nLearner: " + student,
            "Give one diagnostic, non-revealing tutoring hint.",
        )
        ids = self.tok(
            hint,
            add_special_tokens=False,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).input_ids.cuda()
        ids = torch.cat([ids, ids.new_tensor([[self.tok.eos_token_id]])], 1)
        target = self.lm.get_input_embeddings()(ids)
        labels = torch.cat(
            (torch.full(x.shape[:2], -100, device=x.device, dtype=torch.long), ids),
            dim=1,
        )
        return self.lm(
            inputs_embeds=torch.cat([x, target], dim=1), labels=labels, use_cache=False
        ).loss

    @torch.inference_mode()
    def respond(
        self,
        prefix,
        prompt,
        student,
        system="Give one diagnostic, non-revealing tutoring hint.",
        max_tokens=160,
    ):
        x = self.inputs(
            prefix, prompt + ("\nLearner: " + student if student else ""), system
        )
        ids = self.lm.generate(
            inputs_embeds=x,
            attention_mask=torch.ones(x.shape[:2], device=x.device, dtype=torch.long),
            max_new_tokens=max_tokens,
            do_sample=False,
            pad_token_id=self.tok.eos_token_id,
        )
        return self.tok.decode(ids[0], skip_special_tokens=True).strip()


def align(args):
    if args.length < 1 or args.epochs < 1 or args.lr <= 0:
        raise ValueError("Positive prefix length, epochs and learning rate required")
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("Choose a fresh adapter directory")
    gpu()
    torch.manual_seed(args.seed)
    ds = load(args.bundle)
    fast = restore(ds, args.checkpoint)
    fast.requires_grad_(False)
    tutor = Tutor(length=args.length)
    tutor.lm.train()
    tutor.lm.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    opt = torch.optim.AdamW(
        [
            p
            for p in list(tutor.prefix.parameters()) + list(tutor.lm.parameters())
            if p.requires_grad
        ],
        lr=args.lr,
    )
    source = list(jsonl(args.dialogues))
    if not source:
        raise ValueError("Empty alignment corpus")
    rng = Random(args.seed)
    lookup = {s["id"]: s for s in ds["sequences"] if s["split"] == "train"}
    for epoch in range(args.epochs):
        order = source.copy()
        rng.shuffle(order)
        for record in order:
            if record.get("config", {}).get("fold") != ds["fingerprint"]:
                raise ValueError(
                    "Alignment record belongs to a different training fold"
                )
            s = lookup[record["source_id"]]
            session = Session(fast)
            opt.zero_grad(set_to_none=True)
            if not record["turns"]:
                raise ValueError("Empty dialogue")
            for j, e in enumerate(record["turns"]):
                i = e["source_turn"]
                if not 0 <= i < len(s["q"]) or e["prompt"] != ds["texts"][s["q"][i]]:
                    raise ValueError("Alignment turn does not match its source problem")
                turn = session.predict(int(s["q"][i]), int(s["set"][i]), float(j))
                prefix = tutor.prefix(probes(fast, turn))
                prompt = e["prompt"]
                p = tutor.probability(prefix, prompt)
                mem = turn.reading["p"][0].detach()
                kl = mem * torch.log(mem / p) + (1 - mem) * torch.log(
                    (1 - mem) / (1 - p)
                )
                kt = F.binary_cross_entropy(p, p.new_tensor(float(e["y"])))
                loss = (
                    tutor.hint_loss(prefix, prompt, e["student"], e["hint"])
                    + 0.5 * kt
                    + 0.3 * kl
                )
                (loss / len(record["turns"])).backward()
                session.observe(e["y"])
            opt.step()
    args.out.mkdir(parents=True, exist_ok=True)
    tutor.lm.save_pretrained(args.out / "lora")
    torch.save(tutor.prefix.state_dict(), args.out / "prefix.pt")
    (args.out / "config.json").write_text(
        json.dumps(
            {
                "length": args.length,
                "fingerprint": ds["fingerprint"],
                "checkpoint_sha256": checksum(args.checkpoint),
                "model": MODEL,
                "revision": REV,
                "dialogues": len(source),
            }
        ),
        encoding="utf8",
    )


def forecast(tutor, session, turn, prompt, threshold=0.62, force=False):
    with torch.no_grad():
        mem = turn.reading["p"][0]
        if not force and entropy(mem).item() <= threshold:
            return mem.item(), False
        prefix = tutor.prefix(probes(session.model, turn))
        return (0.5 * (mem + tutor.probability(prefix, prompt))).item(), True


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("bundle", "checkpoint", "dialogues", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--length", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-4)
    align(p.parse_args())
