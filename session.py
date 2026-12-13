"""Two-stage online tracing over a single learner's compact CUDA state."""

from dataclasses import dataclass
import torch
from torch.nn import functional as F
from memory import State


@dataclass
class Turn:
    item: int
    skill_set: int
    t: float
    text_emb: object
    decayed: torch.Tensor
    reading: dict


class Session:
    def __init__(self, model, initial_time=0.0):
        self.model = model
        self.state = model.initial(
            torch.tensor([initial_time], device="cuda")
        ).detached()
        self.pending = None

    @torch.no_grad()
    def predict(self, item, skill_set, time, text_emb=None):
        if self.pending is not None:
            raise RuntimeError("Finish the pending turn before starting another")
        t = torch.tensor([time], dtype=torch.float32, device="cuda")
        if not (torch.isfinite(t) & (t >= self.state.last.max())).item():
            raise ValueError("Expected a finite, nondecreasing timestamp")
        decayed = self.model.enter(self.state, t)
        q = torch.tensor([item], device="cuda")
        s = torch.tensor([skill_set], device="cuda")
        embedding = (
            None if text_emb is None else text_emb.to("cuda").float().reshape(1, 768)
        )
        reading = self.model.readout(decayed, q, s, embedding)
        self.pending = Turn(item, skill_set, time, embedding, decayed, reading)
        return self.pending

    def observe(self, y, tag=-1):
        turn = self.pending
        if turn is None:
            raise RuntimeError("Predict before applying a response")
        if y not in (0, 1):
            raise ValueError("Expected binary correctness")

        def tensor(x, dtype, device="cuda"):
            return torch.tensor([[x]], dtype=dtype, device=device)

        batch = (
            tensor(turn.item, torch.long),
            tensor(turn.skill_set, torch.long, "cpu"),
            tensor(turn.t, torch.float32),
            tensor(y, torch.float32),
            tensor(tag, torch.long),
            tensor(True, torch.bool),
        )
        extra = None if turn.text_emb is None else turn.text_emb[:, None, :]
        with torch.enable_grad():
            state, _, _ = self.model.chunk(self.state, batch, extra)
        self.state = state.detached()
        self.pending = None

    def persistent(self):
        if self.pending is not None:
            raise RuntimeError("Only committed state can be persisted")
        return {k: v.cpu() for k, v in self.state._asdict().items()}

    def restore(self, payload):
        if self.pending is not None:
            raise RuntimeError("A prediction is pending")
        for k, v in self.state._asdict().items():
            if payload[k].shape != v.shape or payload[k].dtype != v.dtype:
                raise ValueError("Incompatible state")
        self.state = State(*(payload[k].cuda() for k in State._fields))


@torch.no_grad()
def probes(model, turn):
    active = list(model.sets[turn.skill_set])
    prerequisites = torch.where((model.adj[:, active] > 0).any(dim=1))[0].tolist()
    idx = sorted(set(active + prerequisites))
    e = model.adapt(model.concept[idx])
    keys = model.keys(e, e)
    if model.tag is not None or model.prototypes is not None:
        tags = (
            model.adapt(model.tag) if model.tag is not None else model.prototypes.weight
        )
        sim = F.cosine_similarity(turn.reading["mis"], tags, dim=-1)
        nearest = tags[sim.topk(min(3, len(tags))).indices]
        keys = torch.cat((keys, model.keys(nearest, nearest)))
    z = F.silu(keys @ turn.decayed[0].T)
    return torch.cat((z, model.read(z).sigmoid()), dim=-1)


def entropy(p):
    p = p.clamp(1e-6, 1 - 1e-6)
    return -p * p.log() - (1 - p) * torch.log1p(-p)
