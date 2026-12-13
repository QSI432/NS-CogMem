"""Training-fold curriculum inference, graph diffusion and projector caching."""

import csv
from pathlib import Path

import numpy as np
import torch
from numba import njit
from sklearn.cluster import KMeans


@njit(cache=True)
def tally(out, offsets, flat, set_ids, times, labels, horizon, attempts):
    # At each source attempt, keep exactly the earliest later observation per target KC.
    count = out.shape[0]
    next_pos = np.full(count, -1, np.int64)
    end = len(set_ids)
    while end:
        start = end - 1
        while start > 0 and attempts[start - 1] == attempts[end - 1]:
            start -= 1
        # Questions submitted together cannot be each other's future evidence.
        for i in range(start, end):
            s = set_ids[i]
            for source in flat[offsets[s] : offsets[s + 1]]:
                for target in range(count):
                    j = next_pos[target]
                    if target != source and j >= 0 and times[j] - times[i] <= horizon:
                        out[source, target, 2 * labels[i] + labels[j]] += 1
        for i in range(end - 1, start - 1, -1):
            s = set_ids[i]
            for k in flat[offsets[s] : offsets[s + 1]]:
                next_pos[k] = i
        end = start


def curriculum(bundle, edges, id_only, groups, seed, edge_dropout=0.0):
    skills = bundle["skills"]
    n = len(skills)
    groups = min(groups, n)
    if edges:
        lookup = {s: i for i, s in enumerate(skills)}
        adj = torch.zeros(n, n, device="cuda")
        matched = 0
        with Path(edges).open(encoding="utf-8-sig", newline="") as f:
            for e in csv.DictReader(f):
                if e["source"] in lookup and e["target"] in lookup:
                    w = float(e["weight"])
                    if not np.isfinite(w) or w < 0:
                        raise ValueError("Expected nonnegative edge weight")
                    adj[lookup[e["source"]], lookup[e["target"]]] = w
                    matched += 1
        if not matched:
            raise ValueError("No curriculum edges matched KC names")
    else:
        tensors = bundle["sets"]
        offsets = np.cumsum([0] + [len(s) for s in tensors])
        flat = np.concatenate(tensors).astype(np.int64)
        out = np.zeros((n, n, 4), dtype=np.int64)
        for s in bundle["sequences"]:
            if s["split"] != "train":
                continue
            tally(
                out,
                offsets,
                flat,
                s["set"],
                s["t"],
                s["y"],
                720.0 if s["timed"] else 50.0,
                s["attempt"]
                if s.get("attempt") is not None
                else np.arange(len(s["y"]), dtype=np.int32),
            )
        counts = torch.as_tensor(out, device="cuda", dtype=torch.float32)
        p0 = (counts[:, :, 1] + 1) / (2 + counts[:, :, :2].sum(-1))
        p1 = (counts[:, :, 3] + 1) / (2 + counts[:, :, 2:].sum(-1))
        weight = (p1 - p0).clamp_min(0) * (counts.sum(-1) >= 20)
        if not id_only:
            emb = torch.nn.functional.normalize(bundle["skill_emb"].cuda(), dim=-1)
            weight = weight * (emb @ emb.T).clamp_min(0)
        vals, inds = weight.topk(min(5, n), dim=0)
        adj = torch.zeros_like(weight).scatter_(0, inds, vals)
    if edge_dropout:
        generator = torch.Generator(device=adj.device).manual_seed(seed)
        adj = adj * (
            torch.rand(adj.shape, device=adj.device, generator=generator)
            >= edge_dropout
        )
    adj.fill_diagonal_(0)
    sym = (adj + adj.T) * 0.5
    inv = sym.sum(1).clamp_min(1e-12).rsqrt()
    lap = torch.eye(n, device="cuda") - inv[:, None] * sym * inv[None, :]
    eigen, vectors = torch.linalg.eigh(lap.double())
    heat = (vectors * torch.exp(-1.5 * eigen)) @ vectors.T
    prox = (heat / heat.diag()[:, None]).clamp(0, 1).float()
    features = torch.nn.functional.normalize(vectors[:, :groups], dim=-1).cpu().numpy()
    domains = KMeans(n_clusters=groups, n_init=10, random_state=seed).fit_predict(
        features
    )
    return adj.cpu(), prox.cpu(), torch.as_tensor(domains, dtype=torch.long)


class Projectors:
    def __init__(self, keys, proximity, sets, train_sets, ridge=0.1, mode="ridge"):
        if ridge <= 0:
            raise ValueError("ridge must be positive")
        self.keys = keys.detach().float()
        self.prox = proximity
        self.sets = sets
        self.ridge = ridge
        self.mode = mode
        self.eye = torch.eye(keys.shape[1], device=keys.device)
        self.ids = sorted(
            set(train_sets) | {i for i, s in enumerate(sets) if len(s) == 1}
        )
        self.lookup = {k: i for i, k in enumerate(self.ids)}
        chunks = [self.build(self.ids[i : i + 24]) for i in range(0, len(self.ids), 24)]
        self.bank = torch.cat(chunks) if chunks else self.eye[None, :0]
        self.extra = {}

    @torch.no_grad()
    def build(self, indices):
        if self.mode == "identity":
            return self.eye.expand(len(indices), -1, -1).clone()
        groups = [self.sets[i] for i in indices]
        width = max(map(len, groups))
        idx = torch.tensor(
            [list(g) + [g[0]] * (width - len(g)) for g in groups],
            device=self.keys.device,
        )
        weight = (1 - self.prox[idx].amax(1)).clamp(0, 1)
        cov = (self.keys.T[None, :, :] * weight[:, None, :]) @ self.keys
        if self.mode == "hard":
            eig, vec = torch.linalg.eigh(cov)
            keep = eig <= eig[:, -1:].clamp_min(1) * 1e-6
            return (vec * keep[:, None, :]) @ vec.transpose(-1, -2)
        return self.ridge * torch.cholesky_inverse(
            torch.linalg.cholesky(cov + self.ridge * self.eye)
        )

    def get(self, ids):
        shape = ids.shape
        flat = ids.ravel().tolist()
        unseen = sorted(set(flat) - self.lookup.keys() - self.extra.keys())
        if unseen:
            self.extra.update(zip(unseen, self.build(unseen).unbind()))
        pos = torch.tensor(
            [self.lookup.get(k, 0) for k in flat], device=self.keys.device
        )
        result = self.bank.index_select(0, pos)
        for j, k in enumerate(flat):
            if k in self.extra:
                result[j] = self.extra[k]
        return result.reshape(*shape, *self.eye.shape)
