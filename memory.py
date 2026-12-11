"""CUDA fast memory. Read the decayed prior-relative state before applying an observation."""

from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F
from curriculum import Projectors


class State(NamedTuple):
    w: torch.Tensor
    momentum: torch.Tensor
    count: torch.Tensor
    last: torch.Tensor

    def detached(self):
        return State(*(x.detach() for x in self))


class Memory(nn.Module):
    def __init__(
        self,
        data,
        dk=128,
        dh=64,
        ridge=0.1,
        mode="ridge",
        fourpl=True,
        forget=True,
        diagnostic=True,
    ):
        super().__init__()
        self.dk, self.dh, self.groups = dk, dh, data["groups"]
        if dk % self.groups:
            raise ValueError("Key width must be divisible by the number of domains")
        self.ridge, self.mode, self.fourpl, self.forget, self.diagnostic = (
            ridge,
            mode,
            fourpl,
            forget,
            diagnostic,
        )
        self.sets = list(data["sets"])
        self.train_sets = data["train_sets"]
        for attr, key in (
            ("concept", "skill_emb"),
            ("item", "item_emb"),
            ("tag", "tag_emb"),
            ("prox", "prox"),
            ("domain", "domain"),
            ("adj", "adj"),
        ):
            self.register_buffer(attr, data[key], persistent=False)
        width = max(map(len, self.sets))
        self.register_buffer(
            "members",
            torch.tensor([list(s) + [s[0]] * (width - len(s)) for s in self.sets]),
            persistent=False,
        )
        self.register_buffer(
            "mask",
            torch.arange(width)[None, :]
            < torch.tensor(list(map(len, self.sets)))[:, None],
            persistent=False,
        )
        self.offset = (
            None if self.item is not None else nn.Embedding(len(data["items"]), 768)
        )
        if self.offset is not None:
            nn.init.zeros_(self.offset.weight)
        self.prototypes = (
            nn.Embedding(len(data["tags"]), 768)
            if data["tags"] and self.tag is None
            else None
        )
        if self.prototypes is not None:
            nn.init.normal_(self.prototypes.weight, std=0.02)
        self.adapter = (
            None
            if data["id_only"]
            else nn.Sequential(nn.Linear(768, 1024), nn.SiLU(), nn.Linear(1024, 768))
        )
        self.cached_concept = None
        self.cached_item = None
        self.key = nn.Linear(1536, dk, bias=False)
        self.read = nn.Sequential(nn.Linear(dh, 256), nn.SiLU(), nn.Linear(256, 1))
        self.irt = nn.Linear(768, 4, bias=False)
        self.mis = nn.Linear(dh, 768, bias=False)
        self.prior = nn.Parameter(torch.empty(dh, dk))
        nn.init.normal_(self.prior, std=0.025)
        self.eta = nn.Linear(dk, 1, bias=False)
        self.theta = nn.Linear(dk + 2, 1, bias=False)
        self.mu = nn.Parameter(torch.zeros(()))
        self.clock = nn.Parameter(torch.zeros(3, self.groups))
        self.bank = None

    def adapt(self, e):
        return e + self.adapter(e) if self.adapter is not None else e

    def keys(self, e, q):
        return F.normalize(self.key(torch.cat([e, q], dim=-1)), dim=-1)

    def canonical(self):
        e = self.adapt(self.concept)
        return self.keys(e, e)

    @torch.no_grad()
    def refresh(self):
        self.cached_concept = None if self.training else self.adapt(self.concept)
        self.cached_item = (
            None
            if self.training or self.item is None
            else torch.cat([self.adapt(e) for e in self.item.split(512)])
        )
        self.bank = Projectors(
            self.canonical(),
            self.prox,
            self.sets,
            self.train_sets,
            self.ridge,
            "ridge" if self.mode == "grad-only" else self.mode,
        )

    def alignment(self):
        k = self.canonical().reshape(-1, self.groups, self.dk // self.groups)
        energy = k.square().sum(-1)
        return (
            energy.sum(-1) - energy.gather(1, self.domain[:, None]).squeeze(1)
        ).mean()

    def initial(self, t):
        w = self.prior[None].expand(len(t), -1, -1).half()
        return State(
            w,
            torch.zeros_like(w),
            torch.zeros(len(t), self.groups, device=w.device, dtype=torch.int32),
            t[:, None].float().expand(-1, self.groups).clone(),
        )

    def decay(self, previous, t, last, count):
        if not self.forget:
            return torch.ones_like(last)
        beta, rho, kappa = F.softplus(self.clock).clamp_min(1e-6)
        rate = rho / (1 + kappa * torch.log1p(count.float()))
        ratio = torch.log1p((t[:, None] - last).clamp_min(0) / beta) - torch.log1p(
            (previous[:, None] - last).clamp_min(0) / beta
        )
        return torch.exp(-rate * ratio)

    def enter(self, state, t):
        gamma = self.decay(state.last.amax(1), t, state.last, state.count)
        return (
            self.prior
            + (state.w.float() - self.prior)
            * gamma.repeat_interleave(self.dk // self.groups, dim=-1)[:, None, :]
        )

    def anchors(self, qi, si, item_override=None):
        members = self.members[si]
        mask = self.mask[si]
        # Encode each distinct concept/item once per batch and keep all outer derivatives.
        unique, rev = torch.unique(members, return_inverse=True)
        ce = (
            self.cached_concept[unique]
            if self.cached_concept is not None
            else self.adapt(self.concept[unique])
        )[rev.reshape(members.shape)]
        avg = (ce * mask[..., None]).sum(-2) / mask.sum(-1, keepdim=True)
        if item_override is not None:
            e = self.adapt(item_override)
        elif self.offset is None:
            unique, rev = torch.unique(qi, return_inverse=True)
            e = (
                self.cached_item[unique]
                if self.cached_item is not None
                else self.adapt(self.item[unique])
            )[rev.reshape(qi.shape)]
        else:
            e = avg + self.offset(qi)
        return self.keys(avg, e), self.keys(ce, e.unsqueeze(-2).expand_as(ce)), e, mask

    def readout(self, w, qi, si, item_override=None):
        key, per, e, mask = self.anchors(qi, si, item_override)
        h = F.silu(torch.einsum("...hk,...k->...h", w, key))
        hs = F.silu(torch.einsum("...hk,...ck->...ch", w, per))
        alpha = (self.read(hs).squeeze(-1) * mask).sum(-1) / mask.sum(-1)
        raw = self.irt(e)
        a, b = F.softplus(raw[..., 0]), raw[..., 1]
        latent = torch.sigmoid(a * (alpha - b))
        g, s = 0.25 * raw[..., 2].sigmoid(), 0.20 * raw[..., 3].sigmoid()
        p = g + (1 - g - s) * latent if self.fourpl else latent
        return dict(
            p=p.clamp(1e-6, 1 - 1e-6), h=h, mis=self.mis(h), key=key, a=a, b=b, g=g, s=s
        )

    def diagnostic_loss(self, read, tag, y):
        if not self.diagnostic or (self.prototypes is None and self.tag is None):
            return torch.zeros_like(y)
        safe = tag.clamp_min(0)
        target = (
            self.prototypes(safe)
            if self.prototypes is not None
            else self.adapt(self.tag[safe])
        )
        return (read["mis"] - target).square().sum(-1) * ((tag >= 0) & (y == 0))

    def chunk(self, state, batch, item_override=None):
        """Use parallel gradients at chunk entry; B=1 is the sequential online rule."""
        q, si, t, y, tag, valid = batch
        device = self.prior.device
        set_gpu = si.to(device)
        entry = self.enter(state, t[:, 0])
        w = entry[:, None, :, :].expand(-1, q.shape[1], -1, -1)
        if not w.requires_grad:
            w = w.detach().requires_grad_(True)
        read = self.readout(w, q, set_gpu, item_override)
        losses = F.binary_cross_entropy(
            read["p"], y, reduction="none"
        ) + 0.2 * self.diagnostic_loss(read, tag, y)
        loss = (losses * valid).sum()
        grad = torch.autograd.grad(
            loss, w, retain_graph=self.training, create_graph=False
        )[0].detach()
        projectors = self.bank.get(si)
        projected = grad @ projectors
        eta = self.eta(read["key"]).squeeze(-1).sigmoid()
        prev_time = torch.cat((state.last.amax(1, keepdim=True), t[:, :-1]), dim=1)
        eta = eta * torch.exp(-F.softplus(self.mu) * (t - prev_time).clamp_min(0))
        theta = (
            self.theta(
                torch.cat((read["key"], read["a"][..., None], read["b"][..., None]), -1)
            )
            .squeeze(-1)
            .sigmoid()
        )
        # Unit step-size cap. Zero-padded positions preserve the last true momentum.
        momentum = state.momentum.float()
        if self.mode != "grad-only":
            momentum = torch.where(
                valid[:, 0, None, None], momentum @ projectors[:, 0], momentum
            )
        increments = torch.zeros_like(momentum)
        last, count = state.last, state.count
        span = torch.ones_like(last)
        domain = self.domain[self.members[set_gpu]]
        hot = (
            F.one_hot(domain, self.groups).bool() & self.mask[set_gpu][..., None]
        ).any(dim=2)
        for j in range(q.shape[1]):
            v = valid[:, j]
            if j:
                ratio = self.decay(t[:, j - 1], t[:, j], last, count)
                span = span * torch.where(v[:, None], ratio, 1.0)
            change = (
                eta[:, j, None, None] * momentum
                - theta[:, j, None, None] * projected[:, j]
            )
            momentum = torch.where(v[:, None, None], change, momentum)
            increments = increments + torch.where(v[:, None, None], momentum, 0.0)
            active = hot[:, j] & v[:, None]
            count = count + (active & (count < 2147483647)).int()
            last = torch.where(active, t[:, j, None], last)
        w = (
            self.prior
            + (entry - self.prior)
            * span.repeat_interleave(self.dk // self.groups, dim=-1)[:, None, :]
            + increments
        )
        w = torch.where(valid[:, 0, None, None], w, state.w.float())
        new = State(w.half(), momentum.half(), count, last)
        return new, loss, read
