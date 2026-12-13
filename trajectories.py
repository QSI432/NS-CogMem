"""Within-split semantic grouping for constructed learner trajectories."""

import json
from collections import defaultdict
from random import Random
import numpy as np
from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment


def combined(ds, streams, manifest):
    by_id = {s["id"]: s for s in streams}
    if manifest:
        paths = json.loads(manifest.read_text(encoding="utf8"))
        flat = [uid for group in paths for uid in group]
        if any(not 1 <= len(group) <= 5 for group in paths) or sorted(flat) != sorted(
            by_id
        ):
            raise ValueError("MultiSession manifest must partition the selected split")
        return [[by_id[u] for u in path] for path in paths]
    train = [s for s in ds["sequences"] if s["split"] == "train"]
    emb = ds["item_emb"]
    if emb is None:
        raise ValueError("Expected a text-rich bundle")
    clusters = KMeans(n_clusters=min(24, len(train)), n_init=10, random_state=0).fit(
        np.stack([emb[s["q"][0]].numpy() for s in train])
    )
    # Allocate whole five-session groups to semantic units. Only the final
    # group may be short, which avoids one partial trajectory per cluster.
    distances = clusters.transform(np.stack([emb[s["q"][0]].numpy() for s in streams]))
    nearest = np.bincount(distances.argmin(axis=1), minlength=clusters.n_clusters)
    capacity = (nearest // 5) * 5
    remainder = len(streams) - int(capacity.sum())
    for unit in np.argsort(-(nearest - capacity), kind="stable"):
        if not remainder:
            break
        n = min(remainder, 5)
        capacity[unit] += n
        remainder -= n
    slots = np.repeat(np.arange(clusters.n_clusters), capacity)
    _, assignment = linear_sum_assignment(distances[:, slots])
    units = defaultdict(list)
    for s, unit in zip(streams, slots[assignment], strict=True):
        units[int(unit)].append(s)
    rng = Random(0)
    paths = []
    for group in units.values():
        rng.shuffle(group)
        paths.extend(group[i : i + 5] for i in range(0, len(group), 5))
    return paths


def training_streams(ds, streams):
    result = []
    for path in combined(ds, streams, None):
        offset = 0.0
        clocks = []
        for s in path:
            clocks.append(s["t"] + offset)
            offset += float(s["t"][-1]) + 1
        result.append(
            dict(
                id="|".join(s["id"] for s in path),
                timed=False,
                t=np.concatenate(clocks),
                **{
                    k: np.concatenate([s[k] for s in path])
                    for k in ("q", "set", "y", "tag")
                },
            )
        )
    return result
