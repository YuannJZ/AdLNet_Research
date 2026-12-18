"""Run with /workspace/env.sh active. No training or image files needed."""
import csv
import hashlib
import itertools
import json
from pathlib import Path
from tempfile import mkdtemp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

root = Path(__file__).resolve().parent / "results"
source = root / "phase12-mvMVx9NK" / "results.json"
raw = source.read_bytes()
records = json.loads(raw)["pairs"]
names = {"lassonet": "LassoNet", "adv_lassonet": "AdLNet"}
seeds = list(range(42, 47))
pairs = list(itertools.combinations(seeds, 2))
out = Path(mkdtemp(prefix="spatial-", dir=root))
print(out, flush=True)


def save(name, rows):
    with (out / name).open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def jaccard(a, b):
    return len(a & b) / len(a | b)


def patches(points, size, dy=0, dx=0):
    return {(c, (y + dy) // size, (x + dx) // size) for c, y, x in points}


def scores(a, b):
    result = {"exact": jaccard(set(map(tuple, a)), set(map(tuple, b)))}
    for size in [2, 4, 7]:
        values = [jaccard(patches(a, size, y, x), patches(b, size, y, x))
                  for y, x in itertools.product(range(size), repeat=2)]
        result[f"patch{size}"] = values[0]
        result[f"offset{size}"] = np.mean(values)
    d = np.abs(a[:, None, :] - b[None, :, :])
    same_channel = d[:, :, 0] == 0
    distance = d[:, :, 1:].max(axis=2)
    for radius in [0, 1, 2, 3]:
        graph = csr_matrix(same_channel & (distance <= radius))
        matched = np.count_nonzero(maximum_bipartite_matching(graph, perm_type="column") >= 0)
        score = matched / (len(a) + len(b) - matched)
        if radius == 0:
            assert score == result["exact"]
        else:
            result[f"radius{radius}"] = score
    return result


def points(mask, merge):
    if merge:
        mask = mask.any(axis=0, keepdims=True)
    return np.argwhere(mask)


masks = {}
counts = []
for record in records:
    key = record["selector"], record["seed"]
    assert key not in masks
    indices = record["selected_indices"]
    assert len(set(indices)) == len(indices) == record["rows"][0]["k"]
    assert min(indices) >= 0 and max(indices) < 1568
    mask = np.zeros(1568, dtype=bool)
    mask[indices] = True
    masks[key] = mask.reshape(2, 28, 28)
    r, g = masks[key]
    counts.append(dict(method=key[0], seed=key[1], k=len(indices), red=r.sum(), green=g.sum(),
                       distinct_xy=(r | g).sum(), both_channels=(r & g).sum()))
assert set(masks) == set(itertools.product(names, seeds))
for seed in seeds:
    assert len({r["split_sha256"] for r in records if r["seed"] == seed}) == 1
save("counts.csv", counts)
detail = []
summary = []
leave_one_out = []
for merge in [False, True]:
    mode = "merged" if merge else "separate"
    tables = {}
    for method in names:
        data = [points(masks[method, s], merge) for s in seeds]
        by_seed = dict(zip(seeds, data))
        rows = [scores(by_seed[i], by_seed[j]) for i, j in pairs]
        for (i, j), row in zip(pairs, rows):
            detail.append(dict(channels=mode, method=method, seed_a=i, seed_b=j, **row))
        tables[method] = {k: np.array([row[k] for row in rows]) for k in rows[0]}
        freq = np.stack([masks[method, s] for s in seeds])
        if merge:
            freq = freq.any(axis=1)
        hist = np.bincount(freq.sum(axis=0).ravel(), minlength=6)
        print(mode, method, "frequency 0..5", hist)
    for metric in rows[0]:
        left, right = [tables[m][metric] for m in names]
        delta = right - left
        loo = []
        for seed in seeds:
            keep = [seed not in p for p in pairs]
            loo.append(delta[keep].mean())
            leave_one_out.append(dict(channels=mode, metric=metric, removed=seed,
                                      LassoNet=left[keep].mean(), AdLNet=right[keep].mean(),
                                      delta=loo[-1]))
        summary.append(dict(channels=mode, metric=metric, LassoNet=left.mean(), AdLNet=right.mean(),
                            delta=delta.mean(), lower_pairs=int((delta < 0).sum()),
                            loo_min=min(loo), loo_max=max(loo)))
        print(mode, metric, *(round(v, 4) for v in (left.mean(), right.mean(), delta.mean(), min(loo), max(loo))))
save("pairs.csv", detail)
save("summary.csv", summary)
save("leave_one_out.csv", leave_one_out)
(out / "source.json").write_text(json.dumps(dict(path=str(source), sha256=hashlib.sha256(raw).hexdigest(),
    seeds=seeds, patch="Top-left aligned occupied cells. offset averages all grid origins.",
    radius="Maximum one-to-one matching within Chebyshev radius. J=M/(A+B-M)."), indent=2))

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.spines.bottom": False,
                     "text.color": "#152945", "axes.labelcolor": "#152945"})
fig, axes = plt.subplots(2, 4, figsize=(13, 6.8), layout="constrained")
fig.suptitle("Colored MNIST   /   How often was each feature selected?", fontsize=17, fontweight="bold")
for row, (method, name) in enumerate(names.items()):
    stack = np.stack([masks[method, s] for s in seeds])
    maps = [stack[:, 0], stack[:, 1], stack.any(axis=1)]
    for col, array in enumerate(maps):
        ax = axes[row, col]
        im = ax.imshow(array.sum(axis=0), cmap="YlGnBu", vmin=0, vmax=5, interpolation="nearest")
        ax.set(xticks=[], yticks=[])
        if not row:
            ax.set_title(["Red channel", "Green channel", "Either channel"][col])
        if not col:
            ax.set_ylabel(name, fontsize=14, fontweight="bold")
    ax = axes[row, 3]
    matrix = np.full((5, 5), np.nan)
    for item in detail:
        if item["channels"] == "separate" and item["method"] == method:
            i, j = item["seed_a"]-42, item["seed_b"]-42
            matrix[i,j] = matrix[j,i] = item["exact"]
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=.7)
    for i,j in itertools.permutations(range(5), 2):
        ax.text(j,i, f"{matrix[i,j]:.2f}", ha="center", va="center",
                color="white" if matrix[i,j] > .43 else "#152945")
    ax.set(xticks=range(5), yticks=range(5), xticklabels=seeds, yticklabels=seeds)
    if not row:
        ax.set_title("Exact Jaccard by seed")
fig.colorbar(im, ax=axes[:, :3], location="bottom", shrink=.55, aspect=45, ticks=range(6),
             label="Number of seeds selecting the pixel")
fig.savefig(out / "maps.png", dpi=155)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
fig.subplots_adjust(left=.07, right=.98, top=.77, bottom=.23, wspace=.16)
fig.suptitle("Spatial overlap across five seeds", fontsize=18, fontweight="bold", y=.97)
keys = ["exact", "patch2", "patch4", "patch7", "radius1", "radius2", "radius3"]
for ax, mode in zip(axes, ["separate", "merged"]):
    x = np.arange(len(keys))
    ax.set_title("Red and green kept separate" if mode=="separate" else "Red and green merged", pad=12)
    ax.set_ylim(0, 1)
    ax.set_xticks(x, ["Exact", "2×2", "4×4", "7×7", "1 px", "2 px", "3 px"])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dae2eb")
    ax.axvline(3.5, color="#a5adb5", linestyle=":")
    for idx, (name, color) in enumerate(zip(names.values(), ["#175d91", "#ca562b"])):
        values = [next(r[name] for r in summary if r["channels"]==mode and r["metric"]==k) for k in keys]
        bars = ax.bar(x + (idx-.5)*.41, values, width=.39, color=color, label=name)
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    ax.set_xlabel("         Occupied patches                 Matching radius", labelpad=10)
axes[0].set_ylabel("Mean Jaccard across 10 seed pairs")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5,.91), ncol=2, frameon=False)
fig.text(.5,.025,"Patches use a fixed grid. Radius allows one-to-one matches, including diagonal shifts.",ha="center")
fig.savefig(out / "overlap.png", dpi=160)
