"""Decompose exact overlap into channel mismatch and spatial mismatch at fixed counts."""
from pathlib import Path
import csv
import hashlib
import itertools
import json
import statistics

folder = Path(__file__).parent / "results/spatial-tjaeldba"
source = json.loads((folder / "source.json").read_text())
raw = Path(source["path"]).read_bytes()
assert hashlib.sha256(raw).hexdigest() == source["sha256"]
rows = []
for name in ["lassonet", "adv_lassonet"]:
    masks = {p["seed"]: set(p["selected_indices"]) for p in json.loads(raw)["pairs"]
             if p["selector"] == name}
    group = []
    for a, b in itertools.combinations(sorted(masks), 2):
        left, right = masks[a], masks[b]
        # After removing identical features, the only remaining same-site matches
        # are one red-only vs one green-only feature.
        shared = len(left & right)
        cross = sum((i + 784) % 1568 in right - left for i in left - right)
        total = len(left) + len(right)
        exact = shared / (total - shared)
        relaxed = (shared + cross) / (total - shared - cross)
        common = {i % 784 for i in left} & {i % 784 for i in right}
        group.append(dict(method=name, seed_a=a, seed_b=b, exact=exact, channel_free=relaxed,
                          shared_sites=len(common), opposite_only=cross, opposite_rate=cross/len(common)))
    rows.extend(group)
    for col in ["exact", "channel_free", "shared_sites", "opposite_only", "opposite_rate"]:
        print(name, col, statistics.mean(row[col] for row in group))
with (folder / "channel_matches.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
