"""Log original AdLNet gradient energy without changing its training objective."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import torch
import run_phase3a as base


class OriginalTrace(base.Intervention):
    @torch.no_grad()
    def perturb(self, g, lam):
        if self.current != lam:
            self.finish()
            self.current = lam
            self.steps = 0
            self.stats = torch.zeros(4, device=g.device, dtype=torch.float64)
        self.steps += 1
        red, green = g.chunk(2, dim=1)
        self.stats[0] += (red + green).square().sum() / 2
        self.stats[1] += (red - green).square().sum() / 2
        norm = torch.norm(g, p=2)
        delta = self.rho * g / (norm + self.eps)
        actual = delta.norm()
        self.stats[2] += actual
        self.stats[3] = torch.maximum(self.stats[3], (actual - self.rho*norm/(norm+self.eps)).abs())
        return delta


def save_tables(folder, pairs):
    rows = []
    for pair in pairs:
        for point in pair["gradient_trace"]:
            rows.append(dict(seed=pair["seed"], **point))
    for filename, data in [("energy.csv", rows), ("summary.csv", [p["comparison"] for p in pairs])]:
        path = folder / filename
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
        tmp.replace(path)


def main(folder):
    raw = base.reference.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == "5bb52766d075c31b198034ae5dd6382e06a60d53da08ec62f31e3468e7489dfb"
    prior = json.loads(raw)
    args = argparse.Namespace(**prior["config"])
    assert torch.cuda.is_available() and str(torch.__version__) == prior["torch"]
    assert subprocess.check_output(["git", "-C", str(base.root), "rev-parse", "HEAD"], text=True).strip() == prior["commit"]
    clean, adv = base.cm.build_methods(args)
    model_class = base.private_model(folder)
    output = folder / "results.json"
    state = dict(source=str(base.reference), source_sha256=digest, config=vars(args), pairs=[])
    if output.exists():
        state = json.loads(output.read_text())
        assert state["source_sha256"] == digest
    else:
        base.write_snapshot(output, state)
    original_choose = base.cm.choose_target_save
    for ref in prior["pairs"]:
        seed = ref["seed"]
        if ref["selector"] != adv.name or any(p["seed"] == seed for p in state["pairs"]):
            continue
        counts = []

        def observe(path, k):
            counts.extend((float(item.lambda_), int(item.selected.sum().item())) for item in path)
            return original_choose(path, k)

        steps = list(dict.fromkeys([ref.get("fine_step"), 1.005, 1.001]))
        for step in steps:
            counts.clear()
            try:
                with patch.object(base, "Intervention", OriginalTrace), patch.object(
                        base.cm, "choose_target_save", observe):
                    pair = base.train(args, adv.name, seed, clean, model_class, step)
                break
            except base.shared.BudgetMiss as exc:
                print(exc, flush=True)
                if step == steps[-1]:
                    raise
        assert pair["split_sha256"] == ref["split_sha256"]
        trace = pair["gradient_trace"]
        assert len(trace) == len(counts)
        for point, (lam, k) in zip(trace, counts):
            assert point["lam"] == lam
            point["k"] = k
            energy = point["shape_energy"] + point["color_energy"]
            point["color_share"] = point["color_energy"] / energy if energy else None
        selected = next(p for p in trace if p["lam"] == pair["selected_lambda"])
        baseline = next(r for r in ref["rows"] if r["refit"] == clean.name)
        pair["comparison"] = dict(seed=seed, k=selected["k"],
            same_mask=pair["selected_indices"] == ref["selected_indices"],
            ood=pair["rows"][0]["ood_accuracy"], prior_ood=baseline["ood_accuracy"],
            dense_color_share=trace[0]["color_share"], selected_color_share=selected["color_share"])
        state["pairs"].append(pair)
        base.write_snapshot(output, state)
        save_tables(folder, state["pairs"])
        print(pair["comparison"], flush=True)
    assert len(state["pairs"]) == 5
    save_tables(folder, state["pairs"])
    print("Completed 5/5", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
