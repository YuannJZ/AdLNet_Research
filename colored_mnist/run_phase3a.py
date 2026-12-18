"""Five paired seeds for Phase 3A. Reuse the Phase 1/2 split, selection and clean refit."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

import resume_phase12 as shared
from run_colored_mnist_color import write_snapshot

cm = shared.cm
root = Path(__file__).resolve().parent
reference = root / "results/phase12-mvMVx9NK/results.json"
methods = ["lassonet", "adv_lassonet", "random_direction", "scaled_clean", "uniform_budget"]


class Intervention:
    def __init__(self, mode, seed, rho, alpha, eps):
        self.mode, self.rho, self.alpha, self.eps = mode, rho, alpha, eps
        self.rng = torch.Generator(device="cuda").manual_seed(seed)
        self.trace = []
        self.current = None
        self.max_error = 0.

    def finish(self):
        if self.current is None:
            return
        shape, color, energy, error = self.stats.tolist()
        if not np.isfinite([shape, color, energy, error]).all() or error > 1e-6:
            raise RuntimeError(f"Budget or numerical error at {self.current}: {error}")
        self.max_error = max(self.max_error, error)
        self.trace.append(dict(lam=float(self.current), batches=self.steps, shape_energy=shape,
                               color_energy=color, mean_delta_l2=energy/self.steps, max_error=error))
        if len(self.trace) % 50 == 0 or len(self.trace) == 1:
            print(f"{self.mode} path={len(self.trace)} lambda={self.current:.5g} "
                  f"mean batch L2={energy/self.steps:.6f}, max error={error:.2g}", flush=True)
        self.current = None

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
        if self.mode == "scaled_clean":
            return None
        norms = g.norm(dim=1, keepdim=True)
        if self.mode == "random_direction":
            target = self.rho * norms / (g.norm() + self.eps)
            direction = torch.randn(g.shape, device=g.device, generator=self.rng)
        elif self.mode == "uniform_budget":
            active = norms > 0
            target = self.rho * active / active.sum().clamp_min(1).sqrt()
            direction = g
        else:
            raise ValueError(self.mode)
        delta = F.normalize(direction, dim=1, eps=torch.finfo(g.dtype).tiny) * target
        self.stats[2] += delta.norm()
        error = (delta.norm(dim=1, keepdim=True) - target).abs().max()
        self.stats[3] = torch.maximum(self.stats[3], error)
        return delta

    def loss(self, model, criterion, xb, yb, grad, lam, clean):
        delta = self.perturb(grad.detach(), lam)
        if delta is None:
            return (1 + self.alpha) * clean
        return clean + self.alpha * criterion(model(xb.detach() + delta), yb)


def private_model(folder):
    # Keep the original optimization loop, substituting only its adversarial loss block.
    source = (root.parent / "src/models/adversarial_lassonet.py").read_bytes()
    if hashlib.sha256(source).hexdigest() != "1458ac19658b9249f07006a709f59220e06339608b5a970350d0fbbd6da0f809":
        raise RuntimeError("Upstream training code changed")
    code = source.decode()
    start = code.index("                        grad_for_perturb = grad.detach()")
    end = code.index("                    if grad_penalty_enabled and grad is not None:", start)
    path = folder / "phase3_model.py"
    code = code[:start] + "                        crit = self.intervention.loss(model, self.criterion, xb, yb, grad, lambda_, crit_clean)\n\n" + code[end:]
    if path.exists() and path.read_text() != code:
        raise RuntimeError("Model changed during resume")
    path.write_text(code)
    spec = importlib.util.spec_from_file_location("phase3_model", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.LassoNetSAMAligned


def train(args, method, seed, clean, model_class, step):
    intervention = Intervention(method, seed, args.adv_rho, args.adv_alpha, args.adv_delta)
    config = cm.MethodConfig(method, True, args.adv_rho, args.adv_alpha, args.adv_delta)
    with patch.object(cm, "LassoNetSAMAligned", model_class), patch.object(
            model_class, "intervention", intervention, create=True):
        result = shared.run_pair(args, seed, config, [clean], step)
    intervention.finish()
    if not intervention.trace:
        raise RuntimeError("No training batches recorded")
    result["gradient_trace"] = intervention.trace
    result["max_budget_error"] = intervention.max_error
    return result


def tables(folder, pairs):
    rows, summaries = [], []
    for name in methods:
        group = [p for p in pairs if p["selector"] == name]
        if not group:
            continue
        scores = [next(r for r in p["rows"] if r["refit"] == "lassonet") for p in group]
        rows.extend(scores)
        masks = [np.isin(np.arange(1568), p["selected_indices"]) for p in group]
        entry = dict(method=name, n=len(group),
                     jaccard=cm.mean_pairwise_jaccard(masks) if len(group)>1 else None)
        for metric in ("k", "id_accuracy", "ood_accuracy", "gap"):
            values = [r[metric] for r in scores]
            entry[metric] = np.mean(values)
            entry[metric+"_sd"] = np.std(values, ddof=1) if len(group)>1 else None
        summaries.append(entry)
    for filename, records in [("per_seed.csv", rows), ("summary.csv", summaries)]:
        path = folder / filename
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        tmp.replace(path)


def main(folder):
    raw = reference.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != "5bb52766d075c31b198034ae5dd6382e06a60d53da08ec62f31e3468e7489dfb":
        raise RuntimeError("Baseline changed")
    previous = json.loads(raw)
    args = argparse.Namespace(**previous["config"])
    assert torch.cuda.is_available() and str(torch.__version__) == previous["torch"]
    assert subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip() == previous["commit"]
    clean = cm.build_methods(args)[0]
    model_class = private_model(folder)
    output = folder / "results.json"
    state = dict(reference=str(reference), reference_sha256=digest, config=vars(args),
                 commit=previous["commit"], pairs=[], misses=[])
    if output.exists():
        state = json.loads(output.read_text())
        assert state["reference_sha256"] == digest
    else:
        write_snapshot(output, state)
    reference_pairs = previous["pairs"]
    tables(folder, reference_pairs + state["pairs"])
    for seed in range(args.base_seed, args.base_seed + args.runs):
        for method in methods[2:]:
            if any(p["seed"] == seed and p["selector"] == method for p in state["pairs"]):
                continue
            for step in [None, 1.005, 1.001]:
                if [seed, method, step] in state["misses"]:
                    continue
                try:
                    record = train(args, method, seed, clean, model_class, step)
                except shared.BudgetMiss as error:
                    print(error, flush=True)
                    state["misses"].append([seed, method, step])
                    write_snapshot(output, state)
                    continue
                assert {record["split_sha256"]} == {p["split_sha256"] for p in reference_pairs if p["seed"] == seed}
                state["pairs"].append(record)
                write_snapshot(output, state)
                tables(folder, reference_pairs + state["pairs"])
                print(f"Saved {len(state['pairs'])}/15", flush=True)
                break
    if len(state["pairs"]) != 15:
        raise RuntimeError("See misses in results.json for incomplete conditions")
    print("Completed 15/15", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
