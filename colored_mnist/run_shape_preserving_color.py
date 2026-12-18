"""Compare unconstrained, random-color, and gradient-color AdLNet on Colored MNIST."""

import argparse
import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from sklearn.model_selection import train_test_split
import torch

from run_colored_mnist_color import FeatureBudgetError, color_features, train_and_score, write_snapshot


class ColorPerturbation:
    def __init__(self, mode, rho, seed, device):
        self.mode = mode
        self.rho = rho
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.audit = torch.zeros(4, device=device)

    def __call__(self, batch, gradient):
        red, green, blue = batch.reshape(len(batch), 3, -1).unbind(dim=1)
        toward_swap = green - red
        # Match the original full-batch RGB L2 budget, split evenly across images.
        image_radius = self.rho / len(batch) ** 0.5
        transfer_radius = image_radius / 2 ** 0.5
        eligible = toward_swap.abs() >= transfer_radius
        if self.mode == "random_color":
            direction = torch.rand(red.shape, generator=self.rng, device=red.device) * eligible
        else:
            grad_red, grad_green, _ = gradient.reshape(len(batch), 3, -1).unbind(dim=1)
            gain = (grad_red - grad_green) * toward_swap.sign()
            direction = gain.clamp_min(0) * eligible
            # If every feasible transfer decreases first-order loss, spend the
            # same radius in the least decreasing direction.
            best = gain.masked_fill(~eligible, -torch.inf).argmax(dim=1, keepdim=True)
            fallback = torch.zeros_like(direction).scatter_(1, best, 1) * eligible
            direction = torch.where(direction.any(dim=1, keepdim=True), direction, fallback)
        transfer = (
            transfer_radius * direction / direction.norm(dim=1, keepdim=True).clamp_min(1e-30)
        ) * toward_swap.sign()
        new_red = red + transfer
        new_green = (red + green) - new_red
        altered = torch.stack((new_red, new_green, blue), dim=1).reshape_as(batch)

        with torch.no_grad():
            delta = altered - batch
            errors = torch.stack((
                ((new_red + new_green) - (red + green)).abs().max(),
                (delta.norm(dim=1) - image_radius).abs().max(),
                (delta.norm() - self.rho).abs(),
                torch.maximum(-altered.min(), altered.max() - 1).clamp_min(0),
            ))
            self.audit = torch.maximum(self.audit, errors)
        return altered

    def checked_audit(self):
        names = ("rg_sum_error", "image_l2_budget_error", "batch_l2_budget_error", "pixel_range_error")
        errors = dict(zip(names, self.audit.tolist()))
        if any(not np.isfinite(value) or value > 1e-6 for value in errors.values()):
            raise RuntimeError(f"Perturbation audit failed: {errors}")
        return errors


def verify_toy_example(device):
    batch = torch.tensor([[0.9, 0.8, 0, 0, 0, 0], [0, 0, 0.8, 0.9, 0, 0]], device=device)
    gradient = torch.tensor([[-2., -1., 1., 1., 5., 5.], [2., 1., -1., -1., 5., 5.]], device=device)
    random_color = ColorPerturbation("random_color", 0.03, 42, device)
    gradient_color = ColorPerturbation("gradient_color", 0.03, 42, device)
    random_batch = random_color(batch, gradient)
    gradient_batch = gradient_color(batch, gradient)
    torch.testing.assert_close(gradient_batch[:, 4:], batch[:, 4:], rtol=0, atol=0)
    assert (((gradient_batch - batch) * gradient).sum(dim=1)
            >= ((random_batch - batch) * gradient).sum(dim=1) - 1e-7).all().item()
    gradient_color(batch, -gradient)
    random_color.checked_audit()
    gradient_color.checked_audit()


def load_private_model(path):
    spec = importlib.util.spec_from_file_location("color_pilot_adversarial", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.LassoNetSAMAligned


def with_color_perturbation(upstream, private_model, perturbation):
    def build_model(method, args, seed, device, input_dim):
        if not method.use_adv:
            return upstream.build_model(method, args, seed, device, input_dim)
        with patch.object(upstream, "LassoNetSAMAligned", private_model):
            model = upstream.build_model(method, args, seed, device, input_dim)
        model.color_perturbation = perturbation
        return model

    return SimpleNamespace(build_model=build_model, set_seed=upstream.set_seed,
                           choose_target_save=upstream.choose_target_save, MethodConfig=upstream.MethodConfig)


def write_comparison(path, rgb, shape, rows):
    fields = ["space", "method", "rho", "seed", "selected_count", "id_accuracy", "ood_accuracy",
              "recolored_ood_accuracy", "color_flip_rate", "error"]
    rgb_clean = next(row for row in rgb["rows"] if row["space"] == "rgb" and row["rho"] == 0)
    reference_rows = [{**rgb_clean, "method": "lassonet"}, *rows]
    reference_rows.extend({**row, "method": "lassonet" if row["rho"] == 0 else "original_adlnet"}
                          for row in shape["rows"])
    with path.open("x", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(reference_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--rgb-reference", required=True, type=Path)
    parser.add_argument("--shape-reference", required=True, type=Path)
    parser.add_argument("--color-reference", type=Path, help="Completed pilot to include in a budget sweep")
    parser.add_argument("--budgets", nargs="+", type=float, help="L2 budgets for both color-only methods")
    parser.add_argument("--private-model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    cli = parser.parse_args()
    if bool(cli.budgets) != bool(cli.color_reference):
        parser.error("--budgets and --color-reference must be supplied together")
    rgb = json.loads(cli.rgb_reference.read_text(encoding="utf-8"))
    shape = json.loads(cli.shape_reference.read_text(encoding="utf-8"))
    revision = subprocess.check_output(["git", "-C", str(cli.repo), "rev-parse", "HEAD"], text=True).strip()
    if any(reference["upstream_commit"] != revision for reference in (rgb, shape)):
        raise SystemExit("Both reference runs must use the same upstream commit as this run.")
    settings = rgb["config"].copy()
    shared = set(settings) - {"spaces", "output"}
    if any(settings[key] != shape["config"][key] for key in shared):
        raise SystemExit("RGB and R+G reference runs use different settings.")
    if (settings["runs"] != 1 or settings["refit"] != "clean" or len(settings["rho"]) != 1
            or settings["device"] != "cuda" or settings["torch_version"] != str(torch.__version__)):
        raise SystemExit("Expected the single-seed, CUDA, clean-refit pilot configuration.")
    original_rho, = settings["rho"]
    modes = ("random_color", "gradient_color")
    budgets = [original_rho]
    previous_rows = []
    if cli.budgets:
        if len(set(cli.budgets)) != len(cli.budgets) or any(
            not np.isfinite(rho) or rho <= original_rho for rho in cli.budgets
        ):
            parser.error("Sweep budgets must be distinct, finite, and above the reference budget")
        color = json.loads(cli.color_reference.read_text(encoding="utf-8"))
        if color["upstream_commit"] != revision or any(settings[key] != color["config"][key] for key in shared):
            raise SystemExit("The previous color-only run uses different settings.")
        previous_rows = color["rows"]
        expected = {(mode, original_rho) for mode in ("original_adlnet", *modes)}
        if len(previous_rows) != 3 or {(row["method"], row["rho"]) for row in previous_rows} != expected:
            raise SystemExit("The color reference must contain the three completed pilot conditions.")
        if any("error" in row for row in previous_rows):
            raise SystemExit("The color reference has failed conditions.")
        budgets = sorted(cli.budgets)
    else:
        modes = ("original_adlnet", *modes)
    settings.update(spaces=["rgb"], output=str(cli.output))
    args = argparse.Namespace(**settings)
    args.repo = cli.repo.resolve()
    args.data_root = Path(args.data_root)
    sys.path.insert(0, str(args.repo / "scripts"))
    import run_colored_mnist_comparison as upstream

    device = upstream.resolve_device(args.device)
    verify_toy_example(device)
    private_model = load_private_model(cli.private_model)
    seed = args.base_seed
    upstream.set_seed(seed)
    environments, tests = upstream.make_env_datasets(upstream.build_eval_config(args, device))
    features = color_features(np.concatenate([env.x.numpy() for env in environments]), "rgb")
    labels = np.concatenate([env.y.numpy() for env in environments])
    train_idx, val_idx = train_test_split(np.arange(len(labels)), test_size=args.val_size,
                                          random_state=seed, stratify=labels)
    id_test, ood = tests["id"], tests["ood"]
    evaluation = (color_features(id_test.x, "rgb"), id_test.y_true.numpy(),
                  color_features(ood.x, "rgb"), ood.y_true.numpy(),
                  color_features(ood.x.numpy()[:, ::-1], "rgb"))
    train = (features[train_idx], labels[train_idx])
    validation = (features[val_idx], labels[val_idx])
    baseline = next(row for row in rgb["rows"] if row["space"] == "rgb" and row["rho"] == original_rho)
    rows = []
    result = {"upstream_commit": revision, "config": settings, "device": device,
              "rgb_reference": str(cli.rgb_reference), "shape_reference": str(cli.shape_reference),
              "constrained_budget": "per-image RGB L2 = rho / sqrt(actual batch size)",
              "budgets": budgets, "rows": rows}
    if cli.color_reference:
        result["color_reference"] = str(cli.color_reference)
    for rho in budgets:
        method = upstream.MethodConfig("adv_lassonet", True, rho, args.adv_alpha, args.adv_delta)
        for mode in modes:
            pipeline = upstream
            if mode != "original_adlnet":
                perturbation = ColorPerturbation(mode, rho, seed, device)
                pipeline = with_color_perturbation(upstream, private_model, perturbation)
            print(f"Starting {mode}, rho={rho:g}, seed={seed} on {device}", flush=True)
            row = dict(space="rgb", method=mode, rho=rho, seed=seed)
            try:
                row.update(train_and_score(pipeline, args, method, seed, device, train, validation, evaluation))
            except FeatureBudgetError as error:
                row["error"] = str(error)
                print(f"  {error}", flush=True)
            else:
                if mode == "original_adlnet":
                    keys = ("selected_indices", "id_accuracy", "ood_accuracy", "color_flip_rate")
                    row["matches_rgb_reference"] = all(row[key] == baseline[key] for key in keys)
                else:
                    row["perturbation_audit"] = perturbation.checked_audit()
                print(f"  k={row['selected_count']}, OOD={row['ood_accuracy']:.3f}, "
                      f"recolor flips={row['color_flip_rate']:.3f}, {row['elapsed_seconds']:.1f}s", flush=True)
            rows.append(row)
            write_snapshot(cli.output, result)
    write_comparison(cli.output.with_name("comparison.csv"), rgb, shape, [*previous_rows, *rows])
    return int(any("error" in row for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
