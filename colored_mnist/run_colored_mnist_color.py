"""Paired color-space and perturbation-radius runs using the upstream AdLNet pipeline."""

import argparse
import itertools
import json
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
import time

import numpy as np
from sklearn.model_selection import train_test_split


CHANNELS = {"rg": "RG", "rgb": "RGB", "yuv": "YUV", "yv": "YV", "shape": "S"}


class FeatureBudgetError(ValueError):
    pass


def color_features(images, space):
    """Convert [N, 2, H, W] red/green inputs using float channels without clipping."""
    images = np.asarray(images, dtype=np.float32)
    if images.ndim != 4 or images.shape[1] != 2:
        raise ValueError(f"Expected red/green ColoredMNIST images, got {images.shape}")
    red = images[:, 0]
    green = images[:, 1]
    if space == "rg":
        channels = images
    elif space == "rgb":
        channels = np.stack((red, green, np.zeros_like(red)), axis=1)
    elif space == "shape":
        channels = (red + green)[:, None]
    else:
        luma = 0.299 * red + 0.587 * green
        chroma_v = 0.877 * (red - luma)
        if space == "yuv":
            channels = np.stack((luma, -0.492 * luma, chroma_v), axis=1)
        elif space == "yv":
            channels = np.stack((luma, chroma_v), axis=1)
        else:
            raise ValueError(f"Unknown color space: {space}")
    return np.ascontiguousarray(channels.reshape(len(images), -1))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Existing AdLNet checkout")
    parser.add_argument("--output", type=Path, required=True, help="New JSON result file")
    parser.add_argument("--data-root", type=Path, help="MNIST dataset root, defaults to REPO/data")
    parser.add_argument("--spaces", nargs="+", choices=CHANNELS, default=["rgb", "yuv"])
    parser.add_argument("--rho", type=float, nargs="+", default=[0.03, 0.15])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--k-tolerance", type=int, default=5)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--lasso-epochs", type=int, default=20)
    parser.add_argument("--path-multiplier", type=float, default=1.02)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--train-subset-per-env", type=int, default=2000)
    parser.add_argument("--eval-subset", type=int, default=2000)
    parser.add_argument("--train-env-probs", default="0.1,0.2,0.3")
    parser.add_argument("--id-env-prob", type=float, default=0.2)
    parser.add_argument("--ood-env-prob", type=float, default=0.9)
    parser.add_argument("--intervention-env-prob", type=float, default=0.5)
    parser.add_argument("--label-flip-prob", type=float, default=0.0)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--adv-alpha", type=float, default=0.5)
    parser.add_argument("--adv-delta", type=float, default=1e-12)
    parser.add_argument("--refit", choices=["same", "clean"], default="same")
    parser.add_argument("--lasso-verbose", type=int, default=0)
    args = parser.parse_args()
    if not all(np.isfinite(rho) and rho > 0 for rho in args.rho):
        parser.error("--rho values must be positive. The clean baseline is always included.")
    if len(args.rho) != len(set(args.rho)) or len(args.spaces) != len(set(args.spaces)):
        parser.error("--rho and --spaces must have distinct values")
    if args.path_multiplier <= 1 or args.runs < 1 or args.k < 1 or args.k_tolerance < 0:
        parser.error("Require path multiplier > 1, runs and k > 0, and nonnegative k tolerance")
    args.repo = args.repo.resolve()
    args.data_root = (args.data_root or args.repo / "data").resolve()
    return args


def train_and_score(upstream, args, method, seed, device, train, validation, evaluation):
    upstream.set_seed(seed)
    started = time.perf_counter()
    x_train, y_train = train
    x_val, y_val = validation
    selector = upstream.build_model(method, args, seed, device, x_train.shape[1])
    selector.path_multiplier = args.path_multiplier
    path = selector.path(x_train, y_train, X_val=x_val, y_val=y_val, return_state_dicts=False)
    chosen = upstream.choose_target_save(path, args.k)
    mask = chosen.selected.cpu().numpy().astype(bool)
    count = int(mask.sum())
    if count == 0 or abs(count - args.k) > args.k_tolerance:
        raise FeatureBudgetError(f"Selected {count} features for k={args.k} ±{args.k_tolerance}")

    refit_method = method if args.refit == "same" else upstream.MethodConfig("lassonet", False)
    refit_args = argparse.Namespace(**vars(args))
    refit_args.hidden_dim = min(args.hidden_dim, max(1, (args.k - args.k_tolerance) // 2))
    final_model = upstream.build_model(refit_method, refit_args, seed, device, count)
    final_model.path(x_train[:, mask], y_train, X_val=x_val[:, mask], y_val=y_val,
                     lambda_seq=[], return_state_dicts=False)
    x_id, y_id, x_ood, y_ood, x_recolored = evaluation
    pred_id = final_model.predict(x_id[:, mask])
    pred_ood = final_model.predict(x_ood[:, mask])
    pred_recolored = final_model.predict(x_recolored[:, mask])
    return {
        "selected_count": count,
        "selected_lambda": float(chosen.lambda_),
        "selected_indices": np.flatnonzero(mask).tolist(),
        "id_accuracy": float(np.mean(pred_id == y_id)),
        "ood_accuracy": float(np.mean(pred_ood == y_ood)),
        "recolored_ood_accuracy": float(np.mean(pred_recolored == y_ood)),
        "color_flip_rate": float(np.mean(pred_ood != pred_recolored)),
        "elapsed_seconds": time.perf_counter() - started,
    }


def condition_summaries(rows):
    summaries = []
    for space, rho in dict.fromkeys((row["space"], row["rho"]) for row in rows):
        matched = [row for row in rows if row["space"] == space and row["rho"] == rho]
        valid = [row for row in matched if "error" not in row]
        summary = {"space": space, "rho": rho, "completed": len(valid), "failed": len(matched) - len(valid)}
        if valid:
            for metric in ("ood_accuracy", "id_accuracy", "color_flip_rate", "selected_count"):
                values = [row[metric] for row in valid]
                summary[metric] = float(np.mean(values))
                summary[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
            masks = [set(row["selected_indices"]) for row in valid]
            overlaps = [len(a & b) / len(a | b) for a, b in itertools.combinations(masks, 2)]
            summary["jaccard"] = float(np.mean(overlaps)) if overlaps else None
        summaries.append(summary)
    return summaries


def write_snapshot(path, payload):
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as temporary:
        json.dump(payload, temporary, indent=2)
        temporary.write("\n")
    Path(temporary.name).replace(path)


def main():
    args = parse_args()
    script_folder = args.repo / "scripts"
    if not (script_folder / "run_colored_mnist_comparison.py").is_file():
        raise SystemExit(f"Cannot find upstream ColoredMNIST script in {script_folder}")
    sys.path.insert(0, str(script_folder))
    import run_colored_mnist_comparison as upstream
    import torch

    device = upstream.resolve_device(args.device)
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but PyTorch could not find a GPU.")
    if device == "cpu":
        torch.set_num_threads(args.cpu_threads)
    revision = subprocess.run(["git", "-C", str(args.repo), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=False).stdout.strip()
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config["torch_version"] = str(torch.__version__)
    config["refit_hidden_dim"] = min(args.hidden_dim, max(1, (args.k - args.k_tolerance) // 2))
    rows = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump({"upstream_commit": revision, "device": device, "config": config, "rows": rows}, output)
    for seed in range(args.base_seed, args.base_seed + args.runs):
        upstream.set_seed(seed)
        environments, tests = upstream.make_env_datasets(upstream.build_eval_config(args, device))
        images = np.concatenate([env.x.numpy() for env in environments])
        labels = np.concatenate([env.y.numpy() for env in environments])
        train_idx, val_idx = train_test_split(np.arange(len(labels)), test_size=args.val_size,
                                              random_state=seed, stratify=labels)
        ood_images = tests["ood"].x.numpy()
        pixels = images.shape[2] * images.shape[3]
        for space in args.spaces:
            features = color_features(images, space)
            train = (features[train_idx], labels[train_idx])
            validation = (features[val_idx], labels[val_idx])
            evaluation = (color_features(tests["id"].x, space), tests["id"].y_true.numpy(),
                          color_features(ood_images, space), tests["ood"].y_true.numpy(),
                          color_features(ood_images[:, ::-1], space))
            for rho in [0.0, *args.rho]:
                method = upstream.MethodConfig("lassonet" if rho == 0 else "adv_lassonet",
                                               rho > 0, rho, args.adv_alpha, args.adv_delta)
                row = {"seed": seed, "space": space, "rho": rho, "input_dim": features.shape[1]}
                print(f"Starting {space}, rho={rho:g}, seed={seed} on {device}", flush=True)
                try:
                    result = train_and_score(upstream, args, method, seed, device,
                                             train, validation, evaluation)
                except FeatureBudgetError as error:
                    row["error"] = str(error)
                    print(str(error), flush=True)
                else:
                    row.update(result)
                    counts = np.bincount(np.array(result["selected_indices"]) // pixels,
                                         minlength=len(CHANNELS[space]))
                    row["selected_per_channel"] = dict(zip(CHANNELS[space], counts.tolist()))
                    print(f"  k={row['selected_count']}, OOD={row['ood_accuracy']:.3f}, "
                          f"recolor flips={row['color_flip_rate']:.3f}, {row['elapsed_seconds']:.1f}s", flush=True)
                rows.append(row)
                write_snapshot(args.output, {"upstream_commit": revision, "device": device, "config": config,
                                             "rows": rows, "summaries": condition_summaries(rows)})
    return 0 if all("error" not in row for row in rows) else 2


if __name__ == "__main__":
    raise SystemExit(main())
