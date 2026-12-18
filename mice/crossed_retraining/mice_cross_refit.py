"""Run paired feature-selection and refit comparisons on MICE.

Run from the authors/ folder with LASSONET_DATA_DIR pointing to ../data.
Output files go under outputs/ next to this script.
"""

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import mkdtemp

import numpy as np


def matched_checkpoints(vanilla_path, adlnet_path, target_k, input_dim):
    paths = []
    for history in (vanilla_path, adlnet_path):
        by_count = {}
        for checkpoint in history:
            count = int(checkpoint.selected.sum().item())
            if 0 < count < input_dim:
                by_count.setdefault(count, checkpoint)
        paths.append(by_count)

    vanilla, adlnet = paths
    common = vanilla.keys() & adlnet.keys()
    if not common:
        raise ValueError(
            "The two paths have no common nonempty sparse feature count. "
            f"Vanilla counts: {sorted(vanilla)}. AdLNet counts: {sorted(adlnet)}."
        )
    count = min(common, key=lambda k: (abs(k - target_k), k))
    return count, vanilla[count], adlnet[count]


def dense_scores(model, split, mask):
    X_train = split.X_train[:, mask]
    X_val = split.X_val[:, mask]
    X_test = split.X_test[:, mask]
    history = model.path(
        X_train,
        split.y_train,
        X_val=X_val,
        y_val=split.y_val,
        lambda_seq=[],
    )
    if len(history) != 1 or history[0].lambda_ != 0:
        raise RuntimeError("Expected one dense refit checkpoint at lambda=0.")
    return {
        "val_score": float(model.score(X_val, split.y_val)),
        "test_score": float(model.score(X_test, split.y_test)),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compare MICE feature supports and dense refit objectives."
    )
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if args.runs < 1 or args.k < 1:
        parser.error("--runs and --k must be positive")

    repo = Path.cwd()
    if not (repo / "scripts/run_adversarial_lassonet_benchmark.py").is_file():
        parser.error("Run this from the Adversarial-LassoNet repository root.")
    sys.path.insert(0, str(repo))
    from scripts import run_adversarial_lassonet_benchmark as benchmark
    from adversarial_lassonet import (
        build_adversarial_lassonet,
        namespace_to_adversarial_lassonet_config,
    )
    from adversarial_lassonet.config import apply_config_defaults, load_yaml_config

    main_parser = benchmark.parse_benchmark_args(return_parser=True)
    apply_config_defaults(main_parser, load_yaml_config("exp1_main_benchmark/table2.yaml"))
    defaults = main_parser.parse_args(["--datasets", "MICE", "--k", str(args.k)])
    ad_config = namespace_to_adversarial_lassonet_config(defaults)
    clean_config = replace(
        ad_config,
        adv_alpha=0.0,
        stability_weight=0.0,
        grad_norm_weight=0.0,
        prox_lambda_bar_ratio=0.0,
    )
    device = benchmark.resolve_device(args.device)

    output_root = Path(__file__).resolve().parent / "outputs"
    output_root.mkdir(parents=True, exist_ok=True)
    out = Path(mkdtemp(prefix="mice-cross-refit-", dir=output_root))
    print(f"Output: {out}", flush=True)
    metadata = {
        "dataset": "MICE",
        "args": vars(args),
        "clean_refit": asdict(clean_config),
        "adlnet_refit": asdict(ad_config),
        "matching_rule": "Closest shared nonempty sparse count to target k, ties lower.",
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    rows = []
    paired = []
    for seed in range(args.base_seed, args.base_seed + args.runs):
        benchmark.set_seed(seed)
        split = benchmark.load_split("MICE", seed)
        d = split.X_train.shape[1]
        print(f"Seed {seed}: vanilla selector path", flush=True)
        vanilla = benchmark.build_lassonet(d, seed, defaults, device)
        vanilla_path = vanilla.path(
            split.X_train, split.y_train, X_val=split.X_val, y_val=split.y_val
        )
        benchmark.set_seed(seed)
        print(f"Seed {seed}: AdLNet selector path", flush=True)
        adlnet = build_adversarial_lassonet(d, seed, ad_config, device)
        adlnet_path = adlnet.path(
            split.X_train, split.y_train, X_val=split.X_val, y_val=split.y_val
        )
        k, vanilla_node, adlnet_node = matched_checkpoints(vanilla_path, adlnet_path, args.k, d)
        vanilla_mask = vanilla_node.selected.cpu().numpy().astype(bool)
        adlnet_mask = adlnet_node.selected.cpu().numpy().astype(bool)
        supports = {
            "vanilla": np.flatnonzero(vanilla_mask).tolist(),
            "adlnet": np.flatnonzero(adlnet_mask).tolist(),
        }
        (out / f"seed{seed}_supports.json").write_text(
            json.dumps(supports, indent=2), encoding="utf-8"
        )

        conditions = [
            ("A", "vanilla", "clean", vanilla_mask, vanilla_node.lambda_, clean_config),
            ("B", "adlnet", "adlnet", adlnet_mask, adlnet_node.lambda_, ad_config),
            ("C", "adlnet", "clean", adlnet_mask, adlnet_node.lambda_, clean_config),
        ]
        scores = {}
        for label, selector, objective, mask, selector_lambda, config in conditions:
            benchmark.set_seed(seed)
            print(f"Seed {seed}: {label}, {selector} support, {objective} refit, k={k}", flush=True)
            model = build_adversarial_lassonet(k, seed, config, device)
            score = dense_scores(model, split, mask)
            scores[label] = score["test_score"]
            rows.append(
                {
                    "seed": seed,
                    "group": label,
                    "selector": selector,
                    "refit": objective,
                    "selected_count": k,
                    "selector_lambda": selector_lambda,
                    **score,
                }
            )
            benchmark.write_csv(out / "raw_runs.csv", list(rows[0]), rows)

        paired.append(
            {
                "seed": seed,
                "selected_count": k,
                "same_support": supports["vanilla"] == supports["adlnet"],
                "A_test": scores["A"],
                "B_test": scores["B"],
                "C_test": scores["C"],
                "C_minus_A_pp": 100 * (scores["C"] - scores["A"]),
                "B_minus_C_pp": 100 * (scores["B"] - scores["C"]),
            }
        )
        benchmark.write_csv(out / "paired.csv", list(paired[0]), paired)
        print(paired[-1], flush=True)

    print((out / "paired.csv").read_text(encoding="utf-8"))
    print(f"Saved to: {out}")


if __name__ == "__main__":
    main()
