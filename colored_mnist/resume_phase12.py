"""Paired 2x2 experiment using the authors' ColoredMNIST defaults."""

import csv
import hashlib
import json
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from run_colored_mnist_color import write_snapshot

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "authors"
sys.path.insert(0, str(ROOT / "scripts"))
import run_colored_mnist_comparison as cm


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class BudgetMiss(RuntimeError):
    pass


def run_pair(args, seed, selector, methods, fine_step=None):
    cm.set_seed(seed)
    environments, tests = cm.make_env_datasets(cm.build_eval_config(args, "cuda"))
    x, y, _ = cm.flatten_envs(environments)
    train, valid, labels, val_labels = train_test_split(
        x, y, test_size=args.val_size, random_state=seed, stratify=y
    )
    x_id, y_id = cm.flatten_single_env(tests["id"])
    x_ood, y_ood = cm.flatten_single_env(tests["ood"])
    digest = hashlib.sha256()
    for array in (train, valid, labels, val_labels, x_id, y_id, x_ood, y_ood):
        digest.update(array.tobytes())
    print(f"Selecting seed={seed} method={selector.name} train={train.shape}", flush=True)
    started = time.monotonic()
    model = cm.build_model(selector, args, seed, "cuda", train.shape[1])
    near_target = []

    def track_path(estimator, history):
        point = history[-1]
        size = int(point.selected.sum().item())
        if 30 <= size <= 80:
            near_target.append([float(point.lambda_), size])
        if fine_step and size < 40:
            estimator.path_multiplier = 1.02
        elif fine_step and size <= 80 and estimator.path_multiplier > fine_step:
            estimator.path_multiplier = fine_step
            print(f"Refining at k={size}, multiplier={fine_step}", flush=True)

    path = model.path(train, labels, X_val=valid, y_val=val_labels, return_state_dicts=True,
                      callback=track_path)
    chosen = cm.choose_target_save(path, args.k)
    mask = chosen.selected.cpu().numpy().astype(bool)
    count = int(mask.sum())
    if not count or abs(count - args.k) > args.k_tolerance:
        raise BudgetMiss(f"Feature budget missed: {count} at seed {seed}, {selector.name}: {near_target}")
    selected = np.flatnonzero(mask).tolist()
    record = dict(seed=seed, selector=selector.name, split_sha256=digest.hexdigest(),
                  selected_indices=selected, selected_lambda=float(chosen.lambda_),
                  selection_seconds=time.monotonic() - started, rows=[],
                  fine_step=fine_step, near_target=near_target)
    # The diagonal follows the original training order. Restore RNG for the paired refit.
    cpu_state = torch.get_rng_state()
    gpu_state = torch.cuda.get_rng_state()
    numpy_state = np.random.get_state()
    for method in sorted(methods, key=lambda item: item.name != selector.name):
        torch.set_rng_state(cpu_state)
        torch.cuda.set_rng_state(gpu_state)
        np.random.set_state(numpy_state)
        refit = cm.build_model(method, args, seed, "cuda", count)
        dense = refit.path(train[:, mask], labels, X_val=valid[:, mask], y_val=val_labels,
                           lambda_seq=[], return_state_dicts=False)
        if not dense:
            raise RuntimeError("Empty dense refit")
        id_acc = cm.evaluate_true_accuracy(refit, x_id[:, mask], y_id)
        ood_acc = cm.evaluate_true_accuracy(refit, x_ood[:, mask], y_ood)
        row = dict(seed=seed, selector=selector.name, refit=method.name, k=count,
                   sparsity=1-count / len(mask), id_accuracy=id_acc, ood_accuracy=ood_acc,
                   gap=id_acc-ood_acc)
        record["rows"].append(row)
        print(row, flush=True)
    return record


def summarize(folder, pairs, methods, seeds):
    rows = [row for pair in pairs for row in pair["rows"]]
    assert len(rows) == 4 * len(seeds)
    for seed in seeds:
        assert len({pair["split_sha256"] for pair in pairs if pair["seed"] == seed}) == 1
    write_csv(folder / "per_seed.csv", rows)
    summaries = []
    scores = {}
    for selector in methods:
        masks = [np.isin(np.arange(1568), pair["selected_indices"]) for pair in pairs
                 if pair["selector"] == selector.name]
        for refit in methods:
            group = sorted((r for r in rows if r["selector"] == selector.name
                            and r["refit"] == refit.name), key=lambda r: r["seed"])
            assert [r["seed"] for r in group] == list(seeds)
            summary = dict(selector=selector.name, refit=refit.name,
                           jaccard=cm.mean_pairwise_jaccard(masks))
            for metric in ("k", "sparsity", "id_accuracy", "ood_accuracy", "gap"):
                values = np.array([r[metric] for r in group])
                summary[metric] = values.mean()
                summary[metric + "_sd"] = values.std(ddof=1)
            scores[selector.use_adv, refit.use_adv] = np.array([r["ood_accuracy"] for r in group])
            summaries.append(summary)
    write_csv(folder / "summary.csv", summaries)
    ll, la = scores[False, False], scores[False, True]
    al, aa = scores[True, False], scores[True, True]
    contrasts = dict(full=aa-ll, selector_clean=al-ll, selector_adv=aa-la,
                     refit_clean=la-ll, refit_adv=aa-al, interaction=aa-al-la+ll)
    effects = []
    for name, diff in contrasts.items():
        values = 100 * diff
        effects.append(dict(contrast=name, mean_pp=values.mean(), sd_pp=values.std(ddof=1),
                            **{f"seed_{s}": v for s, v in zip(seeds, values)}))
    write_csv(folder / "ood_effects.csv", effects)


def main():
    args = cm.parse_colored_mnist_args()
    if args.device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    folder = Path(args.save_json).parent
    methods = cm.build_methods(args)
    seeds = range(args.base_seed, args.base_seed + args.runs)
    output = Path(args.save_json)
    source = HERE / "results/phase12-5WzIyla1/results.json"
    if source == output.resolve():
        raise ValueError("Use a fresh directory for resumed results")
    pairs = []
    result = dict(config=vars(args), torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                  commit=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                                 text=True).strip(), pairs=pairs)
    if not source.exists():
        raise FileNotFoundError(source)
    if source.exists():
        data = source.read_bytes()
        expected = "59aaa47b3a071e3d858e53a404ee21b3dd81ab921dff011e29f302d15b4b1db8"
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("Source checkpoint changed")
        previous = json.loads(output.read_bytes() if output.exists() else data)
        if any(previous[key] != result[key] for key in ("commit", "torch", "gpu")):
            raise ValueError("Incompatible execution environment")
        if any(previous["config"][key] != value for key, value in vars(args).items() if key != "save_json"):
            raise ValueError("Incompatible run settings")
        pairs.extend(previous["pairs"])
        result.update(source=str(source), source_sha256=expected, original_miss=[45, "adv_lassonet", 56])
    completed = {(pair["seed"], pair["selector"]) for pair in pairs}
    print("Restored", sorted(completed), flush=True)
    for seed in seeds:
        for method in methods:
            key = seed, method.name
            if key in completed:
                continue
            steps = [None, 1.005, 1.001]
            if pairs and key == (45, "adv_lassonet") and source.exists():
                steps = steps[1:]
            for step in steps:
                try:
                    pair = run_pair(args, seed, method, methods, step)
                    break
                except BudgetMiss as error:
                    print(error, flush=True)
                    if step == steps[-1]:
                        raise
            pairs.append(pair)
            write_snapshot(Path(args.save_json), result)
    summarize(folder, pairs, methods, seeds)
    print("Completed paired experiment", flush=True)


if __name__ == "__main__":
    main()
