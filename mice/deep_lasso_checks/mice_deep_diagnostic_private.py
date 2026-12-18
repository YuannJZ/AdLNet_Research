"""Compare original/shared validation splits using the existing Deep-Lasso code.

Run from the authors/ folder with LASSONET_DATA_DIR pointing to ../data.
This diagnostic does not modify the existing training scripts or parameters.
"""

import datetime
import hashlib
import inspect
import json
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.model_selection import train_test_split

root = Path.cwd()
if not (root / "scripts/run_adversarial_lassonet_benchmark.py").is_file():
    raise SystemExit("Run this script from the authors/ folder")
sys.path.insert(0, str(root))
from scripts import run_adversarial_lassonet_benchmark as b
from adversarial_lassonet.config import apply_config_defaults, load_yaml_config

parser = b.parse_benchmark_args(return_parser=True)
apply_config_defaults(parser, load_yaml_config("exp1_main_benchmark/table2.yaml"))
args = parser.parse_args([
    "--datasets", "MICE", "--runs", "1", "--base-seed", "42",
    "--k", "50", "--device", "cuda",
])
keys = (
    "hidden_dim", "depth", "dropout", "epochs", "refit_epochs", "lr",
    "weight_decay", "reg_weight", "selection_metric",
)
kwargs = {key: getattr(args, "deep_lasso_" + key) for key in keys}
if kwargs["epochs"] <= 0 or kwargs["refit_epochs"] <= 0:
    raise SystemExit("Selector and refit epochs must both be positive")
device = b.resolve_device(args.device)
b.set_seed(args.base_seed)
(X, y), (Xt, yt) = b.load_dataset("MICE")
y, yt = y.astype(np.int64), yt.astype(np.int64)
idx = np.arange(len(y))


def split_ids(labels):
    return train_test_split(
        idx, test_size=0.125, random_state=args.base_seed,
        stratify=labels if len(np.unique(labels)) > 1 else None,
    )


train_idx, val_idx = split_ids(y)
old_order = np.concatenate((train_idx, val_idx))
old_train_local, old_val_local = split_ids(y[old_order])
old_train_idx, old_val_idx = old_order[old_train_local], old_order[old_val_local]
stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
out = Path(__file__).resolve().parent / ("mice_deep_seed42_" + stamp)
out.mkdir(parents=True, exist_ok=False)
np.savez(
    out / "split_indices.npz", shared_train=train_idx, shared_val=val_idx,
    original_train=old_train_idx, original_val=old_val_idx,
)
source_paths = [
    Path(b.__file__), Path(inspect.getfile(b.DeepLassoTabularPipeline)),
    root / "configs/exp1_main_benchmark/table2.yaml",
]
metadata = {
    "args": vars(args), "deep_lasso_parameters": kwargs,
    "training_validation_shape": list(X.shape), "test_shape": list(Xt.shape),
    "validation_size": int(len(val_idx)),
    "validation_overlap": int(len(np.intersect1d(val_idx, old_val_idx))),
    "source_sha256": {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_paths
    },
    "note": "Both split variants are diagnostic runs, not additional random seeds. "
            "Their validation sets differ. Do not select hyperparameters using test scores.",
}
(out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
print("Output:", out, flush=True)
print("Parameters:", kwargs, "batch_size:", args.batch_size, flush=True)
print("Validation overlap:", metadata["validation_overlap"], "/", len(val_idx), flush=True)
rows = []
for mode, order in (("original", old_order), ("shared_split", idx)):
    print("\nRunning Deep-Lasso:", mode, flush=True)
    start = time.perf_counter()
    pipeline = b.DeepLassoTabularPipeline(**kwargs, batch_size=args.batch_size, device=device)
    result = pipeline.run(
        dataset="MICE", seed=args.base_seed, X_train_valid=X[order],
        y_train_valid=y[order], X_test=Xt, y_test=yt, k=args.k,
    )
    row = {
        "mode": mode, "seed": args.base_seed, "selected_count": result.selected_count,
        "selector_best_epoch": result.selector_best_epoch,
        "selector_best_val_acc": result.selector_best_val_acc,
        "refit_best_epoch": result.refit_best_epoch,
        "refit_val_score": result.refit_val_score, "test_score": result.test_score,
        "elapsed_seconds": time.perf_counter() - start,
    }
    for stage, history in (("selector", result.selector_history), ("refit", result.refit_history)):
        b.write_csv(out / f"{mode}_{stage}_history.csv", list(history[0]), history)
        print(stage, "first:", history[0], "last:", history[-1], flush=True)
    (out / f"{mode}_selected_indices.json").write_text(
        json.dumps(result.selected_indices), encoding="utf-8",
    )
    rows.append(row)
    b.write_csv(out / "summary.csv", list(row), rows)
    print("RESULT:", json.dumps(row), flush=True)
    del result, pipeline
print("\nSaved diagnostics to:", out, flush=True)
