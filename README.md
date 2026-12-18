# CSCI 567 | Adversarial LassoNet Experiments

**Figures used in the report:** [Results](Results/).
**Tables:** [selectors.csv](Results/tables/selectors.csv), [factorial.csv](Results/tables/factorial.csv) and [effects.csv](Results/tables/effects.csv).

## Folders

|Folder|Contents|
|---|---|
|[colored_mnist](colored_mnist/)|ColoredMNIST experiment scripts. Run records in [results](colored_mnist/results/).|
|[mice](mice/)|MICE experiments: [crossed_retraining](mice/crossed_retraining/), [table2_reproduction](mice/table2_reproduction/) and [deep_lasso_checks](mice/deep_lasso_checks/).|
|[analysis](analysis/)|Paired A/B/C/D analysis across both datasets, classifier checks and the mouse-level split check.|
|[data](data/)|The MICE CSV. MNIST is downloaded here on the first run.|
|`authors/`|The [authors' code](https://github.com/719573/Adversarial-LassoNet/tree/5f723d9ff18cc4f1ba40a9d799562779885bc290) (commit 5f723d9). Not included; see Setup.|
|[Results](Results/)|Figures used in the report. Alternative versions: [supplement](Results/supplement/). Main tables: [tables](Results/tables/).|
|[tools](tools/)|Entry points for redrawing figures and retraining. Plot scripts: [plots](tools/plots/), called through rebuild.py.|
|`runs/`|Created by the tools for each new run. Empty or missing until a tool is run.|

**Models:** the scripts import the local models through `src/utils/path_setup.py`, including [AdLNet](https://github.com/719573/Adversarial-LassoNet/blob/5f723d9ff18cc4f1ba40a9d799562779885bc290/src/models/adversarial_lassonet.py) and [LassoNet](https://github.com/719573/Adversarial-LassoNet/tree/5f723d9ff18cc4f1ba40a9d799562779885bc290/src/models/lassonet).
**ColoredMNIST:** reuses the [authors' ColoredMNIST entry point](https://github.com/719573/Adversarial-LassoNet/blob/5f723d9ff18cc4f1ba40a9d799562779885bc290/scripts/run_colored_mnist_comparison.py). MNIST is downloaded automatically on the first run. Red and green channels are generated from the 60,000 training and 10,000 test images according to the seed. Each training environment uses 2,000 images (6,000 in total), 10% is held out for validation, and ID and OOD are each evaluated on 2,000 images.
**MICE:** reuses the [benchmark entry point](https://github.com/719573/Adversarial-LassoNet/blob/5f723d9ff18cc4f1ba40a9d799562779885bc290/scripts/run_adversarial_lassonet_benchmark.py) and the [Table 2 config](https://github.com/719573/Adversarial-LassoNet/blob/5f723d9ff18cc4f1ba40a9d799562779885bc290/configs/exp1_main_benchmark/table2.yaml). The [MICE CSV](data/mice/Data_Cortex_Nuclear.csv) is included, with 1,080 records and 77 protein variables.
**Note:** paths in the saved logs and JSON files refer to the original server.

## Setup

The scripts need the authors' code in `authors/`. Run from the `AdLNet_Research` folder:

```bash
git clone https://github.com/719573/Adversarial-LassoNet authors
cd authors && git checkout 5f723d9 && cd ..
```

## Quick start

Run from the `AdLNet_Research` folder.

```bash
# Redraw figures and tables from the saved results, no GPU needed
python -m pip install numpy scipy matplotlib pillow
python -X utf8 tools/rebuild.py
```

**Output:** figures in `runs/rebuild-*/Results/`, tables in `runs/rebuild-*/analysis/`. Fonts and PDF timestamps may differ across platforms. The original figures stay in `Results/`.

### Retraining on a CUDA machine

**Environment:** Python 3.12. Install a PyTorch and torchvision build that matches your driver, then run `python -m pip install -r authors/requirements.txt pillow pyyaml`. Check CUDA with `python -c "import torch, torchvision; print(torch.cuda.is_available())"`.

```bash
# Check the five-seed inputs only, no training
python tools/retrain.py images
python tools/retrain.py mice

# Optional: full retraining, takes a long time
python -Bu tools/retrain.py images --run
python -Bu tools/retrain.py mice --run

# Optional: reuse the saved five-seed masks to retrain MICE or the image classifiers
python -Bu tools/rebuild.py --replay-mice
python -Bu tools/rebuild.py --readouts
```

**retrain.py:** writes to a new `runs/images-*/` or `runs/mice-*/` folder. The image entry summarizes the eight methods and saves the four crossed groups under `crossed/`. The MICE entry copies the original selection script to a separate folder, runs the three batches, and adds group D from the new masks.
**rebuild.py:** always reads the saved experiments and does not import new training runs. If the MICE replay does not match the original A/B/C, the summary check stops; check the environment and `mice_replay.csv` of the same run.

## Results

Seeds 42–46. Raw accuracies are mostly 0–1 proportions. In the summary tables, accuracy is in percent, differences are in percentage points, and Jaccard is between 0 and 1. Standard deviations are sample SDs over the five seeds. Comparisons are paired within each task; scores from the two tasks should not be combined.

|Group|Selector|Retraining|ColoredMNIST OOD mean|MICE test mean|
|---|---|---|---:|---:|
|A|LassoNet|Clean|48.49%|90.74%|
|B|AdLNet|Adversarial|49.29%|90.28%|
|C|AdLNet|Clean|50.26%|90.28%|
|D|LassoNet|Adversarial|48.69%|90.93%|

**Note:** the eight-method image table uses clean retraining, so its AdLNet row corresponds to **C**. Use **B** to reproduce the full pipeline. MICE uses a row-level split, so these scores do not measure generalization to new mice. The original preprocessing fills missing values by class and scales all rows before splitting. The mouse-level split was only checked with logistic regression and nearest neighbor.

### ColoredMNIST

Scripts are in [colored_mnist](colored_mnist/); run folders are in [colored_mnist/results](colored_mnist/results/). Each results.json keeps the config and records. Use the seed and split_sha256 to check the data split.

|Stage|Script|Records and use|
|---|---|---|
|Pilot|run_colored_mnist_color.py, run_shape_preserving_color.py|pilot-c7wyyzvl, shape-VwFcCI8h, color-perturbation-XZ22tZUa, color-budget-WVbJdW8e: RGB, YUV, R+G and color budgets. Separate from the main experiment.|
|Reproduction and crossed retraining|run_phase12.py, resume_phase12.py|[phase12-mvMVx9NK](colored_mnist/results/phase12-mvMVx9NK/): per_seed, summary, ood_effects and results.json. For seed 45, AdLNet first selected 56 features; refining the path step to 1.005 gave 45, within 50±5.|
|Spatial stability|spatial_stability.py, spatial_channels.py|[spatial-tjaeldba](colored_mnist/results/spatial-tjaeldba/): pixel, patch and shift-tolerant overlap, and channel mismatch.|
|3A / 3B|run_phase3a.py, run_phase3b.py|phase3a-5bb52766: random direction, scaled clean loss and uniform budget. phase3b-5bb52766: gradient traces in energy.csv.|
|Gradient diagnostics|analyze_phase3_energy.py, phase3_joint.py|[energy-v2ksd2la](colored_mnist/results/energy-v2ksd2la/): five-seed version.|
|4|run_phase4.py|[phase4-5bb52766](colored_mnist/results/phase4-5bb52766/): shape, equal-energy and color directions, batch L2 budget 0.03.|
|Classifier checks|probe.py, fixed_width.py in [analysis](analysis/)|cm.csv: logistic regression and original retraining. nn.csv: fixed-width (22) classifier. Do not mix the two flip rates.|

### MICE

- **Table 2 reproduction:** seeds 42–44 in [table2_reproduction](mice/table2_reproduction/) (files named seed42, seed43 and seed44). Deep-Lasso checks: [deep_lasso_checks](mice/deep_lasso_checks/).
- **Running the MICE scripts:** run from `authors/` with `LASSONET_DATA_DIR=../data`, for example `python ../mice/crossed_retraining/mice_cross_refit.py --help`.
- **Crossed retraining:** [mice_cross_refit.py](mice/crossed_retraining/mice_cross_refit.py) finds the closest common non-empty feature count to 50, taking the smaller one on ties. In [outputs](mice/crossed_retraining/outputs/), h_zezjs9 is seed 42, aocn3yuu is seeds 43–44, and ec7maknp is seeds 45–46. metadata.json: config. raw_runs.csv: per-group records. paired.csv: paired scores. seedXX_supports.json: the two masks.
- **Feature counts:** **58, 44, 42, 36, 41** for the five seeds; all four groups use the same k within a seed. A/B/C come from the original three batches. [mice_replay.py](analysis/mice_replay.py) reads the saved masks, checks the 15 A/B/C scores and adds D: [mice_replay.csv](Results/tables/mice_replay.csv). [split_check.csv](Results/tables/split_check.csv): the separate mouse-level split check.

### Figures

|Figure|Data and plot script|
|---|---|
|[AdLNet_Fig1_Paired.pdf](Results/AdLNet_Fig1_Paired.pdf)|cm.csv, mice_replay.csv → summarize.py → factorial.csv and effects.csv. tools/plots/AdLNet_Fig1.py plots from effects.csv. supplement/paired.svg: version with the interaction term.|
|[gradient_energy.png](Results/gradient_energy.png)|gradient_trace from Phase 3A/3B → phase3_joint.py.|
|[maps.png](Results/maps.png), [overlap.png](Results/overlap.png)|selected_indices from Phase 1–2 → spatial_stability.py.|
|[swap.png](Results/swap.png)|cm.csv, nn.csv → tools/plots/figures.py → readouts.csv and figure. The middle and right panels use the same fixed-width models.|

The original code, datasets and third-party implementations remain under their respective licenses.