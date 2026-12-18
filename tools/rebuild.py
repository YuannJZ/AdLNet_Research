"""Regenerate tables and figures in a new directory, never over the originals."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

base = Path(__file__).resolve().parents[1]
saved = base/"colored_mnist/results"
report = base/"analysis"
args = argparse.ArgumentParser(description=__doc__)
args.add_argument("--replay-mice", action="store_true", help="CUDA refit of saved supports, 5 seeds")
args.add_argument("--readouts", action="store_true", help="CUDA, redo fixed-width and logistic probes")
opts = args.parse_args()
(base/"runs").mkdir(exist_ok=True)
work = Path(tempfile.mkdtemp(prefix="rebuild-", dir=base/"runs"))
print("New output:", work, flush=True)
plots = work/"Results"
plots.mkdir()
scratch = work/"colored_mnist"
data = scratch/"results"
tab = work/"analysis"
tab.mkdir(parents=True)
os.environ.update(MPLBACKEND="Agg", LASSONET_DATA_DIR=str(base/"data"), PYTHONUTF8="1", ADLNET_ROOT=str(base))
for name in ["phase12-mvMVx9NK","phase3a-5bb52766","phase3b-5bb52766","phase4-5bb52766",
             "energy-v2ksd2la","spatial-tjaeldba"]:
    (data/name).mkdir(parents=True)
    for f in (saved/name).iterdir():
        if f.suffix in (".json",".csv"):
            shutil.copy2(f,data/name)
for name in ["cm.csv","nn.csv","mice_replay.csv","split_check.csv"]:
    shutil.copy2(report/name, tab/name)

def execute(file,*extra,cwd=base):
    subprocess.run([sys.executable,"-B",str(file),*map(str,extra)],cwd=cwd,check=True)

def analysis(name):
    shutil.copy2(report/name, tab/name)
    execute(tab/name)

if opts.replay_mice:
    analysis("mice_replay.py")
if opts.readouts:
    analysis("probe.py")
    analysis("fixed_width.py")
analysis("summarize.py")
for filename, prefix, names in [
        ("spatial_stability.py","spatial-",["maps.png","overlap.png"]),
        ("phase3_joint.py","energy-",["gradient_energy.png","joint.png"])]:
    old = set(data.glob(prefix+"*"))
    shutil.copy2(base/"colored_mnist"/filename,scratch/filename)
    execute(scratch/filename)
    folder, = set(data.glob(prefix+"*")) - old
    for filename in names:
        shutil.copy2(folder/filename,plots/filename)
source = base/"tools/plots"
shutil.copy2(source/"figures.py",tab)
execute(tab/"figures.py")
for f in ["swap.png","swap.svg","paired.png","paired.svg","effects.csv"]:
    shutil.copy2(tab/f,plots/f)
execute(source/"AdLNet_Fig1.py", plots/"effects.csv", cwd=plots)
for f in ["AdLNet_Fig1_Paired.pdf","gradient_energy.png","maps.png","overlap.png","swap.png"]:
    assert (plots/f).stat().st_size>1000
print("PASS: figures in",plots,"and tables in",tab)
