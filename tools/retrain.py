"""Optional full training, independent of the historical run directories."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

base = Path(__file__).resolve().parents[1]
authors = base/"authors"
group = base/"mice/crossed_retraining"
saved = base/"colored_mnist/results"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("task",choices=["images","mice"])
parser.add_argument("--run",action="store_true",help="start five-seed training, otherwise just validate inputs")
opts = parser.parse_args()
source = saved/"phase12-mvMVx9NK/results.json"
original = json.loads(source.read_bytes())
assert len(original["pairs"]) == 10 and (group/"mice_cross_refit.py").is_file()
assert (authors/"scripts/run_colored_mnist_comparison.py").is_file(), "Clone the authors' code into authors/ first (see README)"
assert (base/"data/mice/Data_Cortex_Nuclear.csv").is_file()
seeds = range(42,47)
if not opts.run:
    print(opts.task, "seeds", list(seeds), "inputs present. Add --run for full training.")
    sys.exit()
os.chdir(authors)
os.environ["LASSONET_DATA_DIR"] = str(base/"data")
os.environ["ADLNET_ROOT"] = str(base)
os.environ["PYTHONUTF8"] = "1"
sys.dont_write_bytecode = True
sys.path[:0] = [str(base/"colored_mnist"), str(authors)]
import torch
if not torch.cuda.is_available():
    raise SystemExit("A CUDA device is required")
(base/"runs").mkdir(exist_ok=True)
out = Path(tempfile.mkdtemp(prefix=opts.task+"-",dir=base/"runs"))
print("Output:",out,flush=True)
if opts.task=="mice":
    entry = out/"mice_cross_refit.py"
    shutil.copy2(group/entry.name,entry)
    for seed,count in [(42,1),(43,2),(45,2)]:
        subprocess.run([sys.executable,"-Bu",str(entry),"--base-seed",str(seed),
                        "--runs",str(count),"--device","cuda","--k","50"],check=True)
    replay = base/"analysis/mice_replay.py"
    shutil.copy2(replay,out/replay.name)
    subprocess.run([sys.executable,"-Bu",str(out/replay.name)],check=True,
                   env={**os.environ,"ADLNET_CROSS":str(out)})
else:
    import run_phase3a as p3
    import run_phase4 as p4
    args = argparse.Namespace(**original["config"])
    args.data_root = str(base/"data")
    args.save_json = str(out/"results.json")
    vanilla, adv = p3.cm.build_methods(args)
    cls = p3.private_model(out)
    names = [*p3.methods,*p4.ETA]
    pairs = []
    state = dict(config=vars(args), pairs=pairs, torch=str(torch.__version__), misses=[])
    for seed in seeds:
        for name in names:
            for step in (None,1.005,1.001):
                try:
                    if name in (vanilla.name, adv.name):
                        method = vanilla if name==vanilla.name else adv
                        p = p3.shared.run_pair(args,seed,method,[vanilla,adv],step)
                    else:
                        hook = p4.Orthogonal if name in p4.ETA else p3.Intervention
                        with patch.object(p3,"Intervention",hook):
                            p = p3.train(args,name,seed,vanilla,cls,step)
                    break
                except p3.shared.BudgetMiss:
                    state["misses"].append([seed,name,step])
                    p3.write_snapshot(out/"results.json",state)
                    if step==1.001:
                        raise
            assert all(q["split_sha256"]==p["split_sha256"] for q in pairs if q["seed"]==seed)
            pairs.append(p)
            p3.write_snapshot(out/"results.json",state)
    with patch.object(p3,"methods",names):
        p3.tables(out,pairs)
    (out/"crossed").mkdir()
    p3.shared.summarize(out/"crossed",[p for p in pairs if p["selector"] in names[:2]],
                        [vanilla,adv],seeds)
print("Finished",out)
