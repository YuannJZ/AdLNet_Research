import sys, csv, json, itertools, statistics, hashlib
from pathlib import Path
import numpy as np
import os
out=Path(__file__).resolve().parent
root=Path(os.environ.get("ADLNET_ROOT",out.parent)).resolve()
cross=Path(os.environ.get("ADLNET_CROSS",root/"mice/crossed_retraining")).resolve()
repo=root/"authors"
src=cross
os.environ.setdefault("LASSONET_DATA_DIR",str(root/"data"))
sys.path[:0]=[str(repo),str(src)]
from scripts import run_adversarial_lassonet_benchmark as bm
from adversarial_lassonet import build_adversarial_lassonet, AdversarialLassoNetConfig
from mice_cross_refit import dense_scores

def write(name,rows):
    with (out/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

saved={}
for folder in sorted((src/"outputs").glob("mice-cross-refit-*")):
    metadata=json.loads((folder/"metadata.json").read_text())
    raw=list(csv.DictReader((folder/"raw_runs.csv").open()))
    for line in csv.DictReader((folder/"paired.csv").open()):
        seed=int(line["seed"])
        assert seed not in saved
        masks=json.loads((folder/f"seed{seed}_supports.json").read_text())
        k=int(line["selected_count"])
        for group in "ABC":
            r,=[r for r in raw if int(r["seed"])==seed and r["group"]==group]
            assert float(r["test_score"])==float(line[group+"_test"])
            assert int(r["selected_count"])==k==len(set(masks[r["selector"]]))
        saved[seed]=(metadata,line,masks,k)
assert sorted(saved)==list(range(42,47))
rows=[]
for seed in sorted(saved):
    meta,row,support,k=saved[seed]
    bm.set_seed(seed)
    split=bm.load_split("MICE",seed)
    result=dict(seed=seed,k=k)
    for group,sel,objective in [("A","vanilla","clean"),("B","adlnet","adlnet"),("C","adlnet","clean"),("D","vanilla","adlnet")]:
        bm.set_seed(seed)
        model=build_adversarial_lassonet(k,seed,AdversarialLassoNetConfig(**meta[objective+"_refit"]),bm.resolve_device("cuda"))
        mask=np.isin(np.arange(split.X_train.shape[1]),support[sel])
        assert mask.sum()==k
        score=dense_scores(model,split,mask)["test_score"]
        result[group]=100*score
        if group!="D":
            result[group+"_original"]=100*float(row[group+"_test"])
    result["exact_replay"]=all(abs(result[g]-result[g+"_original"])<1e-6 for g in "ABC")
    print(result,flush=True)
    rows.append(result)
    write("mice_replay.csv",rows)
