import sys, hashlib,json,csv,itertools,argparse
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
import os
root=Path(os.environ.get("ADLNET_ROOT",Path(__file__).resolve().parents[1])).resolve()
sys.path.insert(0,str(root/"colored_mnist"))
import resume_phase12 as shared
cm=shared.cm
out=Path(__file__).resolve().parent
ds=[json.loads((root/"colored_mnist/results"/d/"results.json").read_text()) for d in ("phase12-mvMVx9NK","phase3a-5bb52766","phase4-5bb52766")]
args=argparse.Namespace(**ds[0]["config"])
args.data_root=str(root/"data")
records=[]
for seed in range(42,47):
    cm.set_seed(seed)
    environments,tests=cm.make_env_datasets(cm.build_eval_config(args,"cuda"))
    x,y,_=cm.flatten_envs(environments)
    train,valid,labels,val_labels=shared.train_test_split(x,y,test_size=args.val_size,random_state=seed,stratify=y)
    x_id,y_id=cm.flatten_single_env(tests["id"])
    x_ood,y_ood=cm.flatten_single_env(tests["ood"])
    digest=hashlib.sha256()
    for array in (train,valid,labels,val_labels,x_id,y_id,x_ood,y_ood):
        digest.update(array.tobytes())
    swap=x_ood.reshape(-1,2,784)[:,::-1].copy().reshape(-1,1568)
    for p in [p for d in ds for p in d["pairs"] if p["seed"]==seed]:
        assert p["split_sha256"]==digest.hexdigest()
        idx=sorted(p["selected_indices"])
        lr=LogisticRegression(max_iter=3000,random_state=seed).fit(train[:,idx],labels.ravel())
        pred=lr.predict(x_ood[:,idx])
        row=dict(seed=seed,method=p["selector"],k=len(idx),lr_ood=100*np.mean(pred==y_ood.ravel()),lr_flip=100*np.mean(pred!=lr.predict(swap[:,idx])),indices=" ".join(map(str,idx)),split=digest.hexdigest())
        for r in p["rows"]:
            row[r["refit"]]=100*r["ood_accuracy"]
        records.append(row)
assert len(records)==40
with (out/"cm.csv").open("w") as f:
    w=csv.DictWriter(f,fieldnames=list(records[0]))
    w.writeheader()
    w.writerows(records)
print(records[0])
for m in sorted(set(r["method"] for r in records)):
    print(m,np.mean([[r["lr_ood"],r["lr_flip"]] for r in records if r["method"]==m],axis=0))
