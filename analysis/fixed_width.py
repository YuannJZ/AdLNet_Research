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
        args.hidden_dim=22
        mask=np.isin(np.arange(1568),idx)
        cm.set_seed(seed)
        clean=next(r for r in cm.build_methods(args) if r.name=="lassonet")
        lr=cm.build_model(clean,args,seed,"cuda",len(idx))
        lr.path(train[:,mask],labels,X_val=valid[:,mask],y_val=val_labels,lambda_seq=[],return_state_dicts=False)
        pred=np.asarray(lr.predict(x_ood[:,mask])).ravel()
        assert len(pred)==len(y_ood)
        print(seed,p["selector"],np.mean(pred==y_ood.ravel()),flush=True)
        row=dict(seed=seed,method=p["selector"],k=len(idx),nn_ood=100*np.mean(pred==y_ood.ravel()),nn_flip=100*np.mean(pred!=np.asarray(lr.predict(swap[:,mask])).ravel()),indices=" ".join(map(str,idx)),split=digest.hexdigest())
        for r in p["rows"]:
            row[r["refit"]]=100*r["ood_accuracy"]
        records.append(row)
assert len(records)==40
with (out/"nn.csv").open("w") as f:
    w=csv.DictWriter(f,fieldnames=list(records[0]))
    w.writeheader()
    w.writerows(records)
print(records[0])
for m in sorted(set(r["method"] for r in records)):
    print(m,np.mean([[r["nn_ood"],r["nn_flip"]] for r in records if r["method"]==m],axis=0))
