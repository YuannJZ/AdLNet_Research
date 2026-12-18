from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
import numpy as np, csv, hashlib, itertools, json
import os
out=Path(__file__).resolve().parent
root=Path(os.environ.get("ADLNET_ROOT",out.parent)).resolve()
cross=Path(os.environ.get("ADLNET_CROSS",root/"mice/crossed_retraining")).resolve()
data=root/"data/mice/Data_Cortex_Nuclear.csv"
rows=list(csv.reader(data.open(encoding="utf-8-sig")))[1:]
x=np.array([[float(z) if z else np.nan for z in r[1:78]] for r in rows])
ids=np.array([r[0].rsplit("_",1)[0] for r in rows])
y=np.array([r[-1] for r in rows])
mice,first,n=np.unique(ids,return_index=True,return_counts=True)
assert len(mice)==72 and (n==15).all()
assert all(len(set(y[ids==m]))==1 for m in mice)
print(hashlib.sha256(data.read_bytes()).hexdigest(),x.shape,np.isnan(x).sum())
results=[]
for seed in range(42,47):
    perm=np.random.RandomState(seed).permutation(len(y))
    train,test=perm[:864],perm[864:]
    print(seed,len(set(ids[test])),len(set(ids[test])&set(ids[train])))
    _,held=train_test_split(mice,test_size=15,random_state=seed,stratify=y[first])
    by_mouse=np.where(np.isin(ids,held))[0]
    rng=np.random.default_rng(seed)
    by_row=np.concatenate([rng.choice(np.where(y==label)[0],size=sum(y[by_mouse]==label),replace=False) for label in np.unique(y)])
    for name,te in [("row",by_row),("mouse",by_mouse)]:
        tr=np.setdiff1d(np.arange(len(y)),te)
        overlap=len(set(ids[tr])&set(ids[te]))
        if name=="mouse":assert not overlap
        impute=SimpleImputer(strategy="median")
        scale=MinMaxScaler()
        xt=scale.fit_transform(impute.fit_transform(x[tr]))
        xv=scale.transform(impute.transform(x[te]))
        record=dict(seed=seed,split=name,train=len(tr),test=len(te),seen=overlap,test_mice=len(set(ids[te])))
        for key,model in [("logistic",LogisticRegression(max_iter=3000)),("nearest",KNeighborsClassifier(n_neighbors=1))]:
            record[key]=model.fit(xt,y[tr]).score(xv,y[te])*100
        results.append(record)
for key in ["logistic","nearest"]:
    vals=np.array([r[key] for r in results]).reshape(-1,2)
    print(key,vals,vals.mean(0),vals.std(0,ddof=1))
with (out/"split_check.csv").open("w") as f:
    w=csv.DictWriter(f,fieldnames=list(results[0]))
    w.writeheader()
    w.writerows(results)
for m in ["vanilla","adlnet"]:
    masks=[set(json.loads(p.read_text())[m]) for p in sorted((cross/"outputs").glob("*/*supports.json"))]
    print(m,[len(x) for x in masks],np.mean([len(a&b)/len(a|b) for a,b in itertools.combinations(masks,2)]))
