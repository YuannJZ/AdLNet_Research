from pathlib import Path
import csv,itertools,json,shutil
import numpy as np
import os
out=Path(__file__).resolve().parent
root=Path(os.environ.get("ADLNET_ROOT",out.parent)).resolve()
cross=Path(os.environ.get("ADLNET_CROSS",root/"mice/crossed_retraining")).resolve()
base=root/"colored_mnist/results"
def read(file):return list(csv.DictReader((out/file).open()))
def save(file,rows):
    with (out/file).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def stats(x):return f"{np.mean(x):.2f} ± {np.std(x,ddof=1):.2f}"
def jac(sets):return np.mean([len(x&y)/len(x|y) for x,y in itertools.combinations(sets,2)])
seeds=range(42,47)
m=read("mice_replay.csv")
assert len(m)==5 and all(r["exact_replay"]=="True" for r in m)
cm=read("cm.csv")
def arr(rows,key):return np.array([float(r[key]) for r in rows])
def method(name):return sorted([r for r in cm if r["method"]==name],key=lambda r:r["seed"])
def ood(name):return arr(method(name),"lassonet")
raw=[]
effects=[]
def effect(ds,name,x):
    v=np.round(x,8)
    row=dict(task=ds,contrast=name,mean=np.mean(v),sd=np.std(v,ddof=1),positive=sum(v>0),ties=sum(v==0),loo_min=min((sum(v)-v)/4),loo_max=max((sum(v)-v)/4))
    row.update(dict(zip(seeds,v)))
    effects.append(row)
    print(ds,name,stats(v),sum(v>0),sum(v==0),np.round(v,2))
l="lassonet"
a="adv_lassonet"
for ds,values in [("CM",[ood(l),arr(method(a),a),ood(a),arr(method(l),a)]),("MICE",[arr(m,g) for g in "ABCD"])]:
    A,B,C,D=values
    print(ds,*map(stats,values))
    for i,s in enumerate(seeds):raw.append(dict(task=ds,seed=s,**dict(zip("ABCD",[v[i] for v in values]))))
    for name,x in zip(["B-A","C-A","B-D","D-A","B-C","interaction"],[B-A,C-A,B-D,D-A,B-C,B-C-D+A]):effect(ds,name,x)
save("factorial.csv",raw)
summary=[]
for name in [l,a,"random_direction","scaled_clean","uniform_budget","shape_only","equal_energy","color_only"]:
    rows=method(name)
    assert [int(r["seed"]) for r in rows]==list(seeds)
    sets=[set(map(int,r["indices"].split())) for r in rows]
    mismatch=np.mean([100*sum((i+784)%1568 in y-x for i in x-y)/len({i%784 for i in x}&{i%784 for i in y}) for x,y in itertools.combinations(sets,2)])
    summary.append(dict(method=name,k=stats(arr(rows,"k")),ood=stats(ood(name)),J=jac(sets),mismatch=mismatch,linear=stats(arr(rows,"lr_ood")),flip=stats(arr(rows,"lr_flip"))))
    if name not in [l,a]:effect("CM",name+"-C",ood(name)-ood(a))
    print(name,summary[-1]["linear"],summary[-1]["flip"])
effect("CM","equal-scaled",ood("equal_energy")-ood("scaled_clean"))
for key in ["lr_ood","lr_flip"]:
    for left,right in [(a,l),("equal_energy",a),("equal_energy","scaled_clean")]:
        effect(key,left+"-"+right,arr(method(left),key)-arr(method(right),key))
save("effects.csv",effects)
save("selectors.csv",summary)
for key in ["nearest","logistic"]:
    z=arr(read("split_check.csv"),key).reshape(-1,2)
    print(key,stats(z[:,0]),stats(z[:,1]),stats(z[:,1]-z[:,0]))
src=cross/"outputs"
masks=[json.loads(p.read_text()) for p in sorted(src.glob("*/*supports.json"))]
assert len(masks)==5
for key in ["vanilla","adlnet"]:
    sets=[set(r[key]) for r in masks]
    print(key,jac(sets),[len(s) for s in sets])
print("same seed",[round(len(set(r["vanilla"])&set(r["adlnet"]))/len(set(r["vanilla"])|set(r["adlnet"])),3) for r in masks])
for s in ["spatial-tjaeldba/summary.csv","energy-v2ksd2la/joint.csv","energy-v2ksd2la/diagnostics.csv","phase4-5bb52766/summary.csv","phase3a-5bb52766/summary.csv"]:
    shutil.copyfile(base/s,out/s.replace("/","_"))
