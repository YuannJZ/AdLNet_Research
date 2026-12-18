"""Phase 3 diagnostics. Read only completed paths. Run again after new seeds finish."""
from pathlib import Path
from tempfile import mkdtemp
from itertools import combinations
import json
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent / "results"
def read(name):
    return json.loads((root/name/"results.json").read_text())

a = read("phase3a-5bb52766")
b = read("phase3b-5bb52766")
baseline = read("phase12-mvMVx9NK")
assert a["reference_sha256"] == b["source_sha256"]
groups = ["adv_lassonet", "random_direction", "scaled_clean", "uniform_budget"]
names = ["Original AdLNet", "Random direction", "Scaled clean", "Uniform budget"]
colors = ["#175d91", "#b65122", "#6e519d", "#008275"]
paths = b["pairs"] + a["pairs"]
index = {(p["selector"],p["seed"]):p for p in paths}
assert len(index) == len(paths)
if not paths:
    raise SystemExit("Waiting for the first saved path")
out = Path(mkdtemp(prefix="energy-", dir=root))
print(out)
ref = {(p["selector"],p["seed"]):p for p in baseline["pairs"]}
def clean(pair):
    return next(r for r in pair["rows"] if r["refit"]=="lassonet")["ood_accuracy"]

def share(point):
    total = point["shape_energy"] + point["color_energy"]
    return point["color_energy"]/total if total else np.nan

def save(name, rows):
    with (out/name).open("x",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def mismatch(left,right):
    x,y = map(set,(left,right))
    common = {i%784 for i in x} & {i%784 for i in y}
    opposite = sum((i+784)%1568 in y-x for i in x-y)
    return opposite/len(common) if common else np.nan

fig, axes = plt.subplots(2,2,figsize=(11,7),sharex=True,sharey=True)
fig.subplots_adjust(top=.84,hspace=.35,bottom=.14)
rows=[]
for ax,method,name,color in zip(axes.flat,groups,names,colors):
    seeds=sorted(s for m,s in index if m==method)
    ax.set_title(f"{name}  |  {len(seeds)}/5 seeds",loc="left",color=color)
    ax.grid(color="#dfe6ef",linewidth=.55)
    ax.axhline(50,ls=":",color="#666")
    ax.set_xscale("log")
    ax.set_ylim(0,100)
    for seed in seeds:
        p=index[method,seed]
        original=ref["adv_lassonet",seed]
        assert original["split_sha256"] == p["split_sha256"]
        assert p["max_budget_error"] < 1e-6
        trace=p["gradient_trace"]
        selected=next(t for t in trace if t["lam"]==p["selected_lambda"])
        pts=[t for t in trace if 0<t["lam"]<=p["selected_lambda"]]
        ax.plot([t["lam"] for t in pts],[100*share(t) for t in pts],color=color,alpha=.6,lw=1.2)
        ax.scatter(selected["lam"],100*share(selected),color=color,s=22,zorder=4)
        others=[ref["adv_lassonet",s] for s in range(42,47) if s!=seed]
        rows.append(dict(method=method,seed=seed,k=len(p["selected_indices"]),dense=share(trace[0]),
            selected=share(selected),ood=clean(p),delta_ood_pp=100*(clean(p)-clean(original)),
            match_original_mask=p["selected_indices"]==original["selected_indices"],
            original_mismatch=np.mean([mismatch(original["selected_indices"],q["selected_indices"]) for q in others])))
    if not seeds:
        ax.text(.5,.6,"Awaiting first complete path",ha="center",transform=ax.transAxes)
fig.suptitle("Color share of input-gradient energy",fontsize=18,fontweight="bold")
fig.text(.5,.905,"Each line is one seed. Dots mark the selected checkpoint. Only completed paths are shown.",ha="center")
fig.supxlabel("Regularization strength λ (log scale)",y=.04)
fig.supylabel("Color energy / total energy (%)")
fig.savefig(out/"gradient_energy.png",dpi=165)
save("diagnostics.csv",rows)
print("Completed paths",len(rows))
for m in groups:
    group=[r for r in rows if r["method"]==m]
    if group:
        print(m,len(group),np.mean([r["selected"] for r in group]),np.mean([r["delta_ood_pp"] for r in group]))

assert len(index)==20
for p in b["pairs"]:
    assert p["comparison"]["same_mask"] and p["comparison"]["prior_ood"]==p["comparison"]["ood"]
print("misses",a["misses"])
stats=[]
for name in ["lassonet",*groups]:
    runs=[(ref if name=="lassonet" else index)[name,s] for s in range(42,47)]
    masks=[set(p["selected_indices"]) for p in runs]
    assert all(45<=len(mask)<=55 for mask in masks)
    diffs=np.array([100*(clean(p)-clean(ref["adv_lassonet",p["seed"]])) for p in runs])
    measures=[]
    for x,y in combinations(masks,2):
        u,v=[{i%784 for i in z} for z in (x,y)]
        measures.append([len(x&y)/len(x|y),len(u&v)/len(u|v),100*mismatch(x,y)])
    exact,merged,opposite=np.mean(measures,axis=0)
    rr=[r for r in rows if r["method"]==name]
    item=dict(method=name,mean_ood=100*np.mean([clean(p) for p in runs]),paired_mean=diffs.mean(),
              paired_sd=diffs.std(ddof=1),wins=int((diffs>0).sum()),exact=exact,merged=merged,
              mismatch=opposite,dense=np.mean([r["dense"] for r in rr])*100 if rr else None,
              selected=np.mean([r["selected"] for r in rr])*100 if rr else None)
    stats.append(item)
    print(name,np.round([v for v in list(item.values())[1:] if v!=None],3),np.round(diffs,2))
save("joint.csv",stats)
fig,axs=plt.subplots(1,3,figsize=(13,4.9))
fig.subplots_adjust(top=.78,bottom=.21,left=.055,right=.98,wspace=.3)
fig.suptitle("Phase 3   /   Energy and mask stability across five seeds",weight="bold",fontsize=16)
for i,(s,c) in enumerate(zip(stats,["#708191",*colors])):
    if i:
        for r in rows:
            if r["method"]==s["method"]:
                axs[0].plot([i-.19,i+.19],100*np.array([r["dense"],r["selected"]]),color=c,alpha=.6)
        axs[0].scatter([i-.19,i+.19],[s["dense"],s["selected"]],color=c)
    axs[1].plot([i,i],[s["exact"],s["merged"]],color=c)
    for marker,k in [("o","exact"),("D","merged")]:
        axs[1].scatter(i,s[k],marker=marker,color=c)
    axs[2].bar(i,s["mismatch"],color=c,width=.67)
    axs[2].text(i,s["mismatch"]+.5,f"{s['mismatch']:.1f}%",ha="center",fontsize=9)
axs[2].set_ylim(0,max(s["mismatch"] for s in stats)*1.18)
labels=["LassoNet","AdLNet","Random","Scaled clean","Uniform"]
for i,ax in enumerate(axs):
    start=int(i==0)
    ax.set_xticks(range(start,5),labels[start:],rotation=25,ha="right")
    ax.set_title(["Color energy (%)\nDense → selected","Mask Jaccard\nCircle: exact    Diamond: merged","Opposite channels (%)\nAmong shared locations"][i],fontsize=11)
    ax.grid(axis="y",alpha=.25)
    ax.set_axisbelow(True)
fig.savefig(out/"joint.png",dpi=150)
