from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parent
def load(name):return list(csv.DictReader((out/name).open()))
def export(fig,name):
    fig.savefig(out/(name+'.png'),dpi=240,bbox_inches='tight')
    fig.savefig(out/(name+'.svg'),bbox_inches='tight')
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'text.color':'#172e42','axes.labelcolor':'#172e42','svg.fonttype':'none'})
palette=['#c34a21','#155495','#49a394','#775098','#aa811a']
fig,axs=plt.subplots(1,2,figsize=(10,4.1),layout='constrained')
for ax,ds,title in zip(axs,['CM','MICE'],['ColoredMNIST  /  OOD','MICE  /  row split']):
    rows=[r for r in load('effects.csv') if r['task']==ds][:6]
    ax.axvline(0,color='#637786',lw=1)
    ax.grid(axis='y',color='#e1e9ef')
    for i in range(5):
        ax.scatter([float(r[str(42+i)]) for r in rows],np.arange(6)+(i-2)*.093,c=palette[i],s=29,zorder=3,label=str(42+i))
    ax.scatter([float(r['mean']) for r in rows],range(6),c='#102633',s=60,marker='D',edgecolor='white',lw=1,zorder=4,label='Mean')
    ax.set_yticks(range(6),['Full   B−A','Select   C−A','Select   B−D','Refit   D−A','Refit   B−C','Interaction'])
    ax.set_ylim(5.6,-.6)
    ax.set_title(title,loc='left',weight='bold')
    ax.set_xlabel('Paired accuracy difference (pp)')
    ax.tick_params(length=0,pad=6)
axs[0].legend(ncol=6,loc='upper left',bbox_to_anchor=(0,-.19),frameon=False,title='Seed')
export(fig,'paired')
names=['lassonet','adv_lassonet','random_direction','scaled_clean','uniform_budget','shape_only','equal_energy','color_only']
labels=['LassoNet','AdLNet','Random','Scaled clean','Uniform','Sum only','Equal energy','Difference only']
fig,axs=plt.subplots(1,3,figsize=(10.6,4.3),sharey=True,layout='constrained')
computed=[]
for ax,(table,key,title) in zip(axs,[('cm.csv','lassonet','Original clean refit · OOD ↑'),('nn.csv','nn_ood','Fixed width · OOD ↑'),('nn.csv','nn_flip','Fixed width · swap flips ↓')]):
    data=load(table)
    X=np.array([[float(r[key]) for r in data if r['method']==m] for m in names])
    print(key)
    for m,x in zip(names,X):
        print(m,round(x.mean(),2),round(x.std(ddof=1),2))
        computed.append(dict(method=m,metric=key,mean=x.mean(),sd=x.std(ddof=1)))
    for i,j in [(1,0),(6,1),(6,3),(7,1)]:
        d=X[i]-X[j]
        print(i,j,round(d.mean(),2),round(d.std(ddof=1),2),d.round(2))
    for i in range(5):ax.scatter(X[:,i],np.arange(8)+(i-2)*.075,c=palette[i],s=19,zorder=3,label=str(i+42))
    ax.scatter(X.mean(1),range(8),marker='D',s=48,c='#102633',edgecolor='white',zorder=4,label='Mean')
    ax.set_yticks(range(8),labels)
    ax.set_ylim(7.5,-.5)
    ax.grid(axis='y',color='#e1e9ef')
    ax.set_title(title,fontsize=11,weight='bold')
    ax.set_xlabel('Percent')
    ax.tick_params(length=0,pad=5)
fig.legend(*axs[0].get_legend_handles_labels(),ncol=6,loc='upper center',bbox_to_anchor=(.5,-.02),frameon=False)
export(fig,'swap')
with (out/'readouts.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(computed[0]))
    w.writeheader()
    w.writerows(computed)
