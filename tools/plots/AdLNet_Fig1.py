from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys
source=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[2]/'analysis'/'effects.csv'
data=list(csv.DictReader(open(source)))
fig,axs=plt.subplots(1,2,figsize=(9.2,3.18))
fig.subplots_adjust(left=.12,right=.835,top=.81,bottom=.28,wspace=.76)
colors=['#a53c18','#286397','#06766c','#754d99','#996b03']
for i,(ax,ds,title) in enumerate(zip(axs,['CM','MICE'],['ColoredMNIST   /   OOD','MICE   /   row split'])):
 rs=[next(r for r in data if r['task']==ds and r['contrast']==k) for k in ['B-A','C-A','B-D','D-A','B-C']]
 ax.set_ylim(4.55,-.55)
 ax.axvline(0,color='#637786',lw=1)
 ax.grid(axis='y',color='#e4e8ec',lw=.8)
 for j in range(5):
  ax.scatter([float(r[str(42+j)]) for r in rs],[y+(j-2.6)*.141 for y in range(5)],c=colors[j],s=21,zorder=3,label=str(42+j))
 ax.scatter([float(r['mean']) for r in rs],[y+.39 for y in range(5)],marker='D',c='#112b43',edgecolors='white',linewidth=.8,s=47,zorder=4,label='Mean')
 ax.set_yticks(range(5),['B−A','C−A','B−D','D−A','B−C'])
 ax.set_title(title,loc='left',weight='bold',fontsize=11,color='#112b43',pad=13)
 ax.text(1.04,1.04,'Mean ± SD',transform=ax.transAxes,fontsize=10,weight='bold')
 for y,r in enumerate(rs):
  v=float(r['mean'])
  ax.text(1.04,y,(f'{v:+.2f}' if v else ' 0.00')+' ± '+format(float(r['sd']),'.2f'),transform=ax.get_yaxis_transform(),va='center',fontsize=10)
 ax.set_xlim(*[(-6,12),(-3,1.5)][i])
 ax.set_xticks([[-5,0,5,10],[-3,-2,-1,0,1]][i])
 ax.spines[:].set_visible(False)
 ax.tick_params(length=0,pad=4)
 ax.set_xlabel('Paired accuracy difference (pp)',fontsize=10)
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=6,frameon=False,fontsize=10)
matplotlib.rcParams['pdf.fonttype']=42
for ext in ('png','pdf'):
 fig.savefig('AdLNet_Fig1_Paired.'+ext,dpi=240,bbox_inches='tight',pad_inches=.07)
from PIL import Image
img=Image.open('AdLNet_Fig1_Paired.png')
img.thumbnail((820,350))
img.save('fig1_check.png')

