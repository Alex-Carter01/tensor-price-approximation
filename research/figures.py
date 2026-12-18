import numpy as np,pandas as pd,matplotlib.pyplot as plt
from matplotlib.patches import Polygon
plt.rcParams.update({'font.size':9,'text.color':'#173349','axes.labelcolor':'#173349','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
ink='#173349';teal='#087E79';rust='#C35831'
fig,axes=plt.subplots(1,3,figsize=(7,1.95),layout='constrained')
for ax,label,X in zip(axes,['Line','Planar grid (4 × 2)','Cube'],[np.array([[i,0] for i in range(8)]),np.array([[i//2,i%2] for i in range(8)]),np.array([[i%2+.39*(i//4),i//2%2+.48*(i//4)] for i in range(8)])]):
    ax.set_title(label,fontsize=10,loc='left',weight='bold')
    if label=='Cube':
        for i in range(8):
            for k in [1,2,4]:ax.plot(*X[[i,i^k]].T,color='#c9d5dd',lw=.7,zorder=0)
    for ids,col in [([0,1,2],teal),([4,5,6],rust),([3,7],ink)]:
        if len(ids)==3:ax.add_patch(Polygon(X[ids],color=col,alpha=.15))
        if label=='Line' and ids[0]==3:
            ax.plot([3,3,7,7],[0,1.1,1.1,0],color=col)
        else:ax.plot(*X[ids+ids[:1]].T,color=col)
        for i in ids:ax.text(*X[i],str(i),color='white',ha='center',va='center',fontsize=8,bbox=dict(boxstyle='circle,pad=.21',fc=col,ec='none'))
    ax.axis('off');ax.set_aspect('equal');ax.margins(.13)
fig.savefig('geometry.pdf')
a=pd.read_csv('selection.csv')
fig,axes=plt.subplots(1,2,figsize=(7,2.65),layout='constrained',sharey=True)
for ax,(group,title) in zip(axes,[('pair','Pairs'),('triple','Two triples and one pair')]):
    names=['random','grid','cube','line','entropy','tail_sum','svd']
    b=a[a.group==group].groupby(['policy','tree']).error.mean().unstack().loc[names]
    for t,color,label in [(0,teal,'Chain'),(1,rust,'Tree')]:
        ax.barh(np.arange(7)+.18*(2*t-1),b[t],height=.34,label=label,color=color)
    ax.set_yticks(np.arange(7),['Uniform','Grid price','Cube price','Line price','Cut entropy','Tail sum','Best SVD'])
    ax.set_title(title,loc='left',fontsize=10,weight='bold')
    ax.set_xlabel('Mean squared error');ax.set_axisbelow(True);ax.grid(axis='x',alpha=.23)
axes[0].invert_yaxis();axes[0].legend(loc='lower right',frameon=False)
fig.savefig('selection.pdf')
