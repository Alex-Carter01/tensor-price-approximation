import pandas as pd,numpy as np
from scipy.stats import spearmanr
a=pd.read_csv('runs.csv')
b=a.groupby(['rank','condition','layout']).mean(numeric_only=True).reset_index()
for (r,c),g in b.groupby(['rank','condition']):
 print(r,c,'mean',g.loss400.mean(),'by metric, steps 50/400')
 for col in ['price','chord','peak','weighted','bound','sum_tail']:
    print(col,*[round(spearmanr(g[col].round(10),g[l]).statistic,3) for l in ['loss50','loss400']])
 print('price per seed',[round(spearmanr(h.price,h.loss400).statistic,3) for _,h in a[(a['rank']==r)&(a.condition==c)].groupby('seed')])
 u=g[g.peak==3]
 print('peak3',len(u),spearmanr(u.price,u.loss400).statistic)
for r in [2,4]:
 x=b[(b['rank']==r)&(b.condition=='mixed')].set_index('layout')
 y=b[(b['rank']==r)&(b.condition=='reverse')].set_index('layout')
 print('swaps',r,(x.loss400-y.loss400).abs().median(),spearmanr(x.weighted-y.weighted,x.loss400-y.loss400).statistic)
 print(pd.concat([x.price,x.loss400,y.loss400],axis=1).iloc[(x.loss400-y.loss400).abs().argmax()])
d=pd.read_csv('digits.csv',dtype={'order':str})
f=d.groupby('order').mean()
print(f.agg(['min','max','mean']).T)
print('entropy by seed', [float(spearmanr(t.entropy,t.test).statistic) for _,t in d.groupby('seed')])
import matplotlib.pyplot as plt
fig,axs=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
for ax,c,title in zip(axs,['equal','mixed'],['Equal strengths','Unequal strengths']):
 g=b[(b['rank']==2)&(b.condition==c)]
 ax.scatter(g.price,g.loss400,s=26,alpha=.53,color='#086a84')
 ax.set(xlabel='Exact line price',ylabel='Relative squared error',ylim=(-.04,1),xticks=range(4,17,2))
 ax.set_title(title+'   ρ = %.2f'%spearmanr(g.price,g.loss400).statistic,loc='left',weight='bold',fontsize=12)
ax=axs[-1]
ax.scatter(f.entropy,f.test,s=26,alpha=.75,color='#b65529')
ax.set(xlabel='Sum of cut entropies',ylabel='Test cross-entropy')
ax.set_title('Handwritten digits   ρ = %.2f'%spearmanr(f.entropy,f.test).statistic,loc='left',weight='bold',fontsize=12)
for ax in axs:
 ax.spines[['top','right']].set_visible(False)
 ax.grid(axis='y',alpha=.22)
fig.savefig('comparison.png',dpi=165)
