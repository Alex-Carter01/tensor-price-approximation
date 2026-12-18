import pandas as pd,numpy as np
from scipy.stats import spearmanr
a=pd.read_csv("runs.csv")
d=pd.read_csv("digits.csv",dtype={'order':str})
assert len(a)==3150 and not a.duplicated(['layout','seed','condition','rank']).any()
assert len(d)==300 and not d.duplicated(['order','seed']).any()
for r in [2,4]:
 g=a[a['rank']==r].groupby(['condition','layout']).mean(numeric_only=True)
 for c in ['equal','mixed','reverse']:
  u=g.loc[c]
  print(r,c,[round(float(spearmanr(u[k].round(10),u.loss400).statistic),4) for k in ['price','weighted','peak','bound','sum_tail']])
 for s in [None,0,1,2,3,4]:
  x=g if s==None else a[(a['rank']==r)&(a.seed==s)].set_index(['condition','layout']).sort_index().drop(columns='edges')
  t=x.loc['mixed']-x.loc['reverse']
  print(s,[round(float(spearmanr(t[k].round(10),t.loss400).statistic),4) for k in ['weighted','bound','sum_tail']],sum(t.weighted.round(10)==0))
