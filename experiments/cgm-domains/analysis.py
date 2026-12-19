import pandas as pd
d=pd.read_csv('results.csv')
d['acc']*=100
d['current']=[o[i-1]==t for o,i,t in zip(d.order,d.step,d.task)]
old=d[(d.step==3)&~d.current]
new=d[(d.step>1)&d.current]
def means(df,by='seed'):
    return df.groupby([by,'method'])[['acc','ce']].mean().unstack()
a,b=means(old),means(new)
def contrast(df,ref='Replay',m='Rank7'):
    return df.xs(m,axis=1,level=1)-df.xs(ref,axis=1,level=1)
def guards(m):
    diff=contrast(b,'Tune',m)
    return ((diff.acc>=-1)&(diff.ce<=.03)).sum()
cpu=d.groupby(['seed','order','method']).cpu_s.sum().groupby('method').mean()*1000
if __name__=='__main__':
    for table in a,b:
        print(table.agg(['mean','std']).T)
        for ref in ['Replay','Tune','Full']:
            print(ref,contrast(table,ref).agg(['mean','std']))
    print(cpu, [guards(m) for m in cpu.index])
    print(means(old,'order'),means(old,'task'),means(new,'task'))
    print(contrast(a))
