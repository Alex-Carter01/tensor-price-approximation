from run import pd
d=pd.read_csv('controls.csv')
d['strength']=d.method.map({'Tune':0,'KL64':.3})
d=pd.concat([d,pd.read_csv('others.csv')])
keys=['seed','method','strength']
def means(mask,prefix):
    f=d[mask].groupby(keys)[['ce','acc']].mean().add_prefix(prefix)
    f[prefix+'acc']*=100
    return f
r=means((d.step==10)&(d.task<10),'old_').join(means((d.step==d.task)&(d.step>1),'new_')).reset_index()
for m in ('Tune','KL64','Log64','Log86','Full'):
    by=['seed'] if m in ('Tune','KL64') else ['seed','strength']
    for field in ['old_ce','old_acc','new_ce','new_acc']:
        ref=r[r.method==m].set_index(by)[field]
        r[field+'_'+m]=r[field]-r[by].join(ref,on=by)[field]
r['guard']=(r.new_ce_Tune<=.03)&(r.new_acc_Tune>=-1)
r['joint']=r.guard&(r.old_ce_Tune<0)&(r.old_acc_Tune>0)&(r.old_ce_KL64<=.1)&(r.old_acc_KL64>=-3)
r['advantage']=r.guard&(r.old_ce_Log64<0)&(r.old_acc_Log64>0)
r.to_csv('paired.csv',index=False,float_format='%.9g')
g=r.groupby(keys[1:])
summary=g.mean().drop(columns='seed').join(g.std().filter(regex='old_').add_suffix('_sd'))
summary=summary.join(pd.read_csv('cost.csv').groupby(keys[1:])[['bytes','cpu_s']].mean())
summary.to_csv('summary.csv',float_format='%.9g')
print(summary.iloc[:,:4].join(summary[['guard','joint','advantage','cpu_s']]).round(5).to_string())
print(summary.loc['R16'].filter(regex='old_.*_').T.round(5))
