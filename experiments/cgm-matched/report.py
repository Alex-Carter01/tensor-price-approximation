from run import pd
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit
for name,font in [('R','Sans'),('B','Sans-Bold'),('S','Serif')]:
    fm.registerFont(TTFont(name,'/usr/share/fonts/truetype/dejavu/DejaVu'+font+'.ttf'))
c=canvas.Canvas('Matched-Replay.pdf',pagesize=(612,792))
c.setAuthor('Alexander Carter')
c.setTitle('Matched replay on permuted digits')
ink='#112D42'
green='#00796D'
muted='#415C70'
def txt(x,y,msg,size=10,font='R',color=ink,right=False):
    c.setFillColor(color)
    c.setFont(font,size)
    (c.drawRightString if right else c.drawString)(x,792-y,str(msg))
def box(y,h,color):
    c.setFillColor(color)
    c.rect(46,792-y-h,520,h,stroke=0,fill=1)
def p(y,msg,sz=10,lead=15):
    for line in simpleSplit(msg,'R',sz,520):
        txt(46,y,line,sz)
        y+=lead
    return y
def head(n,label,title):
    txt(46,37,'CONTINUAL LEARNING     /     '+label,9,'B',green)
    txt(566,37,'18 DECEMBER 2026',9,'B',muted,True)
    box(48,1,green)
    txt(46,86,title,24,'S')
    box(745,.7,muted)
    txt(46,765,'Alexander Carter   /   Independent Researcher',9,'R',muted)
    txt(566,765,f'MATCHED REPLAY     {n} / 3',9,'B',green,True)
def title(y,s): txt(46,y,s,13,'B')
def table(y,cols,rows,step=21):
    for i,row in enumerate(rows):
        box(y-14,step,ink if i==0 else '#DEF3ED' if row[0]=='R16' else '#EFF4F7' if i%2 else '#FAFBFC')
        for j,(x,val) in enumerate(zip(cols,row)):
            txt(x,y,val,9,'B' if not i or not j else 'R','white' if not i else ink,j>0)
        y+=step
d=pd.read_csv('summary.csv').set_index(['method','strength'])
r=pd.read_csv('paired.csv')
head(1,'EMPIRICAL COMPARISON','Matched replay on permuted digits')
txt(46,111,'Alexander Carter   ·   Independent Researcher   ·   18 December 2026',10,'R',muted)
p(145,'At 9,728 bytes, a rank-16 summary improved retention over replay of 64 examples under the same squared-logit loss. Its advantage depended on how replay used the budget. Storing 86 examples with lower-precision targets essentially closed the cross-entropy gap.',11,16)
title(216,'Performance after ten tasks')
rows=[['Method','Bytes','CPU s','Old CE','Old %','New CE','New %','Guard','Joint']]
for m,l in [('Tune',0),('KL64',.3),('R16',.01),('Log64',.01),('Log86',.01),('Full',.01)]:
    a=d.loc[(m,l),:]
    rows.append([m,f'{a.bytes:,.0f}',f'{a.cpu_s:.3f}',f'{a.old_ce:.3f}',f'{a.old_acc:.2f}',f'{a.new_ce:.3f}',f'{a.new_acc:.2f}',f'{10*a.guard:.0f}/10',f'{10*a.joint:.0f}/10'])
table(246,[52,157,212,273,328,390,449,510,559],rows)
p(409,'Means over ten runs. Old measures average tasks 1–9 at the end. New measures average each task immediately after training it, for tasks 2–10. CE is cross-entropy in nats. CPU seconds cover training and memory updates per run, excluding evaluation. All squared losses use λ = 0.01.',9.5,14)
title(480,'What counts as useful retention?')
p(504,'The acquisition guard allows at most 0.03 extra new CE and one percentage point of new accuracy loss versus fine-tuning (Tune). The joint rule also requires lower old CE and higher old accuracy than Tune, with old CE within +0.10 and old accuracy within −3 points of predictive replay (KL64) or better. Counts apply both thresholds before rounding.')
p(579,'R16 met the joint rule on average and on nine seeds. On seed 152 it trailed KL64 by 3.18 accuracy points. Full moments gave the best old performance, but required 39,000 bytes and passed acquisition on only six seeds. KL64 itself failed acquisition on every seed.')
title(651,'Primary decision')
p(675,'The planned comparison required both old measures to improve over Log64 in the mean while R16 passed acquisition. R16 met this rule, with 0.110 lower CE and 0.61 points higher accuracy. Its absolute old accuracy was still only 37.02%, far below its 93.26% on new tasks.')
c.showPage()
head(2,'PAIRED RESULTS','Where the advantage disappears')
p(118,'Differences below subtract the comparator from R16. Negative CE and positive accuracy favor R16. Each spread is the sample standard deviation of ten paired differences. Accuracy differences are percentage points. The same split and task sequence define each pair.')
rows=[['Comparator','Δ old CE','SD','Δ old accuracy','SD']]
for m in ['Log64','Log86','Full','KL64','Tune']:
    a=d.loc[('R16',.01),:]
    rows.append([m]+[f'{a[k+m+suffix]:{sign}.4f}' for k in ('old_ce_','old_acc_') for suffix,sign in [('', '+'),('_sd','')]])
table(184,[52,243,321,480,558],rows,19)
title(320,'Seed-level comparison at λ = 0.01')
rows=[['Seed','Δ CE vs Log64','Δ pp vs Log64','R16 G/J','Log64 G/J','Log86 G/J','Full G/J']]
for s,v in r[r.strength==.01].groupby('seed'):
    f=v.set_index('method')
    a=f.loc['R16']
    rows.append([s,f'{a.old_ce_Log64:+.4f}',f'{a.old_acc_Log64:+.2f}']+[' / '.join('Y' if k else 'N' for k in f.loc[m,['guard','joint']]) for m in ['R16','Log64','Log86','Full']])
table(349,[52,180,277,345,420,495,559],rows,17)
p(546,'G/J shows acquisition and joint passes. R16 improved both old measures over Log64 while passing acquisition on 7/10 seeds. Accuracy fell on 149 and 152. CE rose slightly on 155.',9.5,14)
title(601,'Sensitivity to the penalty')
p(624,'At λ = 0.005, R16 beat Log64 by 0.070 CE and 0.39 points. At 0.020 the gaps widened to 0.155 and 1.08 points, but R16 missed the mean CE guard (+0.0328). Only three seeds passed acquisition. The other three squared-loss methods passed on none at 0.020.')
p(685,'Across λ = 0.005, 0.010 and 0.020, R16 minus Log86 CE was +0.0050, +0.0004 and −0.0061. The small gaps and shifting signs give little reason to prefer R16 for CE against compact replay. No equivalence margin was tested.')
c.showPage()
head(3,'DESIGN & SCOPE','What the memory preserves')
title(122,'One stream, six memory designs')
p(146,'For seeds 147–156, stratified splits of scikit-learn digits held out 360 test and 360 unused validation images, leaving 1,077 training images. Ten tasks reused each partition with identity then nine random pixel permutations. We divided intensities by 16 and appended an intercept. One zero-initialized 65 × 10 softmax head learned without task IDs. Each task used 600 mean cross-entropy SGD updates of 64 examples with replacement at step size 0.4.')
p(236,'Tune uses current labels alone. Each replay method keeps the lowest random priorities globally, evaluates every retained item at each update and freezes its own teacher at the end of the arrival task. Teacher values can diverge as training proceeds. KL64 adds 0.3 times mean forward KL to the student, storing FP64 pixels, probabilities and priorities.')
title(315,'Historical logits as regression targets')
p(338,'For task i, let Xᵢ contain n input rows and Zᵢ = XᵢWᵢ be fitted post-task logits. The historical penalty averages half the squared Euclidean logit error over items, scaled by λ. These targets encode prior predictions, not class labels. After t equal tasks, the full gradient is')
box(380,39,'#DEF3ED')
txt(57,405,'λ (AW − B) / t       where    A = Σ XᵢᵀXᵢ / n     and    B = Σ XᵢᵀZᵢ / n.',12,'R',green)
p(441,'Full stores dense A and B. Its gradient matched explicit replay to within 10⁻¹¹ on a five-task fixture. R16 reconstructs its prior approximation, adds the new terms and retains the leading 16 eigenvectors U, their eigenvalues and UᵀB in FP64. Discarded components cannot be recovered from that state. Each component costs 8 × (65 + 1 + 10) bytes.')
p(516,'Log64 stores 64 byte pixels losslessly, ten FP64 logits and one FP64 priority per item. Log86 uses FP32 logits, reducing cost from 152 to 112 bytes per item. Counts exclude the shared model, task index, temporary arrays and offline records. Runs used one BLAS thread.')
title(579,'Scope and next test')
p(602,'Overlapping splits of one corpus and repeated images limit generalization. No privacy property follows from discarding examples. Test disjoint task populations next, fixing the byte budget and matching acquisition on validation data before comparing held-out retention.')
p(663,'Related work   •   Buzzega et al., Dark Experience for General Continual Learning: a Strong, Simple Baseline (NeurIPS 2020), sampled logits during training. Heckel, Provable Continual Learning via Sketched Jacobian Approximations (AISTATS 2022), studied Jacobian sketches. This comparison tests a linear summary empirically.',8.6,12)
p(721,'AI assistance covered study design, implementation, execution, analysis and manuscript preparation.',8.6,12)
c.save()
