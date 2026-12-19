import csv
import numpy as np
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
with open('results.csv') as f:
    data=list(csv.reader(f))[1:]
d={}
for s,k,m,*nums in sorted(data):
    d.setdefault((k,m),[]).append(list(map(float,nums)))
for k in d:
    d[k]=np.array(d[k])*[1,100,1,100,100,1,1]
    assert len(d[k])==10
for k in d:
    diff=d[k]-d[k[0],'Tune']
    guard=((diff[:,2]<=.03)&(diff[:,3]>=-1)).sum()
    print(k,d[k].mean(0).round(4),diff.mean(0)[:4].round(4),diff.std(0,ddof=1)[:4].round(4),guard)
for m in ['Stop','R16']:
    diff=d['Train','Replay']-d['Train',m]
    print(m,diff.mean(0).round(4),diff.std(0,ddof=1).round(4))
c=Canvas('Nonlinear-Memory.pdf',pagesize=(600,802))
c.setAuthor('Alexander Carter')
c.setTitle('Historical logits under feature drift')
ink='#182E43'
teal='#006C67'
muted='#485E71'
def box(x,y,w,h,color):
    c.setFillColor(HexColor(color))
    c.rect(x,802-y-h,w,h,fill=1,stroke=0)
def line(x,y,t,size=10,font='Helvetica',color=ink,right=False):
    c.setFillColor(HexColor(color))
    c.setFont(font,size)
    (c.drawRightString if right else c.drawString)(x,802-y,t)
def page(no,title):
    line(44,40,'CONTINUAL LEARNING    /    EMPIRICAL STUDY',9,'Helvetica-Bold',teal)
    line(556,40,'18 DECEMBER 2026',9,'Helvetica',muted,True)
    box(44,50,512,1,teal)
    line(44,91,title,28,'Times-Bold')
    line(44,112,'Alexander Carter    /    Independent Researcher',10,'Helvetica',muted)
    box(44,753,512,.6,muted)
    line(44,773,'PERMUTED DIGITS     /     NONLINEAR MEMORY',8,'Helvetica-Bold',muted)
    line(556,773,f'0{no}   /   02',9,'Helvetica-Bold',teal,True)
def sub(y,t):
    line(44,y,t,15,'Times-Bold',teal)
def para(y,t,size=10.8):
    for l in simpleSplit(t,'Helvetica',size,510):
        line(44,y,l,size)
        y+=size*1.4
    print('next',y)
def row(y,values,xs,head=False,tint=False):
    if head or tint:
        box(44,y-14,512,20,ink if head else '#E6F3F1')
    for i,(x,v) in enumerate(zip(xs,values)):
        line(x,y,v,9.3,'Helvetica-Bold' if head or i==0 else 'Helvetica','#FFFFFF' if head else ink,i>0)
page(1,'Historical logits under feature drift')
para(144,'Rank-16 memory met the retention criterion on ten permuted digit tasks. Yet with a trainable hidden layer, old-task accuracy reached only 28.90%. Replaying 64 inputs at the same storage cost raised it to 59.53%. Blocking replay gradients to the hidden layer removed most of that advantage.',12)
sub(224,'Retention and acquisition')
xs=[51,193,253,311,374,437,491,546]
row(250,['Map / method','Old CE','Old %','New CE','New %','Drift %','CPU s','Pass'],xs,True)
keys=[(k,m) for k in ('Fixed','Train') for m in ('Tune','R16','Stop','Replay') if (k,m) in d]
for i,k in enumerate(keys):
    a,b,n,p,f,_,t=d[k].mean(0)
    g=d[k]-d[k[0],'Tune']
    count=((g[:,2]<=.03)&(g[:,3]>=-1)).sum()
    row(271+21*i,[k[0]+' / '+k[1],f'{a:.3f}',f'{b:.2f}',f'{n:.3f}',f'{p:.2f}',f'{f:.1f}',f'{t:.2f}',f'{count}/10' if k[1]!='Tune' else '-'],xs,tint=k[1]=='R16')
para(424,'Old averages tasks 1–9 after task 10. New averages tasks 2–10 just after learning each. CE is cross-entropy in nats. Pass counts seeds within both acquisition limits relative to fine-tuning (Tune) under the same map. Each row averages ten runs. CPU time excludes scoring.',9.8)
sub(486,'Paired changes from fine-tuning')
xs=[51,250,346,451,546]
row(511,['Map / method','Old CE','Old points','New CE','New points'],xs,True)
for i,k in enumerate(k for k in keys if k[1]!='Tune'):
    g=d[k]-d[k[0],'Tune']
    vals=[f'{a:+.{j}f} ({b:.{j}f})' for a,b,j in zip(g.mean(0),g.std(0,ddof=1),[3,2,3,2])]
    row(532+21*i,[k[0]+' / '+k[1],*vals],xs,tint=k[1]=='R16')
para(641,'Mean difference (paired sample SD). Negative CE and positive accuracy changes favor memory.',9.7)
para(674,'The primary test required lower mean old CE with trainable R16, at most 0.03 nats extra new CE and at most one percentage point of new accuracy lost. R16 cleared all three thresholds. Full replay reduced old CE by a further 2.270 nats (SD 0.327) versus R16, at a cost of 0.013 extra new CE and 0.30 points of new accuracy. It also took about 49% more training CPU time.')
c.showPage()
page(2,'What the head can preserve')
sub(149,'The fixed-feature identity')
para(170,'Let H contain the hidden activations and intercept at the end of a task, W* its fitted head, and Z = H W* its stored targets. These are predictions before softmax. Labels enter only through current-task cross-entropy. For n examples the head gradient of half the mean squared logit distance is')
box(44,224,512,34,'#E6F3F1')
line(66,246,'H transpose (H W - Z) / n   =   A W - B,     A = H transpose H / n,     B = A W*.',12,'Times-Bold')
para(278,'Sum A and B across earlier tasks and divide the resulting gradient by their count. R16 keeps the top 16 eigenvectors U of the updated A, their eigenvalues and U transpose B. Each update reconstructs the previous approximation first. Truncation discards directions even on a fixed map. When the map moves, current features differ from H. Even full historical moments then miss the current head gradient in general and supply no replay gradient to the hidden layer.')
sub(380,'Testing the role of the hidden layer')
para(402,'Replay retains the 64 smallest random priorities across all training arrivals, with transformed inputs and their task-end logits [1]. Stop uses the same sampling and recomputes current features, but only the head receives the replay gradient. Both layers still learn the current task. Passing the replay gradient through both layers gained 29.68 old accuracy points over Stop (paired SD 2.98).')
para(474,'Drift is the mean relative Frobenius change in test activations, excluding the intercept, from acquisition to task 10 for tasks 1–9. It fell from 113.2% with Stop to 82.0% with Replay. This diagnostic cannot establish causality. Jacobian sketches [2] offer a separate approach to representing earlier sensitivity.')
sub(542,'Design and scope')
para(564,'For each seed (147–156), stratified splits of sklearn digits gave 1,077 train, 360 unused validation and 360 test images. After the original layout came nine pixel permutations. One shared ten-class head started at zero over 64 random tanh units, fixed or trainable. SGD used 600 batches of 64 per task at rate 0.1. Memory added 0.01 times the historical loss, using every retained item for replay.')
para(635,'R16 stores 8 × 16 × (65 + 1 + 10) bytes. Replay stores 64 × (64 pixel bytes + 88 logit and priority bytes). Both use 9,728 extra bytes beyond model and workspace. Tune uses zero. Splits overlap and tasks reuse images. Next test disjoint writers with matched compute and a full-moment control.',10)
para(693,'[1] Buzzega et al. Dark Experience for General Continual Learning: a Strong, Simple Baseline. NeurIPS 2020.\n[2] Heckel. Provable Continual Learning via Sketched Jacobian Approximations. AISTATS 2022.',9)
line(44,734,'OpenAI Codex designed, ran and tested this experiment and drafted the report. Human review is pending.',9,'Helvetica-Oblique',muted)
c.save()
