from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from analysis import *
c=Canvas('Domains-and-Tasks.pdf',pagesize=(595,842))
c.setTitle('Domains and tasks | A shared binary classifier')
c.setAuthor('Alexander Carter')
ink='#152841'
teal='#006D68'
def label(x,y,text,size=10,font='Helvetica',color=ink,right=False):
    c.setFont(font,size)
    c.setFillColor(color)
    (c.drawRightString if right else c.drawString)(x,842-y,str(text))
def bar(y,h,color):
    c.setFillColor(color)
    c.rect(44,842-y-h,507,h,fill=1,stroke=0)
def start(n,title):
    bar(31,3,teal)
    label(44,53,'CONTINUAL LEARNING     /     DOMAINS AND TASKS',9,'Helvetica-Bold',teal)
    label(551,53,'EMPIRICAL STUDY      0%d  /  03'%n,9,'Helvetica-Bold',teal,True)
    label(44,95,title,26,'Times-Bold')
    bar(793,1,teal)
    label(44,810,'Alexander Carter    /    Independent Researcher',9)
    label(551,810,'18 December 2026',9,right=True)
def head(y,title):
    label(44,y,title,14,'Helvetica-Bold',teal)
def para(y,text,size=11,limit=770):
    p=Paragraph(text,ParagraphStyle('p',fontName='Helvetica',fontSize=size,leading=size*1.35,textColor=ink))
    _,h=p.wrap(506,800)
    assert y+h<limit,(text[:30],y+h,limit)
    p.drawOn(c,44,842-y-h)
def table(y,rows,xs):
    for i,row in enumerate(rows):
        v=y+i*23
        bar(v,23,ink if not i else ('#E5F3F1' if row[0]=='Rank7' else ['#F1F4F7','#FAFBFC'][i%2]))
        for j,(x,s) in enumerate(zip(xs,row)):
            label(x,v+15,s,10,'Helvetica-Bold' if not i or not j else 'Helvetica',ink if i else 'white',j>0)
methods=['Tune','Replay','Rank7','Full']
start(1,'A narrow gain across three domains')
para(118,'A rank-seven summary of historical predictions beat eight replay examples by <b>0.20 percentage points</b> on earlier tasks. That advantage was small next to the paired seed SD of 1.88 points. Both methods retained less than 47% accuracy.',13,202)
head(221,'Retention and new learning')
table(237,[['Method','Old %','Old CE','New %','New CE','Pass / 12','Bytes','CPU ms']]+[[m,f'{a.acc[m].mean():.2f}',f'{a.ce[m].mean():.3f}',f'{b.acc[m].mean():.2f}',f'{b.ce[m].mean():.3f}',str(guards(m)),str(d[d.method==m].bytes.iloc[0]),f'{cpu[m]:.1f}'] for m in methods],[52,168,230,290,350,424,478,542])
para(361,'Old scores average the first two tasks after the third fit. New scores measure tasks two and three immediately after each fit. Accuracy is in percent. Cross-entropy (CE) is in nats, lower is better. CPU time averages one three-task sequence, excluding preprocessing and scoring.',10,416)
head(441,'How Rank7 differs from each alternative')
def delta(tab,m,key):
    x=contrast(tab,m)[key]
    return f'{x.mean():+.3f} ± {x.std():.3f}'
table(456,[['Subtract','Old points','Old CE','New points','New CE']]+[[m]+[delta(t,m,k) for t in (a,b) for k in ('acc','ce')] for m in ['Replay','Tune','Full']],[52,231,333,437,542])
para(560,'Entries give the mean and sample SD of paired differences across 12 seeds. Each seed averages all six orders equally. The splits overlap, so these spreads describe sensitivity to resampling. They do not measure uncertainty across independent populations.',10,619)
head(644,'The planned rule passed by a thin margin')
para(660,'We required a positive old-accuracy difference over replay and limited the cost versus fine-tuning to one point of new accuracy and 0.03 nats of new CE on average. Rank7 lost 0.52 points and added <b>0.02977 nats</b>. Only 5 of 12 seeds met both limits individually, and 7 of 12 beat replay on old accuracy. Full moments had the best average retention at almost twice the memory.',11,785)
c.showPage()
start(2,'Which task comes last matters')
para(117,'The same head learned wine (W), breast cancer (C) and digits (D) in every order. Reading left to right, CDW ends with wine. Each row averages paired runs on the same 12 splits.',12,180)
head(197,'Final accuracy on earlier tasks by order')
def block(y,by,keys):
    m=means(old,by)
    n=means(new,by)
    order=by=='order'
    table(y,[[by.title()]+methods+['Gap, pp','Gap, CE' if order else 'New R7 %']]+[[k]+[f'{m.acc[z][k]:.2f}' for z in methods]+[f'{contrast(m).acc[k]:+.2f}',f'{contrast(m).ce[k]:+.3f}' if order else f'{n.acc.Rank7[k]:.2f}'] for k in keys],[52,175,244,310,373,451,541])
block(212,'order',['DWC','WDC','CDW','DCW','WCD','CWD'])
para(383,'Gaps subtract replay from Rank7. The accuracy difference reversed when the two earlier tasks switched places before digits (WCD versus CWD). Comparing different last tasks also changes which datasets enter the old score. The 21.76-point range for Rank7 therefore mixes order and dataset effects.',10.5,454)
head(477,'Final accuracy by earlier dataset')
block(493,'task','WCD')
para(597,'The first four scores per row use orders where the dataset was first or second. The last column shows immediate Rank7 accuracy when it was second or third. The two sets of positions differ, so subtracting these columns would not give paired forgetting.',10,650)
head(674,'The average hides a reversal on wine')
para(688,'Rank7 gained 0.70 points over replay on breast cancer and 0.12 on digits but lost 0.23 on wine. Old CE improved on all three by 0.087, 0.086 and 0.031 nats, respectively. The largest accuracy gain still left the cancer task at just 32.33%. These are artificial classification tasks with no clinical interpretation.',11,787)
c.showPage()
start(3,'What the learner remembers')
head(132,'Three datasets, one binary decision')
para(144,'For seeds 147–158, we held out a stratified 25% of each scikit-learn dataset. Positives were wine class 0 (45 test rows), benign breast tumors (143) and odd digits (450). Within each training split we standardized inputs, fit full-SVD PCA, standardized its first 13 scores and applied tanh. The shared logistic head sees only these coordinates and an intercept.',10.5,226)
para(231,'Input width identifies the external adapter. Matching components by variance rank is artificial. Signs and feature meanings can conflict across datasets. The classifier gets no task ID. Each sequence starts at zero and uses 600 SGD steps per task on mean logistic loss, step size 0.4, with paired batches of 64 sampled with replacement. Test outcomes never select settings.',10.5,314)
head(335,'Matching fitted logits')
para(348,'For each past design X with n rows, the teacher is the fitted score z = Xw at task end. The added loss is 0.01 times the task average of half the mean squared error to z. Historical targets are frozen scores, not class labels. Full sums A = X<super>T</super>X / n and b = X<super>T</super>z / n over arrivals. Its unscaled gradient is (Aw - b) divided by the number of past tasks.',10.5,432)
para(435,'Rank7 merges each new pair into the previous reconstruction, keeps the seven leading eigenvectors U of A, their eigenvalues and U<super>T</super>b, then reconstructs b by projection. Replay keeps eight randomly ordered rows after task one and four per domain after task two. Updates use the entire buffer. Memory writes stop before the final task is scored.',10.5,515)
head(537,'Persistent float64 payload')
para(550,'Rank7 uses 14 × 7 + 7 + 7 numbers. Replay uses 8 × (13 inputs + 1 score), recreating the intercept. Full uses 14 × 14 + 14. All share a 112-byte head. Outside these budgets, retaining the three fitted transforms requires 14,320 numeric bytes in the specified representation. Counts exclude array headers, scratch space and offline evaluation records. BLAS ran on one thread.',10.5,632)
head(655,'A test of alignment')
para(666,'Repeat with fixed random sign flips on each domain’s PCA coordinates and paired splits. Check whether the advantage survives changes in orientation. Replay here adapts the logit matching idea in [1]. The online eigenspace approximation differs from the Jacobian sketch in [2].',10,719)
para(729,'[1] Buzzega et al. Dark Experience for General Continual Learning: a Strong, Simple Baseline. NeurIPS 2020.<br/>[2] Heckel. Provable Continual Learning via Sketched Jacobian Approximations. AISTATS 2022.<br/><b>AI disclosure</b>   OpenAI Codex designed and ran the experiment, tested the code and drafted this report.',8.8,789)
c.save()
