from pilot import pd,reportlab
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from pathlib import Path
for n,f in [('R','Vera'),('B','VeraBd')]:
    fm.registerFont(TTFont(n,str(Path(reportlab.__file__).parent/'fonts'/(f+'.ttf'))))
c=Canvas('Sequential-Learning.pdf',pagesize=(612,792))
c.setTitle('Keeping old predictions while learning a new pixel order')
c.setAuthor('Alexander Carter')
ink='#142D45';teal='#006E66';muted='#475F72';rust='#B34618'
def label(x,y,s,size=10,font='R',color=ink,right=False):
    c.setFont(font,size);c.setFillColor(HexColor(color))
    assert x+(0 if right else fm.stringWidth(s,font,size))<600,s
    (c.drawRightString if right else c.drawString)(x,792-y,s)
def rect(x,y,w,h,col):
    c.setFillColor(HexColor(col));c.rect(x,792-y-h,w,h,fill=1,stroke=0)
def para(y,s,size=10.5):
    for line in simpleSplit(s,'R',size,516):
        label(48,y,line,size)
        y+=size+4
    return y
def header(num,title):
    label(48,38,'SEQUENTIAL LEARNING     /     DIGITS PILOT',9,'B',teal)
    label(564,38,'18 DECEMBER 2026',9,'B',muted,True)
    rect(48,50,516,1,teal)
    label(48,84,title,22,'B')
    label(48,759,'Alexander Carter    /    Independent Researcher',9,'R',muted)
    label(564,759,f'{num}   /   2',9,'B',teal,True)
def heading(y,s): label(48,y,s,13,'B',teal)
r=pd.read_csv('test.csv').set_index('seed')
def get(m):return r[r.method==m].iloc[:,1:]
d=get('KL')-get('Tune')
header(1,'Keeping old predictions as pixels move')
label(48,108,'Alexander Carter   ·   Independent Researcher',11,'B',muted)
para(139,'A classifier learned digits in their original layout (A), then learned the same digits with shuffled pixels (B). Matching its earlier predictions on 64 images preserved 25.33 percentage points of A accuracy versus fine-tuning. B accuracy fell by 0.53 points.',11)
heading(213,'Test performance across ten paired runs')
for j,(m,name) in enumerate([('', 'Training rule'),('Frozen','Before B / frozen'),('Tune','Fine-tuning'),('L2','Isotropic'),('EWC','Diagonal EWC'),('KL','Predictive KL'),('Replay','Label replay')]):
    y=240+j*24
    if j==0 or j==5 or j%2==0:rect(48,y-16,516,23,ink if not j else '#D8F1EB' if j==5 else '#F1F5F7')
    col='#ffffff' if not j else ink
    label(55,y,name,9,'B',col)
    for i,h in enumerate(['A loss','A accuracy %','B loss','B accuracy %']):
        a=get(m).iloc[:,i]
        v=a*(100 if i%2 else 1); k=2 if i%2 else 3
        label(251+i*101,y,h if not j else f'{v.mean():.{k}f} ± {v.std():.{k}f}',9,'B' if not j or j==5 else 'R',col,True)
label(48,409,'Mean ± sample SD. Loss is cross-entropy in nats per image. Frozen gives the common A baseline.',9,'R',muted)
heading(443,'How much retention did each run buy?')
label(48,465,'A loss reduction versus fine-tuning, in nats',9,'B',muted)
for i,(s,row) in enumerate(d.iterrows()):
    y=484+i*15
    col=rust if row.B_ce>.03 or row.B_acc<-.01 else teal
    label(49,y,str(s),8.5)
    rect(81,y-7,-row.A_ce*201,7,col)
    label(87-row.A_ce*201,y,f'{-row.A_ce:.2f}',8.5,'B',col)
for j,line in enumerate(['All ten runs reduced A loss.','Seven met both B limits.','','Orange bars mark misses.','Seeds 147 and 151 exceeded','the B loss allowance. Seed 149','lost 1.39 accuracy points.']):
    label(389,490+16*j,line,10,'B' if j<2 else 'R',rust if j==3 else ink)
heading(660,'The mean passed both limits')
para(682,'The prespecified A loss difference was −0.701 nats (paired SD 0.352). B loss rose 0.021 nats against a 0.030 allowance, and the accuracy decline stayed below one point. Freezing kept all of A but scored only 9.72% on B. Even predictive KL left A accuracy 7.78 points below its starting value.')
c.showPage()
header(2,'What the comparison controls')
y=115
def block(title,s):
    global y
    heading(y,title)
    y=para(y+21,s,10.2)+12

block('One head, two layouts','We divided the 64 pixels of each scikit-learn digits image by 16. Each of ten seeds (147–156) stratified 1,797 images into 1,077 training, 360 validation and 360 test cases. Each partition supplied both layouts with the same labels. One random permutation per seed defined B. A zero-initialized linear softmax model had 650 parameters including biases. We ran 600 SGD updates per task at step 0.4 on batches of 64 drawn with replacement. Every active method started B from the same A fit and saw identical B batches within a seed.')
block('What each update remembers','Fine-tuning minimized mean B cross-entropy. Anchors added half the weighted sum of squared changes from A, scaled by a tuned coefficient. Isotropic weights were one. EWC used the diagonal model Fisher, averaging squared input times p(1 − p) for each class over A training images, including a constant bias input, then dividing by the grand mean. Here p is the A model probability. Buffer methods added a scaled mean over the same 64 random A training images drawn without replacement. KL used old-to-current predictive divergence at temperature one. Replay used true-label cross-entropy.')
block('Storage and tuning','Extra persistent state in float64 was zero for fine-tuning, 5,200 bytes for the isotropic anchor and 10,400 for EWC. KL used 37,888 bytes for inputs and probabilities. Replay needed 33,280 bytes with int64 labels. Counts exclude temporary arrays, the current model and shared validation data. Both buffers add 64 old examples per step, so compute differs. B also exposes every A training image in permuted form. No method explicitly inverted that permutation.')
y=para(y-3,'Per seed and method we tested seven positive strengths plus zero. We chose the lowest A validation loss within 0.03 nats extra B loss and one point of B accuracy decline versus fine-tuning, breaking ties toward smaller weights. All choices preceded test scoring. The primary criterion required lower mean test A loss under KL with the same B limits on means.',10.2)+14
block('Scope and decisive next test','The A loss savings versus fine-tuning were 0.119 nats for isotropic anchoring, 0.188 for EWC and 0.655 for replay. Replay came close to KL. Access to old inputs may explain much of the gain. Overlapping splits mix partition, optimization and permutation variation. They cannot establish independent replication or transfer to new classes. Next, compare KL and replay at equal bytes and equal forward passes on independently collected corpora with disjoint A and B writers. Lock strengths on development data and require both B limits on each corpus.')

y=para(y,'Kirkpatrick et al., Overcoming catastrophic forgetting in neural networks (2017), arXiv:1612.00796, motivate EWC. Buzzega et al., Dark Experience for General Continual Learning (2020), arXiv:2004.07211, match stored logits. Our exploratory comparison uses endpoint probabilities and extends the earlier digits compression pilot to sequential updates.',9)+5
para(y,'AI disclosure. OpenAI Codex designed and ran the pilot, checked outputs and drafted this report. Independent human verification is pending.',9)
c.save()
