from pilot import *
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit
for name,file in [('R','DejaVuSans'),('B','DejaVuSans-Bold')]:
    fm.registerFont(TTFont(name,'/usr/share/fonts/truetype/dejavu/'+file+'.ttf'))
c=canvas.Canvas('Cross-Dataset-Replication.pdf',pagesize=(612,792))
c.setTitle('Cross-dataset replication of tensor-train order selection')
c.setAuthor('Alexander Carter')
ink='#122C42'; accent='#006B60'; muted='#405D71'; pale='#E8F4F1'
def txt(x,y,s,n=10,font='R',color=ink,right=False):
    c.setFont(font,n); c.setFillColor(color)
    assert fm.stringWidth(s,font,n)<530
    (c.drawRightString if right else c.drawString)(x,792-y,s)
def box(x,y,w,h,color=pale):
    c.setFillColor(color); c.rect(x,792-y-h,w,h,fill=1,stroke=0)
def para(y,s,n=10.5,w=512):
    for l in simpleSplit(s,'R',n,w):
        txt(48,y,l,n); y+=n*1.45
    return y
def start(i,title):
    txt(48,39,'TENSOR-TRAIN COMPRESSION     /     REPLICATION STUDY',9,'B',accent)
    txt(564,39,'18 DECEMBER 2026',9,'B',muted,True)
    box(48,53,516,1,accent)
    txt(48,91,title,22,'B')
    box(48,744,516,1,accent)
    txt(48,765,'Alexander Carter   /   Independent Researcher',9,'R',muted)
    txt(564,765,f'{i}   /   3',9,'B',accent,True)
def sub(y,s):txt(48,y,s,13,'B',accent)
s=pd.read_csv('selected.csv')
native=s[s.layout==0]
groups=[('wine','Wine',1,2),('breast_cancer','Breast cancer',1,2),('digits','Digits',4,6)]
start(1,'Does Fisher selection transfer?')
para(122,'Fisher selected tensor-train orders with lower mean test cross-entropy than class-mean entropy at both budgets on wine and breast cancer. The prespecified test passes. Wine exposes a tradeoff. Fisher lost 4.17 percentage points of accuracy against entropy at each budget.',11.5)
sub(220,'Paired test loss under the original column layout')
para(242,'Mean Fisher minus entropy in nats per example. Longer bars to the left of zero favor Fisher. SD measures variation across ten paired splits. Wins count strictly lower loss.',10)
for x,h in [(167,'Budget'),(352,'0'),(423,'Mean'),(496,'SD'),(562,'Wins')]:txt(x,289,h,9,'B',muted,True)
for j,(ds,label,a,b) in enumerate(groups):
    for k,cap in enumerate([a,b]):
        d=native.query('dataset==@ds and cap==@cap and method=="fisher"').gap
        y=315+j*66+k*26
        if not k:txt(48,y,label,10,'B')
        txt(166,y,str(cap),10,'R',ink,True)
        box(350+d.mean()*1420,y-10,-d.mean()*1420,10,accent if j<2 else muted)
        for x,v in [(423,f'{d.mean():.4f}'),(496,f'{d.std():.4f}'),(562,str((d<-1e-10).sum())+'/10')]:txt(x,y,v,10,'R',ink,True)
box(350,297,1,186,muted)
para(505,'Digits repeats the previous experiment as a check. Its examples and splits are reused. The budget numbers denote different rank schedules across datasets, detailed on page 3.',9.5)
sub(565,'Column order changes the size of the advantage')
para(589,'Across three fixed shuffles, Fisher retained a lower mean loss in all 12 tabular comparisons. On wine at budget 2, the gap ranged from −0.164 to −0.002 nats. At the latter layout, Fisher won only five splits. On breast cancer at budget 1, shuffling raised Fisher’s own mean degradation from 0.063 to 0.156–0.212 nats.')
para(681,'The result supports transfer of the direction of the loss comparison to these two datasets. It does not establish a universal selector, stable accuracy or deployable compression.')
c.showPage()
start(2,'Seven ways to choose an order')
para(117,'Original layouts, ten split means. Δ is test cross-entropy minus dense cross-entropy in nats. SD is the sample standard deviation of Δ. Accuracy is a percentage. Shading marks the smallest mean Δ in each column group.',10)
for j,(ds,label,a,b) in enumerate(groups):
    y=177+175*j
    t=native[native.dataset==ds]
    sub(y,label)
    txt(564,y,f'Dense     {t.dense_ce.mean():.4f} nats    /    {100*t.dense_acc.mean():.2f}% correct',9,'R',muted,True)
    for k,cap in enumerate([a,b]):
        x=181+k*196
        for offset,h in [(58,f'Δ  (cap {cap})'),(116,'SD'),(180,'Acc. %')]:txt(x+offset,y+21,h,9,'B',muted,True)
        d=t[t.cap==cap].groupby('method')
        for i,m in enumerate(methods+['uniform']):
            yy=y+41+i*17
            if not k:txt(48,yy,('Exact KL' if m=='kl' else m.title()),9.7)
            if m==d.delta.mean().idxmin():box(x,yy-12,187,16)
            for offset,val in [(58,f'{d.delta.mean()[m]:.4f}'),(116,f'{d.delta.std()[m]:.4f}'),(180,f'{100*d.accuracy.mean()[m]:.2f}')]:txt(x+offset,yy,val,9.5,'R',ink,True)
    box(48,y+155,516,.6,muted)
para(700,'Exact training KL had the lowest mean loss in all four new comparisons. Its advantage over Fisher on breast cancer was under 0.002 nats at either budget. On shuffled layouts it led in 8 of 12 comparisons. These are exploratory rankings.',9.8)
c.showPage()
start(3,'How the comparison was run')
sub(126,'Data and partitioning')
y=para(148,'The scikit-learn loaders supplied wine (178 observations, 13 features, 3 classes), Wisconsin diagnostic breast cancer (569, 30, 2) and digits (1,797, 64, 10). Stratified splits reserved 20% for test and one quarter of the rest for validation. Seeds were 147–156 and seed + 500 respectively. All features were centered on training means. Tabular columns used training standard deviations, digits a divisor of 16.',10)
y=para(y+8,'Fit one L2 logistic model per split (C = 1, L-BFGS). Center multiclass weights and intercepts over classes. Store one binary log-odds vector and score symmetric logits ±z/2. Reindex columns and weights together using native order or fixed NumPy shuffles 21–23 for tabular data. Append zeros to 16 or 32 features. Digits retains its row-major pixel addresses.',10)
sub(y+14,'Storage and candidate generation')
y=para(y+36,'Permute every binary address axis, keeping output last. This gives 24, 120 and 720 orders respectively. Apply successive left-to-right truncated SVDs without refitting. Tabular cap 1 uses all ranks one. Cap 2 permits two on the first two bonds only. Digits uses uniform caps 4 and 6. Total stored scalars including unchanged biases are 14 or 24 versus 42 for wine, 12 or 22 versus 31 for breast cancer, and 198 or 354 versus 650 for digits.',10)
y=para(y+6,'Both wine schedules force a rank-one feature-to-class matrix, limiting the three-class model to one shared projection. This is a plausible reason for poor accuracy. We reconstructed dense arrays for scoring and measured no inference speedup.',10)
sub(y+14,'Selection and interpretation')
y=para(y+36,'Entropy sums Shannon entropies of normalized squared singular values across cuts of training class means. Weight uses relative squared error on real rows. Activation averages squared centered logit displacement. Fisher averages half its class variance under dense probabilities. Exact KL averages dense-to-compressed predictive divergence. These last three use training inputs. Validation minimizes labeled validation loss. Ties within 1e−10 favor the first lexicographic order. Choices were saved before test scoring. Uniform averages all orders.',10)
y=para(y+7,'Splits overlap and layouts reuse examples. A decisive follow-up would fix a rank-two output bond on larger multiclass datasets, match storage across orders and test KL versus Fisher on fresh corpora with both loss and accuracy endpoints.',10)
print('end',y)
txt(48,654,'Primary sources  /  click titles',10,'B',accent)
for yy,s1,url in [(674,'Novikov et al. (2015). Tensorizing Neural Networks. NeurIPS. TT weights.','https://proceedings.neurips.cc/paper_files/paper/2015/hash/6855456e2fe46a9d49d3d3af4f57443d-Abstract.html'),(690,'Hsu et al. (2022). Language model compression with weighted low-rank factorization. Fisher SVD.','https://arxiv.org/abs/2207.00112')]:
    txt(48,yy,s1,9,'R',accent); c.linkURL(url,(48,792-yy-3,558,792-yy+10))
para(710,'Here Fisher scores fixed candidates. AI disclosure — OpenAI Codex designed and executed this pilot, checked outputs and drafted the report. Human verification is not asserted.',9)
c.save()
