"""Typeset the archived run. Numerical text is fixed to this experiment."""
from pathlib import Path
import reportlab
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit
for k,f in [('V','Vera'),('B','VeraBd')]:
    fm.registerFont(TTFont(k,str(Path(reportlab.__file__).parent/'fonts'/(f+'.ttf'))))
c=Canvas('Multilayer-Sensitivity.pdf',pagesize=(612,792))
c.setAuthor('Alexander Carter')
c.setTitle('Multilayer sensitivity in low-rank compression')
ink='#122C43'; teal='#006C68'; gray='#475F71'; light='#E9F4F3'
def label(x,y,t,size=10,font='V',color=ink,right=False):
    c.setFillColor(color);c.setFont(font,size)
    assert fm.stringWidth(t,font,size)<=(x-40 if right else 572-x)
    (c.drawRightString if right else c.drawString)(x,y,t)
def rect(y,h,color):
    c.setFillColor(color);c.rect(44,y,524,h,fill=1,stroke=0)
def page(n,title):
    rect(758,4,teal)
    label(44,735,'NEURAL COMPRESSION     /     DIGITS PILOT',9,'B',teal)
    label(568,735,'18 December 2026',9,'V',gray,True)
    label(44,693,title,23,'B')
    label(44,670,'Alexander Carter    /    Independent Researcher',10,'V',gray)
    rect(47,1,gray)
    label(44,28,'MULTILAYER SENSITIVITY     /     RESEARCH NOTE',8,'B',gray)
    label(568,28,str(n)+'   /   2',9,'B',teal,True)
def para(y,s,size=10.15):
    for line in simpleSplit(s,'V',size,520):
        label(44,y,line,size)
        y-=size*1.37
    return y-9
def head(y,s):
    label(44,y,s,14,'B',teal)
    return y-21
def table(y,rows,xs):
    for i,row in enumerate(rows):
        rect(y-6,22,ink if not i else (light if i%2 else '#F6F8FA'))
        for j,(x,v) in enumerate(zip(xs,row.split('|'))):
            label(x,y,v,9.3,'B' if not i else 'V','white' if not i else ink,j>0)
        y-=22
    return y-8
page(1,'Which layer can lose rank?')
y=para(634,'Propagating each layer’s error through the network improved the ranking of output distortion in every seed average. The same score offered little guidance over weight error when the goal was to select the model with the lowest classification loss.',11.5)
y=head(y-5,'Ranking the candidates and choosing one')
y=para(y,'Each correlation compares candidates within one split and one storage budget. The table averages those correlations equally across ten seeds and two budgets. Selection uses the lowest calibration score. Regret is the selected test cross-entropy (CE) minus the best test CE available in that candidate pool, in nats per image.')
y=table(y,['Score|Logit rho|CE rho|Test CE|Regret|Accuracy','Weight error|0.776|0.625|0.2320|0.0188|96.54%','Local error|0.476|0.279|0.2337|0.0204|96.42%','Separate Jacobians|0.972|0.756|0.2327|0.0194|96.42%','Joint Jacobian|0.971|0.751|0.2325|0.0193|96.43%','Calibration CE|0.723|0.660|0.2728|0.0595|95.92%'],[53,258,326,402,476,557])
y=para(y,'The dense network averaged 0.2259 nats and 96.56% accuracy. Direct calibration CE used labels and evaluated each compressed model. Its high regret is consistent with noisy selection on 360 examples. This study cannot establish the cause.')
y=head(y-4,'How much did propagation help?')
y=para(y,'The prespecified endpoint was the joint score’s gain in Spearman correlation with held-out squared logit displacement. Both required gains were positive. After averaging budgets per seed, the gain over weight error was 0.195 (SD 0.039), and the gain over local error was 0.495 (SD 0.027).')
y=para(y,'The weight comparison depended strongly on the budget. At 40 rank units, joint and weight correlations were 0.984 and 0.950. At 48 they were 0.958 and 0.602. Among two-layer candidates alone at 48, weight error recovered to 0.873, suggesting that the mix of single and simultaneous changes mattered.')
y=para(y,'Including cross terms changed correlation by only −0.0013 on average (paired SD 0.0040). Joint minus weight regret was +0.0005 nats (SD 0.0062). Ranking the whole pool well did not settle which near-minimum candidate to deploy.')
print(y)
c.showPage()
page(2,'What the linearization misses')
y=head(635,'Design and scoring')
y=para(y,'We used the 1,797 images in scikit-learn digits. Ten stratified splits (seeds 147–156) gave 1,077 training, 360 calibration and 360 test images each. We subtracted the training pixel mean, divided by 16 and fitted a 64–64–64–10 classifier by L-BFGS with tanh hidden units. All full-pool choices were saved before test scoring.')
y=para(y,'Each hidden matrix costs 32 units when dense or r units at rank r, with 128 coefficients per unit. Output and biases add 778 fixed coefficients. At 40 and 48 units, every even rank allocation up to 32 per layer gave five variants, one exact truncated SVD and four randomized truncations. This gave 65 and 45 candidates per seed. No retraining followed.')
y=para(y,'For dense input x and hidden states h and g, the two local changes are a = x ΔW1 and b = h ΔW2. Weight and local scores sum squared matrix and preactivation errors respectively. Propagate a through both tanh derivatives and the remaining weights, and b through the second tanh slope and output weights. Center each resulting logit vector across classes to obtain p and q. Separate scoring averages ||p||² + ||q||², while joint scoring averages ||p + q||². Test distortion uses the actual centered logit change.')
y=head(y-4,'Relative error grows with the perturbation')
y=para(y,'Entries are median calibration residual norms divided by actual change norms. We scaled both matrix changes together. Central differences at step 0.00001 agreed with the joint derivative to within 5e−10 relative error.')
y=table(y,['Budget|Layers changed|10% step|Full step|Joint logit rho','40|One|6.9%|54.6%|0.941','40|Both|5.1%|43.9%|0.980','48|One|4.0%|36.2%|0.948','48|Both|3.9%|35.9%|0.958'],[53,240,335,425,557])
y=para(y,'Large residuals coexisted with strong within-group rankings. Simultaneous compression showed no extra penalty here. It also spread the rank reduction across layers. Splits share images, so seed SD describes variation on one corpus. Dense reconstruction measures no speedup.',9.6)
y=para(y,'Next, freeze these scores on independent image datasets and vary calibration size at fixed search cost. Compare paired CE regret against weight error by dataset, with separate pools for exact and randomized SVD.',9.6)
y=para(y,'Hsu et al. (ICLR 2022, arXiv:2207.00112) use Fisher-weighted SVD. Li et al. (ICLR 2021, arXiv:2102.05426) study cross-layer effects in quantization. Our exploratory comparison scores fixed low-rank candidates. OpenAI Codex designed and ran the pilot and drafted this report. Independent verification remains open.',8.5)
print(y)
c.save()
