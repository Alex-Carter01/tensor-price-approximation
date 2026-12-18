from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit
for name,font in [('R','Sans'),('B','Sans-Bold'),('S','Serif')]:
    fm.registerFont(TTFont(name,'/usr/share/fonts/truetype/dejavu/DejaVu'+font+'.ttf'))
c=Canvas('Exact-Predictive-KL.pdf',pagesize=(595,842))
c.setAuthor('Alexander Carter')
c.setTitle('Exact predictive KL for tensor-train order selection')
ink='#132C43'; teal='#006C65'; grey='#4A6274'
def line(y,t,size=10,font='R',col=ink,x=44,right=False):
    c.setFont(font,size);c.setFillColor(col)
    assert fm.stringWidth(t,font,size)<=510,t
    (c.drawRightString if right else c.drawString)(x,842-y,t)
def para(y,t,size=10,col=ink):
    for l in simpleSplit(t,'R',size,505):
        line(y,l,size,col=col)
        y+=size*1.5
    return y
def title(i,t):
    line(42,'MODEL COMPRESSION    /    DIGITS                                      18 DECEMBER 2026',9,'B',teal)
    line(87,t,23,'S')
    line(811,'Alexander Carter    /    Independent Researcher',9,col=grey)
    line(811,f'{i}   /   2',9,'B',teal,550,True)
def head(y,t):line(y,t,13,'B',teal)
def table(y,xs,rows):
    for j,row in enumerate(rows):
        c.setFillColor(ink if j==0 else ('#EAF4F3' if j%2 else '#F6F8FA'))
        c.rect(44,842-y-6,506,22,fill=1,stroke=0)
        for i,(x,t) in enumerate(zip(xs,row)):
            line(y,t,9,'B' if j==0 or i==0 else 'R','white' if j==0 else ink,x,i>0)
        y+=22
title(1,'Exact KL for tensor-train order selection')
para(118,'Alexander Carter   ·   Independent Researcher   ·   Retrospective pilot',10,grey)
para(158,'At rank cap 4, choosing the order that best preserved dense predictions cut mean test loss by 0.04758 nats per image relative to Fisher selection. Exact KL won all eight disagreements. At caps 6 and 8, the two rules usually chose the same order.',12,teal)
head(246,'How much loss did compression add?')
para(269,'Each cell gives mean test cross-entropy above the dense model, followed by mean Spearman ρ between the score and test loss across all 720 orders. Lower excess loss and higher rank correlation are better. Columns average ten matched splits.',9.7)
table(336,[53,305,424,540],[
['Selection rule','Cap 4   Δ / ρ','Cap 6   Δ / ρ','Cap 8   Δ / ρ'],
['Exact forward KL','0.69838 / .977','0.19087 / .985','0.06747 / .960'],
['Local Fisher','0.74596 / .810','0.19256 / .948','0.06745 / .947'],
['Activation distortion','0.71666 / .892','0.19255 / .941','0.07747 / .939'],
['Class-mean entropy','0.79034 / .636','0.22590 / .580','0.08050 / .624'],
['Labeled validation','0.70192 / .956','0.19197 / .970','0.07033 / .930']])
para(479,'Dense loss averaged 0.17038 nats and accuracy was 96.42%. KL selection retained 74.42%, 92.31% and 95.08% accuracy at caps 4, 6 and 8. At cap 4 the mean loss edge over validation was just 0.00353 nats, despite a larger advantage over Fisher.',9.8)
head(552,'Paired test loss differences')
table(586,[52,211,300,381,458,540],[
['KL − Fisher','Mean','Split SD','Wins','Ties','Losses'],
['Cap 4','−.047575','.048779','8','2','0'],
['Cap 6','−.001687','.007185','1','8','1'],
['Cap 8','+.000025','.003497','2','7','1']])
para(689,'Ties were identical choices. At cap 4, differences ranged from −0.14661 to zero. Both the primary negative contrast and the predicted larger gain at cap 4 held. At cap 8, better ranking still produced a marginally worse mean choice. A near tie at the optimum can matter more for selection than errors across hundreds of losing orders.')
c.showPage()
title(2,'What the scores measure')
head(129,'A fixed search over the same candidates')
para(154,'On scikit-learn digits, seeds 147–156 assign 360 stratified test images each. A second stratified split (seed + 500) leaves 1,077 training and 360 validation images. Subtract the training mean and divide by 16. Fit L2 multinomial logistic regression (C = 1), center coefficients and intercept across classes and keep the intercept fixed.')
para(225,'Reshape 64 features into six binary axes, with ten classes last. For each permutation, truncate successive left-to-right SVDs at a common bond cap. Storage including biases is 198, 354 or 558 values versus 650 dense. Freeze the first lexicographic order within 10⁻¹⁰ of each score minimum before test scoring. Round to ten decimals for rank ties.')
head(311,'Why the quadratic misses large changes')
para(336,'Let p be the dense softmax at logits z and d the centered compressed minus dense logits. Average the following quantities over training images. Exact KL uses stable log probabilities. Fisher is its second-order Taylor term. Activation uses the squared norm of d.')
line(398,'KL = log Σⱼ pⱼ exp(dⱼ) − Σⱼ pⱼ dⱼ          Fisher = ½ Var under p of d',12,'R',teal)
para(427,'Labeled loss change adds the residual (p − one-hot label) dotted with d to KL. Other rules minimize validation loss or summed cut entropies of the training class means using normalized squared singular values. At 0.001× perturbation the maximum Fisher relative error was 0.118%. At full size the mean split medians were 70.6%, 55.6% and 39.2%, yet Fisher–KL rank correlations averaged .821, .962 and .973.',9.6)
head(521,'Cost and evidence limits')
para(545,'The one-thread run took 39.3 s. Per 720 orders, mean partial times were 202 ms for TT-SVD and 95 ms for train projection, then 270 ms for KL, 130 for Fisher or 45 for activation. Validation took 87 ms including projection. Entropy took 148 ms across caps and needs only one winner compressed per cap. Dense reconstruction precludes inference speed claims.',9.5)
para(611,'The 14,400 archived cases at caps 4 and 6 matched recomputation. Cap 8 adds 7,200 cases on the same images. Earlier Fisher errors informed the hypothesis. Overlapping splits cannot establish replication. Next, freeze matched storage ratios on independent image corpora and test whether the paired KL advantage grows at the smallest budgets.',9.5)
head(689,'Prior work and provenance')
para(711,'Novikov et al. (2015, arXiv:1509.06569) tensorized weights. Hinton et al. (2015, arXiv:1503.02531) used soft targets in distillation. Hsu et al. (2022, arXiv:2207.00112) used Fisher-weighted SVD. This pilot instead scores fixed candidates without retraining.',8.9)
para(767,'OpenAI Codex adapted the earlier digits pilot, ran checks and analyses, and drafted this report. No independent human verification is implied.',8.7,grey)
c.save()
