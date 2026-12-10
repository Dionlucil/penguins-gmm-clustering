import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
os.chdir(os.path.dirname(os.path.abspath(__file__))); os.makedirs("cards", exist_ok=True)
NAVY="#111b2e"; BG="#f7f8fc"; INK="#1c2942"; GREY="#5b6b87"; OR="#e2552f"; BL="#2c6fbb"; TL="#2a9d8f"; GD="#c9a227"
SRC="Data: Palmer Penguins (Horst, Hill and Gorman 2020), 342 adult penguins, Palmer Station 2007-2009"
def T(f,x,y,s,size,c=INK,w="normal",ha="left"):
    f.text(x/1080,1-y/1080,s,fontsize=size*0.98,color=c,fontweight=w,ha=ha,va="center",linespacing=1.55)
def card(n,title,sub):
    f=plt.figure(figsize=(10.8,10.8),dpi=100,facecolor=BG)
    f.add_artist(Rectangle((0,1-38/1080),1,38/1080,color=NAVY,transform=f.transFigure))
    T(f,65,110,title,29,NAVY,"bold"); T(f,65,200,sub,17.5,GREY)
    T(f,65,1032,SRC,12,GREY); T(f,1015,1032,f"{n}/4",12.5,GREY,ha="right")
    return f
def save(f,name):
    f.savefig("cards/"+name+".png",dpi=100,facecolor=BG); plt.close(f)
    Image.open("cards/"+name+".png").convert("RGB").save("cards/"+name+".jpg",quality=95)
def axes(f,r):
    a=f.add_axes(r,facecolor=BG); a.spines[["top","right"]].set_visible(False); a.tick_params(labelsize=13); return a
d=pd.read_csv("data/penguins.csv"); F=["bill_length_mm","bill_depth_mm","flipper_length_mm","body_mass_g"]; d=d.dropna(subset=F)
B=pd.read_csv("results_bic.csv"); S=pd.read_csv("results_summary.csv"); Bt=pd.read_csv("results_bootstrap.csv")
vc=d.species.value_counts()

f=card(1,"Can a Gaussian mixture find penguin\nspecies without seeing the labels?","Four body measurements, species column hidden. Does BIC pick three clusters?")
for x,big,small in [(65,str(len(d)),"penguins with all\nfour measurements"),(385,"3 species",f"Adelie {vc['Adelie']}, Gentoo {vc['Gentoo']},\nChinstrap {vc['Chinstrap']}"),(735,"4 features","bill length, bill depth,\nflipper, body mass")]:
    T(f,x,330,big,34,OR,"bold"); T(f,x,415,small,16,INK)
a=axes(f,[0.12,0.2,0.82,0.31])
for s,c in [("Adelie",OR),("Chinstrap",BL),("Gentoo",TL)]:
    m=d.species==s; a.scatter(d.bill_length_mm[m],d.bill_depth_mm[m],s=14,color=c,alpha=.8,label=s)
a.set_xlabel("bill length (mm)",fontsize=13); a.set_ylabel("bill depth (mm)",fontsize=13); a.legend(frameon=False,fontsize=12)
T(f,65,975,"The labels are used only to score the clusters, never to fit them.",17.5)
save(f,"card1_question")

f=card(2,"Method and equations","Gaussian mixture fitted by expectation-maximisation, K chosen by BIC.")
def H(y,s_): T(f,65,y,s_,19.5,OR,"bold")
H(255,"Mixture density"); T(f,65,320,r"$p(x_i)=\sum_{k=1}^{K}\pi_k\,\mathcal{N}(x_i\mid\mu_k,\Sigma_k)$",23)
H(400,"E-step: responsibilities"); T(f,65,470,r"$\gamma_{ik}=\pi_k\mathcal{N}(x_i\mid\mu_k,\Sigma_k)\,/\,\sum_j\pi_j\mathcal{N}(x_i\mid\mu_j,\Sigma_j)$",21)
H(550,"M-step"); T(f,65,615,r"$\pi_k=N_k/n,\quad \mu_k=\frac{1}{N_k}\sum_i\gamma_{ik}x_i,\quad N_k=\sum_i\gamma_{ik}$",21)
H(695,"Model choice and score"); T(f,65,760,r"$\mathrm{BIC}=-2\log\hat L+p\log n$,     ARI = 1 perfect, about 0 random",21)
T(f,65,870,"Measurements standardised. K from 1 to 8 and four covariance shapes,\n10 random starts each. Compared with K-means, k = 3. 200 bootstrap\nresamples to check how stable the choice of K is.",17,INK)
save(f,"card2_equations")

f=card(3,"BIC picks four clusters, not three","Lowest BIC for each K (left) and agreement with species (right).")
a=axes(f,[0.11,0.27,0.40,0.48]); lo=B.groupby("k").bic.min()
a.plot(lo.index,lo.values,marker="o",color=NAVY,lw=2); kb=int(lo.idxmin()); a.scatter([kb],[lo[kb]],s=160,color=OR,zorder=5)
a.set_xlabel("number of clusters K",fontsize=13); a.set_ylabel("BIC (lower is better)",fontsize=13); a.set_xticks(range(1,9))
b=axes(f,[0.60,0.27,0.36,0.48]); lab=["GMM\nK=4 (BIC)","GMM\nK=3","K-means\nk=3"]
b.bar(lab,S.ARI,color=[GD,OR,BL]); b.set_ylim(0,1.05); b.set_ylabel("adjusted Rand index",fontsize=13)
for i,v in enumerate(S.ARI): b.text(i,v+.02,f"{v:.3f}",ha="center",fontsize=14,color=NAVY,fontweight="bold")
T(f,65,880,f"BIC chose K = 3 in only {100*(Bt.k==3).mean():.1f}% of 200 bootstrap resamples, K = 4 in {100*(Bt.k==4).mean():.0f}%.",17.5,NAVY,"bold")
T(f,65,950,"The extra cluster splits Adelie penguins, partly along sex lines.",15,GREY)
save(f,"card3_chart")

f=card(4,"Results","Told K = 3, the mixture finds the species. BIC alone does not find K.")
T(f,700,262,"ARI",16,GREY,ha="right"); T(f,1015,262,"misplaced",16,GREY,ha="right")
for y_,n_,i in [(320,"Gaussian mixture, K = 3 (tied)",1),(380,"Gaussian mixture, K = 4 (lowest BIC)",0),(440,"K-means, k = 3",2)]:
    T(f,65,y_,n_,19); T(f,700,y_,f"{S.ARI[i]:.3f}",22,NAVY,"bold","right"); T(f,1015,y_,f"{S.iloc[i,2]} of {len(d)}",22,NAVY,"bold","right")
T(f,65,560,"K-means assumes round clusters of similar size. Each species is an\nelongated, correlated cloud, which a shared covariance can follow.",18,OR,"bold")
T(f,65,710,"Limits: one study on three islands, two rows dropped for missing values,\nand the bootstrap reuses the same 342 birds. BIC rewards fit to a\nGaussian shape, so sex within species is as likely a split as species.",16,GREY)
T(f,65,900,"github.com/Dionlucil/penguins-gmm-clustering",24,NAVY,"bold")
save(f,"card4_results")
print("ok")
