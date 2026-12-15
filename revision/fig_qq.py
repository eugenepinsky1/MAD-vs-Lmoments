import os
import sys, numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, FixedLocator, FixedFormatter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import case_studies as CS
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "savefig.dpi": 400, "savefig.bbox": "tight"})
D=os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'processed'))
dan=pd.read_csv(os.path.join(D,'danish_fire.csv'))["Loss"].to_numpy(float)
nf=pd.read_csv(os.path.join(D,'norwegian_fire.csv')); nfd=500*(nf.Loss2012/nf.Loss).to_numpy(); nfx=nf.Loss2012.to_numpy(float); dc=nfd.max(); nor=nfx[nfx>=dc]
sec=pd.read_csv(os.path.join(D,'secura_re.csv'))["size"].to_numpy(float)/1e6
R=sys.argv[2] if len(sys.argv)>2 else os.environ.get('CS_OUT','CS_OUT')  # output folder of case_studies.py
sets=[("Danish fire","cs_danish.csv",dan,1.0,1.0,"MDKK"),("Norwegian fire","cs_norwegian.csv",nor,dc,1e-3,"MNOK, 2012"),("Secura Re","cs_secura.csv",sec,1.2,1.0,"MEUR")]
cols={"Pareto I":"#4C72B0","Pareto II":"#DD8452","Pareto IV":"#55A868"}
mk={"Pareto I":"o","Pareto II":"s","Pareto IV":"^"}
tick={"Danish fire":[1,3,10,30,100,300,1000],"Norwegian fire":[3,10,30,100,300,1000,3000],"Secura Re":[1,2,5,10,20,50]}
# Methods:
# 1. Data: Danish fire losses above 1 MDKK (n=2,167); Norwegian fire losses (2012 kNOK, shown in MNOK) above the largest year-specific reporting threshold (n=3,112); Secura Re claims above the 1.2 MEUR retention (n=371).
# 2. Each family is fitted by maximum likelihood to the claims above the threshold (Pareto I scale = threshold; Pareto II located at the threshold; Pareto IV with location 0, truncated at the threshold, k from profile likelihood).
# 3. Sorted claims are plotted against the fitted per-payment quantiles at plotting positions (i - 0.5)/n.
# 4. Both axes are logarithmic; the grey line is y = x.
fig,axes=plt.subplots(1,3,figsize=(7.2,2.7))
for ax,(title,f,y,d,sc,unit) in zip(axes,sets):
    df=pd.read_csv(os.path.join(R,f)); ys=np.sort(y); n=len(ys); pp=(np.arange(1,n+1)-0.5)/n
    lo,hi=ys.min()*sc,ys.max()*sc
    for fam in ["Pareto I","Pareto II","Pareto IV"]:
        r=df[(df.family==fam)&(df.estimator=="MLE")].iloc[0]
        th={"alpha":r.alpha,"sigma":r.sigma}
        if fam=="Pareto IV": th["k"]=r.k
        q=np.asarray(CS.quant(fam,th,pp,d))*sc
        ax.plot(q,ys*sc,ls='none',marker=mk[fam],ms=2.2,mfc='none',mew=0.6,color=cols[fam],label=fam,alpha=0.85)
        hi=max(hi,q.max())
    ax.plot([lo,hi],[lo,hi],color='0.6',lw=0.8,zorder=0)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.margins(0.04)
    xl,yl=ax.get_xlim(),ax.get_ylim()
    for axis,lim in ((ax.xaxis,xl),(ax.yaxis,yl)):
        t=[v for v in tick[title] if lim[0]<=v<=lim[1]]
        axis.set_major_locator(FixedLocator(t)); axis.set_major_formatter(FixedFormatter([f"{v:g}" for v in t])); axis.set_minor_formatter(NullFormatter())
    ax.set_title(title); ax.set_xlabel(f"Fitted quantile ({unit})")
axes[0].set_ylabel("Observed claim")
axes[0].legend(loc='upper left',handletextpad=0.2,markerscale=2.5)
plt.tight_layout(w_pad=1.0)
out=sys.argv[1] if len(sys.argv)>1 else 'case_study_qq.png'
fig.savefig(out)
print("wrote", out)
plt.close(fig)
