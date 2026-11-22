# --- public-release bootstrap: repo-root on sys.path + shared paths ---
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_ROOT, PROC_DIR, WORK_ROOT, OUT_DIR, TEMP_DIR  # noqa: E402
# --- end bootstrap ---
import json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
o=sys.argv[1]; LD=[16,12,8,4,2,0]
def g(crop,proto,H,ld,group="all"):
    if crop=="cyb_maize_us":
        f=os.path.join(o,f"m4pxv2_lead_cyb_maize_us_all_{proto}_H{H}_L{ld}.json")
    else:
        f=os.path.join(o,f"m4pxv2_lead_{crop}_{group}_{proto}_H{H}_L{ld}.json")
    if not os.path.exists(f): return None
    return json.load(open(f,encoding="utf-8"))["lead_curve"][str(ld)]
S={ld:g("cyb_maize_us","split_s",22,ld) for ld in LD}
T={ld:g("cyb_maize_us","split_t",22,ld) for ld in LD}
assert all(S.values()) and all(T.values()), "CYB 数据缺失"

fig,axes=plt.subplots(1,2,figsize=(10.4,4.1),dpi=300)
ax=axes[0]
for dd,lab,col,mk,ls in ((S,"Split-S (spatial hold-out)",'#1f4e79','o','-'),(T,"Split-T (temporal hold-out)",'#c0504d','s','--')):
    ax.errorbar([ld for ld in LD],[dd[ld]["R2"] for ld in LD],yerr=[1.96*dd[ld]["R2_seed_std"] for ld in LD],
                color=col,marker=mk,ls=ls,capsize=3,lw=1.8,ms=5,label=lab,alpha=.92)
ax.set_xlabel("Lead time before harvest (weeks)"); ax.set_ylabel(r"$R^2$ (test)")
ax.set_title("(a) CY-Bench maize_US (external domain)",fontsize=10.5)
ax.invert_xaxis(); ax.set_xticks(LD); ax.grid(alpha=.28,ls=':'); ax.legend(frameon=False,fontsize=8.5,loc='lower right')
ax.text(.03,.05,"A$'$ protocol, W=13, 3 seeds, $n_{test}$=4381",transform=ax.transAxes,fontsize=7.5,va='bottom',color='#444')

ax=axes[1]
series=[("cyb_maize_us",22,"CY-Bench maize_US (external)",'#1f4e79','o','-'),
        ("brazil_soybean",15,"ACYD Brazil soybean (in-domain)",'#4f8a3d','^','-'),
        ("argentina_corn",22,"ACYD Argentina corn (in-domain)",'#b8860b','v','-')]
for crop,H,lab,col,mk,ls in series:
    xs,ms,ss=[],[],[]
    for ld in LD:
        d=g(crop,"split_s",H,ld)
        if d: xs.append(ld); ms.append(d["R2"]); ss.append(d["R2_seed_std"])
    if not xs: print("skip",crop); continue
    ax.errorbar(xs,ms,yerr=[1.96*v for v in ss],color=col,marker=mk,ls=ls,capsize=3,lw=1.7,ms=5,label=lab,alpha=.9)
    print(crop,"n_point=",len(xs),"lead16=",round(ms[0],4),"lead0=",round(ms[-1],4))
ax.set_xlabel("Lead time before harvest (weeks)"); ax.set_ylabel(r"$R^2$ (test)")
ax.set_title("(b) Cross-domain comparison (Split-S)",fontsize=10.5)
ax.invert_xaxis(); ax.set_xticks(LD); ax.grid(alpha=.28,ls=':'); ax.legend(frameon=False,fontsize=8,loc='lower right')
fig.tight_layout()
fp=os.path.join(o,"fig_cyb_lead_curve.png"); fig.savefig(fp,dpi=300,bbox_inches='tight'); print("[figure updated]",fp)
