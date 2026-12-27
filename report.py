"""从原始预测复核全部指标，按台区、拓扑覆盖和模型汇总。"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from topology import ROOT, DAY


def summarize(out):
    d = np.load(out/"targets.npz")
    y = d["actual"]
    runs = pd.read_csv(out/"runs.csv")
    seeds = runs.seed.unique()
    preds = {s:np.load(out/f"pred_{s}.npz") for s in seeds}
    topo = pd.read_csv(out/"topology.csv",dtype=str).dropna(subset=["rail"])
    slots = {(r.rail,p) for r in topo.itertuples() for p in r.phases}
    covered = np.array([(r,p) in slots for r in d["rails"] for p in "ABC"])
    zones = np.repeat(d["zones"],3)
    groups = {"all":np.ones_like(covered),"covered":covered,"empty":~covered}
    groups.update({z:zones==z for z in np.unique(zones)})
    details = []
    def record(seed,model,mode,pred):
        assert pred.shape==y.shape and np.isfinite(pred).all()
        for label,mask in groups.items():
            e = (pred-y)[:,mask]
            e = e[np.isfinite(e)]
            if len(e):
                details.append((seed,model,mode,label,mask.sum(),len(e),
                                abs(e).mean(),np.sqrt(np.mean(e**2))))
    daily = []
    for row in runs.itertuples():
        p = preds[row.seed][row.model+"_"+row.mode]
        for day,e in enumerate(p-y, start=1):
            daily.append((row.seed,row.model,row.mode,day,np.isfinite(e).sum(),np.nanmean(abs(e))))
        start = len(details)
        record(row.seed,row.model,row.mode,p)
        np.testing.assert_allclose(details[start][-2:],
                                   [row.mae,row.rmse])
    for name in ("yesterday","week_mean"):
        record(0,name,"rail",d[name])
    pd.DataFrame(daily,columns=["seed","model","mode","test_day","points","mae"]).to_csv(
        out/"daily.csv",index=False)
    frame = pd.DataFrame(details,columns=["seed","model","mode","group","channels","points","mae","rmse"])
    frame.to_csv(out/"details.csv",index=False)
    summary = frame.groupby(["group","model","mode"],sort=False).agg(
        channels=("channels","first"),points=("points","first"),MAE=("mae","mean"),
        sd=("mae","std"),RMSE=("rmse","mean")).reset_index()
    summary.to_csv(out/"summary.csv",index=False)
    overall = summary[summary.group=="all"]
    print(overall.round(4).to_string(index=False))
    # 作图使用预设的第一个种子，模型按验证误差选，通道按数据完整性选。
    model = runs[runs["mode"]=="users"].groupby("model").val_mae.mean().idxmin()
    p = preds[seeds[0]]
    j = np.argmax(np.isfinite(y[0]).sum(1)*covered)
    fig, (ax,curve) = plt.subplots(2,1,figsize=(10,7),layout="constrained")
    kinds = ["LSTM","GRU","Transformer"]
    colors = ["#cd7132","#12756c","#435a9c","#88519a"]
    for i,(mode,label) in enumerate(zip(["random","users","rail","fusion"],
                                         ["Shuffled users","Matched users","Rail only","Rail + users"])):
        rows = overall[overall["mode"]==mode].set_index("model").loc[kinds]
        bars = ax.bar(np.arange(3)+(i-1.5)*.21,rows.MAE,.20,label=label,color=colors[i],
                      yerr=rows.sd.fillna(0),capsize=3)
        ax.bar_label(bars,fmt="%.2f",padding=6)
        curve.plot(np.arange(DAY)/4,p[model+"_"+mode][0,j],color=colors[i],label=label)
    ax.set_xticks(range(3),kinds)
    ax.set_ylabel("Test MAE (A)")
    ax.set_ylim(0,ax.get_ylim()[1]*1.24)
    ax.legend(ncol=4,loc="upper center")
    ax.set_title(f"Next-day current forecast | mean across {len(seeds)} runs | error bars: SD")
    curve.plot(np.arange(DAY)/4,y[0,j],color="#172538",lw=2,label="Observed")
    curve.set_title(f"{model} | first test day | rail ...{d['rails'][j//3][-4:]} phase {'ABC'[j%3]} | seed {seeds[0]}")
    curve.set_xlabel("Hours since forecast start")
    curve.set_ylabel("Current magnitude (A)")
    curve.legend(ncol=3,fontsize=9)
    fig.savefig(out/"comparison.png",dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    summarize(ROOT/"study")
