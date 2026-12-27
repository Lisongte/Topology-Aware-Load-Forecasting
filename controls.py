"""不使用神经网络或残差连接，核查下游分组是否有用。"""
import numpy as np
import pandas as pd
from forecast import user_features, metrics, HISTORY
from topology import ROOT, DAY, SOURCE, read_meters


def control(out, path, seeds):
    meta, _, amps = read_meters(path)
    users = {u:amps[u] for u in meta.loc[meta.表类别=="用户表","表ID"]}
    data = np.load(out/"targets.npz")
    rails = data["rails"].tolist()
    mapping = pd.read_csv(out/"topology.csv", dtype=str).fillna("")
    mapping["lag"] = mapping.lag.astype(int)
    days = amps[rails[0]].shape[1]//DAY
    dev = days-len(data["actual"])
    truth = np.stack([amps[r] for r in rails])[...,:days*DAY].reshape(-1,days,DAY).transpose(1,0,2)
    np.testing.assert_allclose(truth[dev:],data["actual"])
    results = []
    for seed in [None,*seeds]:
        features = user_features(mapping,users,rails,seed)
        x = features[:,0,:days*DAY].reshape(-1,days,DAY).transpose(1,0,2)
        # 对每个 15 分钟位置，用前七天同一位置的七个读数预测。
        windows = np.stack([x[t-HISTORY:t] for t in range(HISTORY,days)])
        design = windows.transpose(0,2,3,1).reshape(-1,HISTORY)
        design = np.column_stack([design, np.ones(len(design))])
        target = truth[HISTORY:].ravel()
        n = (dev-HISTORY)*truth.shape[1]*DAY
        ok = np.isfinite(target[:n])
        coef = np.linalg.lstsq(design[:n][ok],target[:n][ok],rcond=None)[0]
        linear = (design[n:]@coef).reshape(truth[dev:].shape).clip(0)
        mean = windows[dev-HISTORY:].mean(1)
        for name,pred in [("linear",linear),("mean",mean)]:
            results.append((name,"users" if seed is None else "random",seed,
                            *metrics(truth[dev:],pred)))
    frame = pd.DataFrame(results,columns=["model","mode","seed","mae","rmse"])
    frame.to_csv(out/"controls.csv",index=False)
    print(frame.round(4).to_string(index=False))


if __name__ == "__main__":
    control(ROOT/"study",SOURCE,[42,43,44])
