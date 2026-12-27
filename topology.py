"""按指定时间段的电压匹配用户，保留相别和时差。"""
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data" / "meters.csv"
DAY, SHIFT = 96, 5


def read_meters(path):
    df = pd.read_csv(path, encoding="gbk", dtype={"表ID": str, "?台区ID": str})
    df.rename(columns={df.columns[0]: "zone"}, inplace=True)
    times = [c for c in df if c.startswith("t_")]
    assert times == [f"t_{i}" for i in range(len(times))]
    volts, amps = {}, {}
    for meter, rows in df.set_index("通道")[times].groupby(df["表ID"].values):
        phases = "abc" if "ub" in rows.index else "a"
        v = rows.loc[["u"+p for p in phases]].to_numpy(float)
        v[(v <= 170) | (v >= 270)] = np.nan
        volts[meter] = v
        amps[meter] = np.abs(rows.loc[["i"+p for p in phases]].to_numpy(float))
    return df[["zone", "表ID", "表类别"]].drop_duplicates(), volts, amps


def correlations(x, y):
    """每对曲线只在共同有效的时刻计算 Pearson 相关。"""
    a, b = np.isfinite(x).astype(float), np.isfinite(y).astype(float)
    x, y = np.nan_to_num(x - 220), np.nan_to_num(y - 220)
    n = a @ b.T
    sx, sy = x @ b.T, a @ y.T
    cov = n * (x @ y.T) - sx * sy
    vx = n * ((x*x) @ b.T) - sx**2
    vy = n * (a @ (y*y).T) - sy**2
    valid = (n >= 300) & (vx > 0) & (vy > 0)
    return np.divide(cov, np.sqrt(np.maximum(vx*vy, 0)),
                     out=np.full_like(n, np.nan), where=valid)


def infer(meta, volts, start, stop):
    interval = slice(start*DAY, stop*DAY)
    length = (stop-start)*DAY
    records = []
    for zone, group in meta.groupby("zone"):
        rails = sorted(group.loc[group.表类别 == "导轨表", "表ID"])
        y = np.vstack([volts[r][:, interval] for r in rails])
        for uid in group.loc[group.表类别 == "用户表", "表ID"]:
            u = volts[uid][:, interval]
            best, rail, phases, lag = -np.inf, "", "", 0
            for k in range(-SHIFT, SHIFT+1):
                # 用户 t 对应导轨 t+k
                x1 = u[:, max(0,-k):length-max(0,k)]
                y1 = y[:, max(0,k):length-max(0,-k)]
                scores = correlations(x1, y1).reshape(len(u), len(rails), 3)
                for order in permutations(range(3), len(u)):
                    s = sum(scores[i,:,p] for i,p in enumerate(order)) / len(u)
                    j = np.argmax(np.nan_to_num(s, nan=-np.inf))
                    if s[j] > best:
                        best, rail, lag = s[j], rails[j], k
                        phases = "".join("ABC"[p] for p in order)
            records.append((zone, uid, rail, phases, lag, best if rail else np.nan))
    return pd.DataFrame(records, columns=["zone","user","rail","phases","lag","corr"])


def prepare(meta, volts, train, dev, out):
    mid = (dev+1)//2
    first = infer(meta, volts, 0, mid)
    second = infer(meta, volts, mid, dev)
    check = first.merge(second, on=["zone","user"], suffixes=("_1","_2"), validate="1:1")
    valid = check.rail_1.ne("") & check.rail_2.ne("")
    check["same"] = check.rail_1.eq(check.rail_2).where(valid)
    check.to_csv(out/"stability.csv", index=False)
    print(f"拓扑分段 {mid}+{dev-mid} 天，一致 {check.same.sum()}/{valid.sum()}，缺失 {(~valid).sum()}")
    maps = {}
    for stop, name in [(train,"topology_train"), (dev,"topology")]:
        maps[stop] = infer(meta, volts, 0, stop)
        maps[stop].to_csv(out/f"{name}.csv", index=False)
        print(f"前 {stop} 天匹配 {maps[stop].rail.ne('').sum()} 户")
    return maps
