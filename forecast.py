"""python forecast.py  从原始 CSV 运行两项次日预测实验。"""
import argparse
from pathlib import Path
import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")


import numpy as np
import pandas as pd
import torch
from torch import nn

from topology import ROOT, SOURCE, DAY, read_meters, prepare

HISTORY = 7
SCALE = 10.0  # 所有通道使用固定单位，不使用导轨表统计量缩放用户预测


def fill(x):
    return pd.DataFrame(x).ffill(axis=1).fillna(0).to_numpy()


def aggregate(mapping, amps, rails):
    pairs = mapping[mapping.rail != ""].copy()
    index = {r:i for i,r in enumerate(rails)}
    total = np.zeros((len(rails), 3, next(iter(amps.values())).shape[1]))
    peak = np.zeros_like(total)
    for row in pairs.itertuples():
        # 不提前使用后续记录，负时差保守地按零处理。
        delay = max(0, row.lag)
        current = fill(amps[row.user])
        for i, phase in enumerate(row.phases):
            j, p = index[row.rail], "ABC".index(phase)
            x = current[i, :current.shape[1]-delay]
            total[j,p,delay:] += x
            peak[j,p,delay:] = np.maximum(peak[j,p,delay:], x)
    return total, peak


class Forecast(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == "Transformer":
            self.project = nn.Linear(3*DAY, 48)
            self.position = nn.Parameter(torch.randn(1, HISTORY, 48)*0.02)
            self.encoder = nn.TransformerEncoderLayer(48, 4, 96, batch_first=True)
        else:
            self.encoder = getattr(nn, kind)(3*DAY, 48, batch_first=True)
        self.head = nn.Linear(48, DAY)

    def forward(self, x):
        if self.kind == "Transformer":
            h = self.encoder(self.project(x) + self.position)
        else:
            h, _ = self.encoder(x)
        return x[:, :, :DAY].mean(1) + self.head(h[:, -1])


def metrics(y, pred):
    error = pred - y
    return float(np.nanmean(abs(error))), float(np.sqrt(np.nanmean(error**2)))


def fit(kind, features, truth, stop, epochs, seed, path=None):
    torch.manual_seed(seed)
    days = truth.shape[0]
    z = features[..., :days*DAY] / SCALE
    daily = z.reshape(-1, 3, days, DAY).transpose(2,0,1,3).reshape(days,-1,3*DAY)
    windows = np.stack([daily[d-HISTORY:d].swapaxes(0,1) for d in range(HISTORY, days)])
    X = torch.tensor(windows.reshape(-1,HISTORY,3*DAY), dtype=torch.float32)
    channels = truth.shape[1]
    Y = torch.tensor((truth[HISTORY:]/SCALE).reshape(-1,DAY), dtype=torch.float32)
    ntrain = (stop-HISTORY)*channels
    model = Forecast(kind)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    best = np.inf
    for epoch in range(1, epochs+1):
        model.train()
        for idx in torch.randperm(ntrain).split(128):
            target = Y[idx]
            valid = torch.isfinite(target)
            if not valid.any():
                continue
            loss = (model(X[idx])[valid] - target[valid]).abs().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        # 验证阶段逐轮选优。重训阶段只在固定轮数结束后预测一次。
        if path is not None and epoch < epochs:
            continue
        model.eval()
        with torch.no_grad():
            pred = model(X[ntrain:]).numpy().reshape(-1,channels,DAY).clip(0)*SCALE
        if path is not None:
            torch.save({"model":model.state_dict(), "scale":SCALE,
                        "epoch":epoch,"kind":kind}, path)
            return pred
        mae, _ = metrics(truth[stop:], pred)
        if mae < best:
            best, chosen = mae, epoch
    return best, chosen


def user_features(mapping, users, rails, seed=None):
    # 同台区、同相数内打乱分配位置，保持每个导轨各相用户数不变。
    pairs = mapping[mapping.rail != ""].copy()
    if seed is not None:
        rng = np.random.default_rng(seed)
        for _, group in pairs.groupby(["zone", pairs.phases.str.len()]):
            pairs.loc[group.index, ["rail","phases"]] = rng.permutation(
                group[["rail","phases"]].to_numpy(), axis=0)
    total, peak = aggregate(pairs, users, rails)
    total, peak = (a.reshape(-1,a.shape[-1]) for a in (total,peak))
    return np.stack([total, peak, np.zeros_like(total)], axis=1)


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=SOURCE)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42,43,44])
    parser.add_argument("--out", type=Path, default=ROOT/"study")
    args = parser.parse_args()
    if not args.csv.is_file():
        parser.error("The enterprise dataset is not distributed. Supply an authorized local CSV with --csv.")
    if args.epochs < 1:
        parser.error("epochs must be positive")
    torch.set_num_threads(2)
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    meta, volts, amps = read_meters(args.csv)
    rails = sorted(meta.loc[meta.表类别 == "导轨表","表ID"])
    users = {u:amps[u] for u in meta.loc[meta.表类别 == "用户表","表ID"]}
    assert not set(rails).intersection(users)
    raw = np.stack([amps[r] for r in rails])
    days = raw.shape[-1]//DAY
    train, dev = round(days*0.8), round(days*0.9)
    assert HISTORY < train < dev < days
    maps = prepare(meta, volts, train, dev, out)
    truth = raw[..., :days*DAY].reshape(-1,days,DAY).transpose(1,0,2)
    history = fill(raw.reshape(-1,raw.shape[-1]))
    prev = history[:,:days*DAY].reshape(-1,days,DAY).transpose(1,0,2)
    test = truth[dev:]
    zones = meta.set_index("表ID").loc[rails,"zone"].to_numpy(str)
    data = dict(rails=rails, zones=zones, actual=test, yesterday=prev[dev-1:-1],
                week_mean=np.stack([prev[d-HISTORY:d].mean(0) for d in range(dev,days)]))
    np.savez_compressed(out/"targets.npz", **data)
    rail = np.stack([history, np.zeros_like(history), np.zeros_like(history)], axis=1)
    stages = []
    for end in (train,dev):
        x = user_features(maps[end], users, rails)
        stages.append(dict(rail=rail, users=x, fusion=np.stack([history,x[:,0],x[:,1]],axis=1)))
    rows = []
    for seed in args.seeds:
        for stage, end in zip(stages,(train,dev)):
            stage["random"] = user_features(maps[end], users, rails, seed)
        predictions = {}
        for kind in ("LSTM","GRU","Transformer"):
            for mode in ("users","random","rail","fusion"):
                name = kind+"_"+mode
                val, epoch = fit(kind, stages[0][mode][...,:dev*DAY], truth[:dev],
                                 train, args.epochs, seed)
                pred = fit(kind, stages[1][mode], truth, dev, epoch, seed,
                           out/f"{name}_{seed}.pt")
                assert pred.shape == test.shape and np.isfinite(pred).all()
                predictions[name] = pred
                mae, rmse = metrics(test,pred)
                rows.append((seed,kind,mode,epoch,val,mae,rmse))
                print(seed, name, epoch, round(mae,4), flush=True)
        np.savez_compressed(out/f"pred_{seed}.npz", **predictions)
        pd.DataFrame(rows,columns=["seed","model","mode","epoch","val_mae","mae","rmse"]).to_csv(
            out/"runs.csv",index=False)
    from controls import control
    control(out, args.csv, args.seeds)
    from report import summarize
    summarize(out)


if __name__ == "__main__":
    run()
