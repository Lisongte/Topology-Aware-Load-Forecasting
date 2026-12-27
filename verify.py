"""复核默认实验的分组、时间边界、标签与核心模型预测。"""
import numpy as np
import pandas as pd
import torch
from forecast import user_features, Forecast, SCALE, HISTORY
from topology import ROOT, SOURCE, DAY, read_meters

out = ROOT/"study"
torch.set_num_threads(2)
meta, _, amps = read_meters(SOURCE)
users = {u:amps[u] for u in meta.loc[meta.表类别=="用户表","表ID"]}
d = np.load(out/"targets.npz")
rails = d["rails"].tolist()
assert set(rails).isdisjoint(users)
raw = np.stack([amps[r] for r in rails])
np.testing.assert_allclose(d["actual"],raw[...,69*DAY:77*DAY].reshape(-1,8,DAY).transpose(1,0,2))
mapping = pd.read_csv(out/"topology.csv", dtype=str).fillna("")
mapping["lag"] = mapping.lag.astype(int)
assert mapping.user.is_unique and set(mapping.user)==set(users)
zones = meta.set_index("表ID").zone
for row in mapping[mapping.rail!=""].itertuples():
    assert zones[row.user]==zones[row.rail] and len(row.phases)==len(users[row.user])
x = user_features(mapping,users,rails)
start = 69*DAY
changed = {u:v.copy() for u,v in users.items()}
for values in changed.values():
    values[:,start:] = 123456
np.testing.assert_array_equal(x[...,:start], user_features(mapping,changed,rails)[...,:start])
# 不提供任何导轨电流，只加载用户输入和已保存权重，独立重建八天预测。
blocks = []
for day in range(69,77):
    window = x[...,(day-HISTORY)*DAY:day*DAY]
    blocks.append(window.reshape(-1,3,HISTORY,DAY).transpose(0,2,1,3).reshape(-1,HISTORY,3*DAY))
inputs = torch.tensor(np.concatenate(blocks)/SCALE,dtype=torch.float32)
for seed in (42,43,44):
    pred = np.load(out/f"pred_{seed}.npz")
    for kind in ("LSTM","GRU","Transformer"):
        model = Forecast(kind)
        state = torch.load(out/f"{kind}_users_{seed}.pt", map_location="cpu",weights_only=True)
        model.load_state_dict(state["model"])
        model.eval()
        with torch.no_grad():
            output = model(inputs).numpy().reshape(d["actual"].shape).clip(0)*SCALE
        np.testing.assert_allclose(output,pred[kind+"_users"], atol=1e-4)
print("通过：台区、目标、未来输入扰动、9 组纯用户预测复现")
