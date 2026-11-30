"""Export the trained network in TensorFlow.js NHWC layout, folding batch normalization."""
import json
from pathlib import Path
import torch
here = Path(__file__).resolve().parent
checkpoint = torch.load(here.parent / "alphazero/checkpoints/latest.pt", map_location="cpu", weights_only=True)
weights = checkpoint["model"]
parts = {}
def conv(name, layer, bn):
    scale = weights[bn+".weight"] / (weights[bn+".running_var"] + 1e-5).sqrt()
    parts[name+"W"] = (weights[layer+".weight"] * scale[:,None,None,None]).permute(2,3,1,0)
    parts[name+"B"] = weights[bn+".bias"] - scale * weights[bn+".running_mean"]
conv("stem","stem.0","stem.1")
blocks = len([k for k in weights if k.endswith("conv1.weight")])
for i in range(blocks):
    for j in [1,2]:
        conv(f"b{i}_{j}",f"trunk.{i}.conv{j}",f"trunk.{i}.bn{j}")
conv("policy","policy_head.0","policy_head.1")
conv("value","value_conv.0","value_conv.1")
for i in [1,2]:
    parts[f"fc{i}W"] = weights[f"value_fc{i}.weight"].T
    parts[f"fc{i}B"] = weights[f"value_fc{i}.bias"]
layout = {"iteration": checkpoint["iteration"],"blocks":blocks,"tensors":{}}
with (here/"az-weights.bin").open("wb") as f:
    for name,t in parts.items():
        layout["tensors"][name] = [f.tell()//4,list(t.shape)]
        f.write(t.contiguous().numpy().astype("<f4").tobytes())
(here/"az-layout.json").write_text(json.dumps(layout),encoding="utf8")

