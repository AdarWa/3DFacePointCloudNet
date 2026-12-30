"""Loading PointNet++ weights, including ones saved before the network moved into the notebooks."""
import re

import torch


def load_pointnet_weights(path):
    """state_dict for the notebooks' ``PointNet2``; old layer names are translated."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt.get("model_state", ckpt)
    new = {}
    for key, value in state.items():
        m = re.match(r"SA_modules\.(\d)\.mlps\.0\.layer(\d)\.(conv|normlayer\.bn)\.(\w+)$", key)
        if m:   # each MLP layer is now three entries: conv, batch norm, ReLU
            level, layer, kind, name = int(m[1]) + 1, int(m[2]), m[3], m[4]
            key = f"sa{level}.mlp.{3 * layer + (kind != 'conv')}.{name}"
        new[key.replace("Feat_layer.0.fc.", "fc.")] = value
    return new
