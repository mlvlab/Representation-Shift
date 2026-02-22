# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------

import math
import torch



# 196 * 0.2
def token_compression(x, info, scores, layer, use  =True):
    if not info["use"] and use:
        return x

    B, T = x.shape[0], x.shape[-2]
    r = info["r"][layer] if type(info["r"]) == list else info["r"]
    r = int(T * r) if r < 1 else r
    r = max(min(r, T - info["r_protected"]), 0)

    if not r:
        return x

    if info["source"] is None:
        info["source"] = torch.eye(T, device=x.device)[None, ...].expand(B, T, T)  # (12, 197, 197)


    scores = (scores / scores.sum(dim=1, keepdim=True)).unsqueeze(-1)

    x, info["source"] = pruning(x,
                        r_prune=r,
                        r_cls=info["r_cls"],
                        scores=scores,
                        source=info["source"])
    return x

def pruning(
    x: torch.Tensor,
    r_prune            : int,
    r_cls              : int,
    scores             : torch.Tensor,
    source             : None):

    if r_cls:
        scores[:, :1] = math.inf

    b, t, d = x.shape
    idx = scores.argsort(dim=1, descending=True)
    idx_unprune, idx_prune = idx[:, :-r_prune], idx[:, -r_prune:]
    x_unprune = torch.gather(x, dim=1, index=idx_unprune.repeat(1, 1, d))
    x = x_unprune

    return x, source



