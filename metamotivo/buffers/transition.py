# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the CC BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""In-memory sampling from a fixed offline transition dataset."""

import torch
from torch.utils._pytree import tree_leaves, tree_map


class DictBuffer:
    def __init__(self, data: dict, device="cpu"):
        self.storage = tree_map(lambda value: torch.as_tensor(value, device=device).detach().clone(), data)
        leaves = tree_leaves(self.storage)
        self._size = len(leaves[0])
        if any(len(value) != self._size for value in leaves):
            raise ValueError("Replay fields must have the same number of transitions")
        self.device = torch.device(device)

    def __len__(self):
        return self._size

    def sample(self, batch_size):
        indices = torch.randint(len(self), (batch_size,), device=self.device)
        return tree_map(lambda value: value[indices], self.storage)

    def get_ordered_transitions(self):
        return {
            "next_observations": self.storage["next"]["observation"],
            "next_physics": self.storage["next"]["physics"],
            "actions": self.storage["action"],
        }

    def get_full_observations(self):
        return self.storage["next"]["observation"]
