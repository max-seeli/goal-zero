# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the CC BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

from typing import Any, Callable, Dict, List, Tuple

import torch


def rollout(
    env: Any,
    agent: Any,
    num_episodes: int,
    ctx: torch.Tensor | Callable[[Any, Dict[str, Any]], torch.Tensor] | None = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    observation, info = env.reset()
    returns, lengths, infos = [0.0], [0], [[info]]

    def context_from_reset(reset_observation, reset_info):
        context = ctx(reset_observation, reset_info) if callable(ctx) else ctx
        return {} if context is None else {"z": context}

    episode_ctx = context_from_reset(observation, info)
    while True:
        input_dict = {"obs": torch.tensor(observation, device=agent.device, dtype=torch.float32)[None], **episode_ctx}
        action = agent.act(**input_dict).cpu().numpy()[0]
        observation, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        returns[-1] += reward
        lengths[-1] += 1
        infos[-1] += [info]
        if done:
            if len(returns) >= num_episodes:
                break
            observation, info = env.reset()
            episode_ctx = context_from_reset(observation, info)
            returns.append(0.0)
            lengths.append(0)
            infos.append([info])
    return {"reward": returns, "length": lengths}, infos
