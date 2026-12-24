"""Distance-only replay selection and sequential clustering."""

import numpy as np
import torch


def uniform_states(model, replay_buffer, config, batch_size):
    observations = torch.as_tensor(replay_buffer["train"].get_full_observations()).cpu().float()
    indices = torch.from_numpy(np.random.default_rng(config.seed).integers(len(observations), size=config.num_states))
    return model.encode_states(observations[indices], batch_size), {"representative_indices": indices}


def high_reward_states(examples, rewards, nodes, count):
    """Select distinct replay states by task reward, excluding existing graph nodes."""
    # Use the same seeded tie-break across tasks and graph sizes.
    order = np.random.default_rng(1741).permutation(len(examples))
    order = order[np.argsort(-rewards.numpy()[order], kind="stable")]
    seen = {row.tobytes() for row in nodes.numpy()}
    observations = examples.observations.numpy()
    selected = []
    for i in order:
        key = observations[i].tobytes()
        if key not in seen:
            seen.add(key)
            selected.append(i)
            if len(selected) == count:
                return examples[selected]
    raise ValueError(f"Fewer than {count} distinct new reward observations")


def temporal_clusters(model, replay_buffer, config, batch_size):
    """Keep raw replay in RAM, encoding only blocks and the growing seed bank."""
    from .graph import graph_memory_preflight

    data = replay_buffer["train"].get_ordered_transitions()
    observations, ends = data["observations"], torch.as_tensor(data["ends"])
    indices = torch.arange(len(observations))
    evaluated = indices + config.horizon <= ends
    scores = torch.ones(len(observations), dtype=torch.float64)
    evaluated_indices = indices[evaluated]
    for start in range(0, len(evaluated_indices), batch_size):
        current = evaluated_indices[start : start + batch_size]
        source = model.encode_states(observations[current], batch_size)
        target = model.encode_states(observations[current + config.horizon], batch_size)
        scores[current] = model.step_distance(source, target) / config.horizon
        del source, target
    retained = indices[~evaluated | (scores >= config.te_threshold)]
    if not len(retained):
        raise ValueError("Temporal efficiency filtering retained no states")
    seed_states = model.encode_states(observations[retained[:1]], batch_size)
    # Accumulate in double precision to avoid drift over large replay clusters.
    representation_dtype = seed_states.representations.dtype
    sums = seed_states.representations.double()
    counts = torch.ones(1, dtype=torch.long)
    assignments = torch.zeros(len(retained), dtype=torch.long)
    # Cache distances for a block of candidates. Only a newly opened seed needs
    # another distance column; this preserves exact sequential assignments without
    # transferring/recomputing all seed features separately for every replay state.
    block_size = min(batch_size, 256)
    for start in range(1, len(retained), block_size):
        stop = min(start + block_size, len(retained))
        block = model.encode_states(observations[retained[start:stop]], batch_size)
        forward = model.pairwise_step_distances(block, seed_states, config.pair_batch_size)
        reverse = model.pairwise_step_distances(seed_states, block, config.pair_batch_size).T
        distances = (forward + reverse) / 2
        for offset in range(len(block)):
            nearest = int(distances[offset].argmin())
            if distances[offset, nearest] > config.horizon / 2:
                nearest = len(seed_states)
                graph_memory_preflight(nearest + 1, config.max_dense_bytes)
                seed = block[offset]
                seed_states = type(seed_states).concatenate([seed_states, seed])
                sums = torch.cat([sums, torch.zeros_like(seed.representations, dtype=torch.float64)], dim=1)
                counts = torch.cat([counts, torch.zeros(1, dtype=torch.long)])
                forward = model.pairwise_step_distances(block, seed, config.pair_batch_size)
                reverse = model.pairwise_step_distances(seed, block, config.pair_batch_size).T
                distances = torch.cat([distances, (forward + reverse) / 2], dim=1)
            assignments[start + offset] = nearest
        labels = assignments[start:stop]
        sums.index_add_(1, labels, block.representations.double())
        counts.index_add_(0, labels, torch.ones(len(block), dtype=torch.long))
        if start == 1 or (start - 1) % (block_size * 128) == 0:
            print(f"Temporal clustering: {stop}/{len(retained)} retained states, {len(seed_states)} clusters", flush=True)
    means = (sums / counts[None, :, None]).to(representation_dtype)
    del seed_states, sums
    centers, representatives = model.blockwise_centroids(observations[retained], assignments, means, batch_size)
    return centers, {
        "num_candidates": len(observations),
        "retained_indices": retained,
        "cluster_assignments": assignments,
        "representative_indices": retained[representatives],
        "temporal_efficiency": scores,
        "te_evaluated": evaluated,
    }
