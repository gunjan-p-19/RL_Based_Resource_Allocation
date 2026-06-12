"""
evaluate.py
================
Provides a common evaluation harness: given a policy (a function/array
mapping state-index -> action), run it on a fixed set of test episodes
and report performance metrics.

This lets us compare VI, PI, Q-Learning, and SARSA policies on a level
playing field (same starting states, same random seeds for environment
stochasticity).
"""

import numpy as np
from environment import (
    N_STATES, state_to_index, index_to_state, step, MAX_LOAD
)


def run_policy(policy, n_episodes=1000, episode_length=50, seed=123):
    """
    Run a fixed policy (array: state_idx -> action) for `n_episodes`
    episodes of length `episode_length`, using a fixed random seed so
    that all policies face the SAME sequence of environment outcomes
    (fair comparison).

    Returns a dict of metrics:
        - avg_total_reward       : average total reward per episode
        - avg_step_reward        : average reward per step
        - overload_rate          : fraction of steps that caused an overload
        - avg_max_load           : average of max(load0, load1) per step
        - avg_load_imbalance     : average |load0 - load1| per step
    """
    rng = np.random.default_rng(seed)

    total_rewards = []
    overload_count = 0
    total_steps = 0
    max_loads = []
    load_imbalances = []

    for ep in range(n_episodes):
        # Same initial-state sampling logic as training, but using a
        # seed shared across all policies being compared.
        load0 = int(rng.integers(0, 3))
        load1 = int(rng.integers(0, 3))
        task = 1 if rng.random() < 0.3 else 0
        state = (load0, load1, task)

        ep_reward = 0.0

        for t in range(episode_length):
            s_idx = state_to_index(state)
            a = int(policy[s_idx])

            next_state, reward = step(state, a, rng)

            # Track whether this step caused an overload.
            # An overload occurred if the reward includes the overload penalty.
            # We can detect it directly: raw_new_load > MAX_LOAD
            load0_s, load1_s, task_size = state
            loads = [load0_s, load1_s]
            increment = 1 if task_size == 0 else 2
            raw_new_load = loads[a] + increment
            if raw_new_load > MAX_LOAD:
                overload_count += 1

            max_loads.append(max(loads))
            load_imbalances.append(abs(loads[0] - loads[1]))

            ep_reward += reward
            total_steps += 1
            state = next_state

        total_rewards.append(ep_reward)

    metrics = {
        "avg_total_reward": float(np.mean(total_rewards)),
        "avg_step_reward": float(np.mean(total_rewards) / episode_length),
        "overload_rate": overload_count / total_steps,
        "avg_max_load": float(np.mean(max_loads)),
        "avg_load_imbalance": float(np.mean(load_imbalances)),
        "n_episodes": n_episodes,
        "episode_length": episode_length,
    }
    return metrics


def print_metrics(name, metrics):
    print(f"\n--- {name} ---")
    print(f"  Avg total reward / episode : {metrics['avg_total_reward']:.3f}")
    print(f"  Avg reward / step           : {metrics['avg_step_reward']:.3f}")
    print(f"  Overload rate               : {metrics['overload_rate'] * 100:.2f}%")
    print(f"  Avg max(load0,load1)        : {metrics['avg_max_load']:.3f}")
    print(f"  Avg load imbalance |L0-L1|  : {metrics['avg_load_imbalance']:.3f}")


def compare_policies(policy_dict, n_episodes=1000, episode_length=50, seed=123):
    """
    policy_dict: {name: policy_array}
    Returns: {name: metrics_dict}
    """
    results = {}
    for name, policy in policy_dict.items():
        metrics = run_policy(policy, n_episodes=n_episodes,
                              episode_length=episode_length, seed=seed)
        results[name] = metrics
        print_metrics(name, metrics)
    return results


def policies_agreement_table(policy_dict):
    """
    Print a table showing, for every state, which action each policy
    chooses -- useful for spotting where algorithms agree/disagree.
    """
    names = list(policy_dict.keys())
    header = "State".ljust(14) + "".join(name.ljust(14) for name in names)
    print(header)
    print("-" * len(header))

    for s_idx in range(N_STATES):
        s = index_to_state(s_idx)
        row = str(s).ljust(14)
        for name in names:
            row += str(int(policy_dict[name][s_idx])).ljust(14)
        print(row)


if __name__ == "__main__":
    # Minimal smoke test using a trivial "always pick node 0" policy
    trivial_policy = np.zeros(N_STATES, dtype=int)
    metrics = run_policy(trivial_policy, n_episodes=200, episode_length=50)
    print_metrics("Always-Node-0 (baseline)", metrics)
