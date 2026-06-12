"""
main.py
================
Runs all four algorithms on the cloud resource allocation MDP:
    1. Value Iteration   (model-based)
    2. Policy Iteration  (model-based)
    3. Q-Learning        (model-free, off-policy, epsilon-greedy)
    4. SARSA             (model-free, on-policy, epsilon-greedy)

Then:
    - Prints the learned policy for each algorithm side-by-side
    - Evaluates all policies on a common test set (fair comparison)
    - Plots convergence curves (VI/PI) and learning curves (Q/SARSA)
    - Plots a bar chart comparing final performance
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")  # no display needed, just save to file
import matplotlib.pyplot as plt

from environment import N_STATES, index_to_state
from model_based import value_iteration, policy_iteration
from model_free import q_learning, sarsa, policy_from_Q, values_from_Q
from evaluate import compare_policies, policies_agreement_table


GAMMA = 0.95
N_EPISODES = 20000
EPISODE_LENGTH = 50


def main():
    print("#" * 70)
    print("# CLOUD RESOURCE ALLOCATION MDP -- ALGORITHM COMPARISON")
    print("#" * 70)
    print(f"\nNumber of states  : {N_STATES}")
    print(f"Number of actions : 2  (assign incoming task to Node 0 or Node 1)")
    print(f"Discount factor   : {GAMMA}")

    # ------------------------------------------------------------
    # 1. VALUE ITERATION
    # ------------------------------------------------------------
    print("\n" + "=" * 70)
    print("1. VALUE ITERATION")
    print("=" * 70)
    V_vi, policy_vi, hist_vi = value_iteration(gamma=GAMMA)

    # ------------------------------------------------------------
    # 2. POLICY ITERATION
    # ------------------------------------------------------------
    print("\n" + "=" * 70)
    print("2. POLICY ITERATION")
    print("=" * 70)
    V_pi, policy_pi, hist_pi = policy_iteration(gamma=GAMMA)

    # ------------------------------------------------------------
    # 3. Q-LEARNING
    # ------------------------------------------------------------
    print("\n" + "=" * 70)
    print("3. Q-LEARNING (epsilon-greedy)")
    print("=" * 70)
    Q_ql, hist_ql = q_learning(n_episodes=N_EPISODES, episode_length=EPISODE_LENGTH,
                                gamma=GAMMA, seed=0)
    policy_ql = policy_from_Q(Q_ql)
    V_ql = values_from_Q(Q_ql)

    # ------------------------------------------------------------
    # 4. SARSA
    # ------------------------------------------------------------
    print("\n" + "=" * 70)
    print("4. SARSA (epsilon-greedy)")
    print("=" * 70)
    Q_sarsa, hist_sarsa = sarsa(n_episodes=N_EPISODES, episode_length=EPISODE_LENGTH,
                                 gamma=GAMMA, seed=0)
    policy_sarsa = policy_from_Q(Q_sarsa)
    V_sarsa = values_from_Q(Q_sarsa)

    # ------------------------------------------------------------
    # SIDE-BY-SIDE POLICY TABLE
    # ------------------------------------------------------------
    print("\n" + "=" * 70)
    print("POLICY COMPARISON (action chosen per state)")
    print("=" * 70)
    policy_dict = {
        "VI": policy_vi,
        "PI": policy_pi,
        "Q-Learning": policy_ql,
        "SARSA": policy_sarsa,
    }
    policies_agreement_table(policy_dict)

    # Agreement statistics
    print("\nPairwise agreement (fraction of states where actions match):")
    names = list(policy_dict.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            n1, n2 = names[i], names[j]
            agree = np.mean(policy_dict[n1] == policy_dict[n2])
            print(f"  {n1:12s} vs {n2:12s}: {agree * 100:.1f}%")

    # ------------------------------------------------------------
    # SIDE-BY-SIDE VALUE TABLE
    # ------------------------------------------------------------
    print("\n" + "=" * 70)
    print("VALUE FUNCTION COMPARISON  V(s)")
    print("=" * 70)
    header = "State".ljust(14) + "".join(n.ljust(14) for n in names)
    print(header)
    print("-" * len(header))
    value_dict = {"VI": V_vi, "PI": V_pi, "Q-Learning": V_ql, "SARSA": V_sarsa}
    for s_idx in range(N_STATES):
        s = index_to_state(s_idx)
        row = str(s).ljust(14)
        for n in names:
            row += f"{value_dict[n][s_idx]:7.2f}".ljust(14)
        print(row)

    # ------------------------------------------------------------
    # EVALUATE ALL POLICIES ON A COMMON TEST SET
    # ------------------------------------------------------------
    print("\n" + "=" * 70)
    print("EVALUATION ON COMMON TEST SET (1000 episodes, same env seed)")
    print("=" * 70)
    results = compare_policies(policy_dict, n_episodes=1000,
                                 episode_length=EPISODE_LENGTH, seed=123)

    # Also evaluate naive baselines for context
    print("\n--- Baselines for context ---")
    always_node0 = np.zeros(N_STATES, dtype=int)
    always_node1 = np.ones(N_STATES, dtype=int)
    results["Always-Node0"] = compare_policies(
        {"Always-Node0": always_node0}, n_episodes=1000,
        episode_length=EPISODE_LENGTH, seed=123)["Always-Node0"]
    results["Always-Node1"] = compare_policies(
        {"Always-Node1": always_node1}, n_episodes=1000,
        episode_length=EPISODE_LENGTH, seed=123)["Always-Node1"]

    # ------------------------------------------------------------
    # PLOTS
    # ------------------------------------------------------------
    make_plots(hist_vi, hist_pi, hist_ql, hist_sarsa, results)

    print("\nDone. Plots saved to:")
    print("  - convergence_vi_pi.png")
    print("  - learning_curves_ql_sarsa.png")
    print("  - performance_comparison.png")


def make_plots(hist_vi, hist_pi, hist_ql, hist_sarsa, results):
    # --- Plot 1: VI / PI convergence ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(hist_vi)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Max |V_new - V_old|  (log scale)")
    axes[0].set_title("Value Iteration: Convergence")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(hist_pi, marker="o")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Number of states where action changed")
    axes[1].set_title("Policy Iteration: Convergence")
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xticks(range(len(hist_pi)))

    plt.tight_layout()
    plt.savefig("convergence_vi_pi.png", dpi=120)
    plt.close()

    # --- Plot 2: Q-Learning / SARSA learning curves ---
    fig, ax = plt.subplots(figsize=(9, 5))

    window = 200
    ql_smooth = moving_average(hist_ql, window)
    sarsa_smooth = moving_average(hist_sarsa, window)

    ax.plot(ql_smooth, label="Q-Learning", alpha=0.9)
    ax.plot(sarsa_smooth, label="SARSA", alpha=0.9)
    ax.set_xlabel("Episode")
    ax.set_ylabel(f"Total reward per episode\n(moving avg, window={window})")
    ax.set_title("Learning Curves: Q-Learning vs SARSA")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("learning_curves_ql_sarsa.png", dpi=120)
    plt.close()

    # --- Plot 3: Final performance comparison (bar charts) ---
    names = ["VI", "PI", "Q-Learning", "SARSA", "Always-Node0", "Always-Node1"]
    avg_rewards = [results[n]["avg_step_reward"] for n in names]
    overload_rates = [results[n]["overload_rate"] * 100 for n in names]
    imbalances = [results[n]["avg_load_imbalance"] for n in names]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974", "#64B5CD"]

    axes[0].bar(names, avg_rewards, color=colors)
    axes[0].set_ylabel("Avg reward per step")
    axes[0].set_title("Average Reward per Step\n(higher / less negative = better)")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].grid(True, alpha=0.3, axis="y")

    axes[1].bar(names, overload_rates, color=colors)
    axes[1].set_ylabel("Overload rate (%)")
    axes[1].set_title("Node Overload Rate\n(lower = better)")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].grid(True, alpha=0.3, axis="y")

    axes[2].bar(names, imbalances, color=colors)
    axes[2].set_ylabel("Avg |load0 - load1|")
    axes[2].set_title("Load Imbalance\n(lower = better)")
    axes[2].tick_params(axis="x", rotation=30)
    axes[2].grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig("performance_comparison.png", dpi=120)
    plt.close()


def moving_average(data, window):
    if len(data) < window:
        return data
    return np.convolve(data, np.ones(window) / window, mode="valid")


if __name__ == "__main__":
    main()
