"""
model_based.py
================
Implements Value Iteration (VI) and Policy Iteration (PI) for the
cloud resource allocation MDP defined in environment.py.

Both algorithms require full knowledge of the transition model
P(s'|s,a) and reward function R(s,a,s'), which we get from
environment.get_transitions().
"""

import numpy as np
from environment import (
    ALL_STATES, N_STATES, N_ACTIONS,
    state_to_index, index_to_state, get_transitions
)


def value_iteration(gamma=0.95, theta=1e-6, max_iterations=10000, verbose=True):
    """
    Value Iteration.

    Repeatedly applies the Bellman optimality update:
        V(s) <- max_a sum_s' P(s'|s,a) * (R(s,a,s') + gamma * V(s'))
    until the maximum change across all states (delta) falls below theta.

    Returns:
        V (np.array of shape [N_STATES])      -- optimal value function
        policy (np.array of shape [N_STATES]) -- optimal action per state
        history (list of float)               -- delta per iteration (for plotting convergence)
    """
    V = np.zeros(N_STATES)
    history = []

    for it in range(max_iterations):
        delta = 0.0
        new_V = np.copy(V)

        for s_idx in range(N_STATES):
            state = index_to_state(s_idx)

            action_values = np.zeros(N_ACTIONS)
            for a in range(N_ACTIONS):
                transitions = get_transitions(state, a)
                q = 0.0
                for prob, next_state, reward in transitions:
                    ns_idx = state_to_index(next_state)
                    q += prob * (reward + gamma * V[ns_idx])
                action_values[a] = q

            new_V[s_idx] = np.max(action_values)
            delta = max(delta, abs(new_V[s_idx] - V[s_idx]))

        V = new_V
        history.append(delta)

        if delta < theta:
            if verbose:
                print(f"[Value Iteration] Converged after {it + 1} iterations "
                      f"(delta={delta:.2e})")
            break
    else:
        if verbose:
            print(f"[Value Iteration] Reached max_iterations={max_iterations} "
                  f"without full convergence (delta={delta:.2e})")

    # Extract greedy policy from the converged value function
    policy = extract_policy(V, gamma)

    return V, policy, history


def extract_policy(V, gamma=0.95):
    """
    Given a value function V, extract the greedy (optimal) policy:
        pi(s) = argmax_a sum_s' P(s'|s,a) * (R(s,a,s') + gamma * V(s'))
    """
    policy = np.zeros(N_STATES, dtype=int)

    for s_idx in range(N_STATES):
        state = index_to_state(s_idx)
        action_values = np.zeros(N_ACTIONS)
        for a in range(N_ACTIONS):
            transitions = get_transitions(state, a)
            q = 0.0
            for prob, next_state, reward in transitions:
                ns_idx = state_to_index(next_state)
                q += prob * (reward + gamma * V[ns_idx])
            action_values[a] = q
        policy[s_idx] = np.argmax(action_values)

    return policy


def policy_evaluation(policy, gamma=0.95, theta=1e-6, max_iterations=10000):
    """
    Policy Evaluation: compute V^pi for a FIXED policy pi.

        V(s) <- sum_s' P(s'|s,pi(s)) * (R(s,pi(s),s') + gamma * V(s'))

    Returns:
        V (np.array of shape [N_STATES])
    """
    V = np.zeros(N_STATES)

    for _ in range(max_iterations):
        delta = 0.0
        new_V = np.copy(V)

        for s_idx in range(N_STATES):
            state = index_to_state(s_idx)
            a = policy[s_idx]

            transitions = get_transitions(state, a)
            q = 0.0
            for prob, next_state, reward in transitions:
                ns_idx = state_to_index(next_state)
                q += prob * (reward + gamma * V[ns_idx])

            new_V[s_idx] = q
            delta = max(delta, abs(new_V[s_idx] - V[s_idx]))

        V = new_V
        if delta < theta:
            break

    return V


def policy_iteration(gamma=0.95, theta=1e-6, max_iterations=1000, verbose=True):
    """
    Policy Iteration.

    Alternates between:
      1. Policy Evaluation -- compute V^pi for the current policy
      2. Policy Improvement -- update policy greedily w.r.t. V^pi

    Stops when the policy no longer changes.

    Returns:
        V (np.array of shape [N_STATES])      -- value function of final policy
        policy (np.array of shape [N_STATES]) -- optimal action per state
        history (list of int)                 -- number of states changed per iteration
    """
    # Start with an arbitrary policy (always choose action 0)
    policy = np.zeros(N_STATES, dtype=int)
    history = []

    for it in range(max_iterations):
        # --- Policy Evaluation ---
        V = policy_evaluation(policy, gamma=gamma, theta=theta)

        # --- Policy Improvement ---
        new_policy = np.zeros(N_STATES, dtype=int)
        for s_idx in range(N_STATES):
            state = index_to_state(s_idx)
            action_values = np.zeros(N_ACTIONS)
            for a in range(N_ACTIONS):
                transitions = get_transitions(state, a)
                q = 0.0
                for prob, next_state, reward in transitions:
                    ns_idx = state_to_index(next_state)
                    q += prob * (reward + gamma * V[ns_idx])
                action_values[a] = q
            new_policy[s_idx] = np.argmax(action_values)

        changed = np.sum(new_policy != policy)
        history.append(int(changed))

        if changed == 0:
            policy = new_policy
            if verbose:
                print(f"[Policy Iteration] Converged after {it + 1} iterations "
                      f"(policy stable)")
            break

        policy = new_policy
    else:
        if verbose:
            print(f"[Policy Iteration] Reached max_iterations={max_iterations} "
                  f"without full convergence")

    # Final value function for the converged policy
    V = policy_evaluation(policy, gamma=gamma, theta=theta)

    return V, policy, history


# ----------------------------------------------------------------------
# Quick self-test when run directly
# ----------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("VALUE ITERATION")
    print("=" * 60)
    V_vi, policy_vi, hist_vi = value_iteration(gamma=0.95)

    print("\nState -> Value -> Optimal Action")
    for s_idx in range(N_STATES):
        s = index_to_state(s_idx)
        print(f"  {s}  ->  V={V_vi[s_idx]:7.3f}  ->  action={policy_vi[s_idx]}")

    print("\n" + "=" * 60)
    print("POLICY ITERATION")
    print("=" * 60)
    V_pi, policy_pi, hist_pi = policy_iteration(gamma=0.95)

    print("\nState -> Value -> Optimal Action")
    for s_idx in range(N_STATES):
        s = index_to_state(s_idx)
        print(f"  {s}  ->  V={V_pi[s_idx]:7.3f}  ->  action={policy_pi[s_idx]}")

    # Check that VI and PI agree
    print("\n" + "=" * 60)
    print("CONSISTENCY CHECK")
    print("=" * 60)
    policies_match = np.array_equal(policy_vi, policy_pi)
    values_close = np.allclose(V_vi, V_pi, atol=1e-3)
    print(f"Policies match: {policies_match}")
    print(f"Values match (within 1e-3): {values_close}")
    if not policies_match:
        diff_states = np.where(policy_vi != policy_pi)[0]
        print("States where policies differ:")
        for s_idx in diff_states:
            s = index_to_state(s_idx)
            print(f"  {s}: VI={policy_vi[s_idx]}, PI={policy_pi[s_idx]}, "
                  f"V_vi={V_vi[s_idx]:.4f}, V_pi={V_pi[s_idx]:.4f}")
