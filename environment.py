"""
environment.py
================
Defines the MDP for a simplified cloud resource allocation problem.

STATE  = (load1, load2, task_size)
  - load1, load2  : load level of Node 1 / Node 2  -> {0, 1, 2}  (Low, Medium, High)
  - task_size     : size of the task waiting to be scheduled -> {0, 1} (Small, Large)

ACTION = which node receives the incoming task -> {0, 1}  (Node 1, Node 2)

TRANSITION DYNAMICS:
  1. The incoming task is assigned to the chosen node.
        - Small task  -> load increases by 1
        - Large task  -> load increases by 2
     If this pushes the load above 2 (max level), it's an OVERLOAD event:
        - The load is capped at 2 (the node can't literally exceed capacity)
        - A large penalty is given
  2. Independently, EACH node's load may decrease by 1 with probability 0.4
     (representing a running task finishing and freeing resources).
     Load cannot go below 0.
  3. A new task arrives:
        - Small (size 0) with probability 0.7
        - Large (size 1) with probability 0.3

REWARD:
  reward = -load_level(chosen node AFTER step-1 assignment, BEFORE capping)
  if overload occurred (load would exceed 2):
      reward -= 5   (big penalty, in addition to the load penalty above)

  This rewards the agent for keeping the chosen node's load low and
  heavily penalizes choices that overload a node.

This module provides:
  - State enumeration / encoding utilities
  - A full transition model  P(s'|s,a) and R(s,a)  (for Value Iteration / Policy Iteration)
  - A step() simulator function (for Q-Learning / SARSA)
"""

import itertools
import numpy as np

# ----------------------------------------------------------------------
# Basic definitions
# ----------------------------------------------------------------------
LOAD_LEVELS = [0, 1, 2]      # Low, Medium, High  (2 = max capacity)
TASK_SIZES = [0, 1]          # 0 = Small (adds 1), 1 = Large (adds 2)
TASK_SIZE_INCREMENT = {0: 1, 1: 2}

N_NODES = 2
ACTIONS = [0, 1]             # assign incoming task to Node 0 or Node 1
N_ACTIONS = len(ACTIONS)

P_TASK_COMPLETE = 0.4        # probability each node's load decreases by 1
P_LARGE_TASK = 0.3           # probability the *next* incoming task is "Large"

OVERLOAD_PENALTY = 5.0
MAX_LOAD = 2                 # capacity ceiling


# ----------------------------------------------------------------------
# State space enumeration
# ----------------------------------------------------------------------
# All states are tuples (load0, load1, task_size)
ALL_STATES = list(itertools.product(LOAD_LEVELS, LOAD_LEVELS, TASK_SIZES))
N_STATES = len(ALL_STATES)  # 3 * 3 * 2 = 18

STATE_TO_IDX = {s: i for i, s in enumerate(ALL_STATES)}
IDX_TO_STATE = {i: s for i, s in enumerate(ALL_STATES)}


def state_to_index(state):
    """Convert a (load0, load1, task_size) tuple to its integer index."""
    return STATE_TO_IDX[state]


def index_to_state(idx):
    """Convert an integer index back to a (load0, load1, task_size) tuple."""
    return IDX_TO_STATE[idx]


# ----------------------------------------------------------------------
# Reward function
# ----------------------------------------------------------------------
def compute_reward(loads, action, task_size):
    """
    Compute the reward for assigning the incoming task (of size `task_size`)
    to node `action`, given the current `loads` = (load0, load1).

    Returns:
        reward (float)
        new_load_for_chosen_node (int, capped at MAX_LOAD) -- used by the
            transition function to build the next state.
        overloaded (bool)
    """
    increment = TASK_SIZE_INCREMENT[task_size]
    raw_new_load = loads[action] + increment  # before capping

    overloaded = raw_new_load > MAX_LOAD
    capped_new_load = min(raw_new_load, MAX_LOAD)

    # Base reward: negative of the (uncapped) resulting load on chosen node
    reward = -float(raw_new_load)

    if overloaded:
        reward -= OVERLOAD_PENALTY

    return reward, capped_new_load, overloaded


# ----------------------------------------------------------------------
# Full transition model:  P(s'|s,a) and R(s,a)
#   Needed for Value Iteration & Policy Iteration (model-based methods)
# ----------------------------------------------------------------------
def get_transitions(state, action):
    """
    Given a state (load0, load1, task_size) and an action (0 or 1),
    return a list of (probability, next_state, reward) tuples covering
    ALL possible outcomes.

    The randomness comes from two independent sources:
      (a) whether each node's running task completes (prob P_TASK_COMPLETE each)
      (b) the size of the NEXT incoming task (prob P_LARGE_TASK of being large)

    There are 2 (node0 completes?) x 2 (node1 completes?) x 2 (next task size)
    = 8 possible outcomes, each with its own probability.
    """
    load0, load1, task_size = state
    loads = [load0, load1]

    # Step 1: deterministic part -- assign current task, compute reward
    reward, new_load_chosen, _ = compute_reward(loads, action, task_size)

    # New loads AFTER assignment (before completion-based decrease)
    post_assign_loads = list(loads)
    post_assign_loads[action] = new_load_chosen

    transitions = []

    # Step 2 & 3: enumerate all combinations of (node0 completes?, node1 completes?, next task size)
    for complete0 in [False, True]:
        for complete1 in [False, True]:
            for next_task in TASK_SIZES:
                # Probability of this combination
                p_complete0 = P_TASK_COMPLETE if complete0 else (1 - P_TASK_COMPLETE)
                p_complete1 = P_TASK_COMPLETE if complete1 else (1 - P_TASK_COMPLETE)
                p_next_task = P_LARGE_TASK if next_task == 1 else (1 - P_LARGE_TASK)

                prob = p_complete0 * p_complete1 * p_next_task

                # Apply completions (load decreases by 1, floor at 0)
                final_load0 = post_assign_loads[0] - (1 if complete0 else 0)
                final_load1 = post_assign_loads[1] - (1 if complete1 else 0)
                final_load0 = max(final_load0, 0)
                final_load1 = max(final_load1, 0)

                next_state = (final_load0, final_load1, next_task)

                transitions.append((prob, next_state, reward))

    return transitions


# ----------------------------------------------------------------------
# Simulator step function
#   Needed for Q-Learning & SARSA (model-free methods) -- samples ONE
#   outcome rather than returning the full distribution.
# ----------------------------------------------------------------------
def step(state, action, rng=None):
    """
    Simulate one environment step.

    Args:
        state  : (load0, load1, task_size) tuple
        action : 0 or 1 (which node receives the current task)
        rng    : numpy random Generator (optional, for reproducibility)

    Returns:
        next_state (tuple), reward (float)
    """
    if rng is None:
        rng = np.random.default_rng()

    load0, load1, task_size = state
    loads = [load0, load1]

    # Step 1: assign task, compute reward
    reward, new_load_chosen, _ = compute_reward(loads, action, task_size)

    post_assign_loads = list(loads)
    post_assign_loads[action] = new_load_chosen

    # Step 2: random task completions
    for i in range(N_NODES):
        if rng.random() < P_TASK_COMPLETE:
            post_assign_loads[i] = max(post_assign_loads[i] - 1, 0)

    # Step 3: sample next incoming task size
    next_task = 1 if rng.random() < P_LARGE_TASK else 0

    next_state = (post_assign_loads[0], post_assign_loads[1], next_task)

    return next_state, reward


def random_initial_state(rng=None):
    """Sample a random starting state (used to begin episodes)."""
    if rng is None:
        rng = np.random.default_rng()
    load0 = int(rng.integers(0, 3))
    load1 = int(rng.integers(0, 3))
    task = 1 if rng.random() < P_LARGE_TASK else 0
    return (load0, load1, task)


# ----------------------------------------------------------------------
# Sanity check / quick self-test when run directly
# ----------------------------------------------------------------------
if __name__ == "__main__":
    print(f"Number of states: {N_STATES}")
    print(f"Number of actions: {N_ACTIONS}")
    print("\nAll states:")
    for i, s in enumerate(ALL_STATES):
        print(f"  idx {i:2d} -> {s}")

    # Check that transition probabilities sum to 1 for a sample state/action
    s = (1, 0, 1)
    a = 0
    trans = get_transitions(s, a)
    total_p = sum(p for p, _, _ in trans)
    print(f"\nTransitions from state {s}, action {a}:")
    for p, ns, r in trans:
        print(f"  P={p:.4f}  next_state={ns}  reward={r:.2f}")
    print(f"Sum of probabilities = {total_p:.6f} (should be 1.0)")

    # Quick simulator test
    rng = np.random.default_rng(42)
    ns, r = step(s, a, rng)
    print(f"\nSimulator step from {s} with action {a} -> next_state={ns}, reward={r:.2f}")
