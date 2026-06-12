# Cloud Resource Allocation MDP — RL Algorithm Comparison

A minimal, fully-working implementation comparing **Value Iteration**,
**Policy Iteration**, **Q-Learning**, and **SARSA** on a small,
hand-designed MDP that models a cloud resource allocation problem.

## Files

| File | Purpose |
|---|---|
| `environment.py` | Defines the MDP: states, actions, transition model, reward function, and a `step()` simulator |
| `model_based.py` | Value Iteration & Policy Iteration (need full transition model) |
| `model_free.py` | Q-Learning & SARSA (learn from simulated experience, epsilon-greedy) |
| `evaluate.py` | Runs any policy on a common test set and computes performance metrics |
| `main.py` | Runs everything, prints comparison tables, generates plots |

## How to run

```bash
pip install numpy matplotlib
python3 main.py
```

This will:
1. Run VI and PI (model-based) — these compute the *exact* optimal policy
2. Run Q-Learning and SARSA (model-free) for 20,000 episodes each, with epsilon-greedy exploration
3. Print a side-by-side table of the policy (action chosen) for every state, for all 4 algorithms
4. Print a side-by-side table of the value function V(s) for all 4 algorithms
5. Evaluate all 4 resulting policies (plus two naive baselines) on 1,000 common test episodes
6. Save 3 plots:
   - `convergence_vi_pi.png` — how fast VI/PI converge
   - `learning_curves_ql_sarsa.png` — reward per episode over training
   - `performance_comparison.png` — final performance bar charts

## The MDP

**State** = `(load0, load1, task_size)`
- `load0`, `load1` ∈ {0, 1, 2} — load level of Node 0 / Node 1 (Low / Medium / High, where 2 = capacity)
- `task_size` ∈ {0, 1} — size of the task currently waiting to be scheduled (0 = Small, 1 = Large)
- Total: 3 × 3 × 2 = **18 states**

**Action** ∈ {0, 1} — assign the waiting task to Node 0 or Node 1 (**2 actions**)

**Transition dynamics** (each step):
1. The chosen node's load increases by 1 (Small task) or 2 (Large task).
   - If this exceeds the max load (2), it's an **overload** — load is capped at 2 and a penalty is applied.
2. Independently, each node's load decreases by 1 with probability 0.4 (a running task finished).
3. A new task arrives: Small with probability 0.7, Large with probability 0.3.

**Reward**:
```
reward = -(load of chosen node AFTER adding the task, BEFORE capping)
if overload occurred:
    reward -= 5
```
This encourages the agent to pick the node that ends up *least* loaded, and heavily
penalizes choices that would overload a node.

## Key results from the included run (`run_output.log`)

- **VI and PI converge to identical policies and value functions** (100% agreement) — a good correctness check, since both compute the true optimum for this MDP.
- **Q-Learning and SARSA converge close to the VI/PI optimum** (~78% of states match exactly; remaining differences are mostly in low-impact states where multiple actions have nearly equal value).
- **Q-Learning and SARSA behave very similarly here** — there's no steep "cliff" in this MDP (unlike the classic Cliff Walking example), so the on-policy vs off-policy distinction has only a mild effect.
- All four RL-based policies massively outperform naive baselines ("always assign to Node 0" / "always assign to Node 1"), roughly **halving the overload rate** (34% vs 71%) and improving average reward per step from about -6.4 to about -4.0.

## Extending this project

To make the MDP bigger/more realistic (while keeping it tabular):
- Add a 3rd node: state space becomes 3×3×3×2 = 54 states, 3 actions
- Add more load levels (e.g., 4 levels instead of 3): 4×4×2 = 32 states for 2 nodes
- Add a queue-length variable to the state
- Make task sizes have more categories (Small/Medium/Large)

Just update the constants and logic at the top of `environment.py` — `get_transitions()`
and `step()` are written generically enough to extend with care, though for larger
state spaces you may need to optimize the `get_transitions()` enumeration loop.

To compare hyperparameters:
- Try different `alpha` (learning rate) values for Q-Learning/SARSA
- Try different epsilon decay schedules (`eps_start`, `eps_end`, `decay_fraction`)
- Try different `gamma` (discount factor) values — note VI/PI need re-running too since
  the optimal policy itself can change with gamma
