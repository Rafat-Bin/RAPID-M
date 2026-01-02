# dist_param_ac

A small research-oriented Python project aligned with the idea:
**“Rethinking agent–environment interfaces through distribution-parameterized decision making.”**

## Key Idea
Instead of the agent outputting a discrete action `a`, the agent outputs **distribution parameters** `u`
(e.g., logits or probabilities). The environment then samples the action:
- Agent outputs: `u ∈ R^|A|` (logits)
- Environment samples: `a ~ Categorical(softmax(u))`
- The sampled `a` is used to step the underlying MDP

This explicitly shifts the agent–environment boundary and creates a parameter-space action interface.

## Implemented Algorithms
1. **DP Actor–Critic (Distribution-Parameterized)**
   - Actor: `u = πθ(s)` (logits)
   - Critic: `Qφ(s, u)`
   - Actor update: deterministic gradient in parameter space (maximize `Qφ(s, πθ(s))` + entropy)

2. **Baseline Actor–Critic**
   - Standard categorical policy over actions
   - Critic learns `V(s)`
   - Actor update uses advantage `A = r + γV(s') - V(s)`

## Setup
```bash
pip install gymnasium torch numpy matplotlib
```

## Analysis
```bash
source dist_param_ac_env/bin/activate
./run.sh --mode train --algo dp
```