# DQN Exploration Strategies — LunarLander-v3

A comparative study of exploration strategies for Deep Q-Networks, implemented and benchmarked on the LunarLander-v3 environment from Gymnasium.

## Exploration Strategies Implemented

Seven DQN variants were built from scratch, each with a different exploration mechanism:

1. **Random exploration** — Baseline DQN with uniform random action selection.
2. **Epsilon-greedy** — With probability ε select a random action, otherwise act greedily on Q-values. Hyperparameter sensitivity analysis on ε.
3. **Epsilon-greedy with annealing** — ε decays linearly from 1.0 to a final value over 30k steps, encouraging broad exploration early and exploitation later.
4. **Boltzmann exploration** — Actions sampled from a softmax distribution over Q-values, scaled by a temperature parameter.
5. **Max-Boltzmann** — Hybrid: with probability (1−ε) act greedily, with probability ε sample via Boltzmann instead of uniformly.
6. **Boltzmann with temperature annealing** — Temperature increases linearly over training, shifting from near-greedy to more exploratory.
7. **Half-and-half** — First half of training uses epsilon-greedy with annealing, second half switches to Boltzmann exploration to test whether a trained Q-function makes Boltzmann more effective.

## Setup

- **Environment:** LunarLander-v3 (discrete action space, 8D state)
- **Architecture:** 3-layer Q-network (128 hidden units, ReLU)
- **Training:** 100k steps, experience replay (10k buffer), target network updated every 50 steps, 6 random seeds per experiment
- **Evaluation:** Mean ± std reward across seeds, exponentially smoothed learning curves

## Key Findings

All strategies were compared on a single plot with smoothed reward curves and standard deviation bands. Annealing-based methods (both ε and temperature) generally outperform their fixed-parameter counterparts by balancing early exploration with later exploitation. The half-and-half approach tests whether switching strategies mid-training can combine the best of both worlds.

## Tech Stack

Python, PyTorch, Gymnasium (Box2D)

## Files

- `dqn_exploration.ipynb` — Full implementation, training runs, hyperparameter sensitivity analysis, and comparison plots
