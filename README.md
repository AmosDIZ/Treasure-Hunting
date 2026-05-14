# Learning an Efficient Treasure-Hunting Strategy in Grid World

This project trains a reinforcement-learning agent to solve a treasure-hunting task in a grid world. The agent must collect a key, avoid traps and obstacles, and reach the treasure efficiently.

The main method is **tabular Q-learning**, compared against two baselines:

- **Random policy**: chooses actions uniformly at random.
- **Greedy Manhattan policy**: moves toward the key or treasure using Manhattan distance.
- **Q-learning policy**: learns long-term action values through trial-and-error interaction.

## Project Overview

The environment is modeled as a Markov Decision Process:

- **State**: `(row, col, has_key)`
- **Actions**: `Up`, `Down`, `Left`, `Right`
- **Rewards**:
  - `+10` for reaching the treasure after collecting the key
  - `-10` for stepping into a trap
  - `-1` for an invalid move into a wall or obstacle
  - `-0.1` for each regular step

The project includes a main 10x10 experiment and an extension experiment in the notebook using a larger 20x20 grid.

## Repository Structure

```text
.
├── agents.py
├── gridworld.py
├── train.py
├── Treasure_Hunting_Q_Learning.ipynb
├── outputs/
│   ├── learned_policy.txt
│   ├── learning_curve.png
│   └── metrics.csv
├── requirements.txt
└── README.md
```

## Installation

Create a virtual environment if desired, then install the dependency:

```bash
pip install -r requirements.txt
```

The code uses only standard Python libraries plus `matplotlib` for plotting.

## Run the Python Script

```bash
python train.py
```

Useful optional arguments:

```bash
python train.py --episodes 8000 --eval-episodes 1000 --seed 11
python train.py --random-start
```

After running, results are saved in `outputs/`:

- `metrics.csv`: success rate, average steps, and average reward
- `learning_curve.png`: reward and success-rate learning curves
- `learned_policy.txt`: learned policy map

## Run the Notebook

Open and run:

```text
Treasure_Hunting_Q_Learning.ipynb
```

The notebook contains:

- environment setup
- Q-learning implementation
- baseline comparisons
- learning-curve visualization
- result discussion
- parameter tuning notes
- 20x20 extension experiment

## Example Result

One representative evaluation result:

```text
Agent              Success Rate    Avg Steps    Avg Reward
Q-learning             1.000          18.00         8.300
Random                 0.000            inf       -43.731
Greedy Manhattan       0.122          20.15      -171.689
```

These results show that Q-learning learns a reliable long-horizon strategy, while the random and greedy baselines struggle because they do not reason about key collection, traps, obstacles, and delayed rewards.

## Parameter Tuning

Important parameters include:

- `episodes`: increase this for harder maps or more stable learning.
- `alpha`: learning rate; larger values learn faster but can be noisier.
- `gamma`: discount factor; larger values help with long-term rewards.
- `epsilon_decay`: controls how quickly exploration decreases.
- `max_steps`: should be larger for bigger maps such as the 20x20 extension.

For the 20x20 extension, the notebook uses more training episodes and slower epsilon decay to handle the larger state space.

## Files

- `gridworld.py`: GridWorld environment and MDP dynamics.
- `agents.py`: Q-learning, baselines, and evaluation helpers.
- `train.py`: command-line training and evaluation script.
- `Treasure_Hunting_Q_Learning.ipynb`: full notebook version with explanation, plots, and extension experiment.
