from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable
import random

from gridworld import ACTIONS, Action, GridWorld, State


QTable = dict[State, dict[Action, float]]
Policy = Callable[[State], Action]


@dataclass
class EpisodeResult:
    total_reward: float
    steps: int
    success: bool


def make_q_table() -> QTable:
    return defaultdict(lambda: {action: 0.0 for action in ACTIONS})


def best_action(q_table: QTable, state: State, rng: random.Random) -> Action:
    values = q_table[state]
    max_value = max(values.values())
    candidates = [action for action, value in values.items() if value == max_value]
    return rng.choice(candidates)


def epsilon_greedy(q_table: QTable, state: State, epsilon: float, rng: random.Random) -> Action:
    if rng.random() < epsilon:
        return rng.choice(ACTIONS)
    return best_action(q_table, state, rng)


def train_q_learning(
    env: GridWorld,
    episodes: int = 5000,
    alpha: float = 0.1,
    gamma: float = 0.95,
    epsilon_start: float = 1.0,
    epsilon_min: float = 0.05,
    epsilon_decay: float = 0.995,
    seed: int = 7,
) -> tuple[QTable, list[EpisodeResult]]:
    rng = random.Random(seed)
    q_table = make_q_table()
    history: list[EpisodeResult] = []
    epsilon = epsilon_start

    for _ in range(episodes):
        state = env.reset()
        total_reward = 0.0
        done = False
        success = False

        while not done:
            action = epsilon_greedy(q_table, state, epsilon, rng)
            next_state, reward, done = env.step(action)

            current = q_table[state][action]
            bootstrap = 0.0 if done else max(q_table[next_state].values())
            q_table[state][action] = current + alpha * (reward + gamma * bootstrap - current)

            total_reward += reward
            state = next_state
            success = done and reward == 10.0

        history.append(EpisodeResult(total_reward, env.steps, success))
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

    return q_table, history


def q_policy(q_table: QTable, seed: int = 101) -> Policy:
    rng = random.Random(seed)
    return lambda state: best_action(q_table, state, rng)


def random_policy(seed: int = 13) -> Policy:
    rng = random.Random(seed)
    return lambda _state: rng.choice(ACTIONS)


def greedy_manhattan_policy(env: GridWorld, seed: int = 17) -> Policy:
    rng = random.Random(seed)

    def policy(state: State) -> Action:
        row, col, has_key = state
        target = env.layout.treasure
        if env.layout.key is not None and not has_key:
            target = env.layout.key

        target_row, target_col = target
        candidates: list[Action] = []
        if target_row < row:
            candidates.append(0)
        elif target_row > row:
            candidates.append(1)
        if target_col < col:
            candidates.append(2)
        elif target_col > col:
            candidates.append(3)

        return rng.choice(candidates or list(ACTIONS))

    return policy


def run_episode(env: GridWorld, policy: Policy) -> EpisodeResult:
    state = env.reset()
    total_reward = 0.0
    done = False
    success = False

    while not done:
        action = policy(state)
        state, reward, done = env.step(action)
        total_reward += reward
        success = done and reward == 10.0

    return EpisodeResult(total_reward, env.steps, success)


def evaluate_policy(env_factory: Callable[[], GridWorld], policy: Policy, episodes: int = 500) -> dict[str, float]:
    results = [run_episode(env_factory(), policy) for _ in range(episodes)]
    successes = [result for result in results if result.success]
    success_rate = sum(result.success for result in results) / episodes
    avg_steps_to_goal = (
        sum(result.steps for result in successes) / len(successes) if successes else float("inf")
    )
    avg_reward = sum(result.total_reward for result in results) / episodes

    return {
        "success_rate": success_rate,
        "avg_steps_to_goal": avg_steps_to_goal,
        "avg_reward": avg_reward,
    }
