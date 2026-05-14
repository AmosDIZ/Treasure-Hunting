from __future__ import annotations

from pathlib import Path
import argparse
import csv
from statistics import mean

from agents import (
    EpisodeResult,
    evaluate_policy,
    greedy_manhattan_policy,
    q_policy,
    random_policy,
    train_q_learning,
)
from gridworld import DEFAULT_LAYOUT, GridWorld


def moving_average(values: list[float], window: int) -> list[float]:
    averaged: list[float] = []
    for idx in range(len(values)):
        start = max(0, idx - window + 1)
        averaged.append(mean(values[start : idx + 1]))
    return averaged


def save_learning_curve(history: list[EpisodeResult], output_path: Path) -> bool:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    rewards = [result.total_reward for result in history]
    successes = [1.0 if result.success else 0.0 for result in history]
    window = 100

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    axes[0].plot(moving_average(rewards, window), color="#2f6f9f")
    axes[0].set_ylabel("Average reward")
    axes[0].set_title(f"Q-learning progress ({window}-episode moving average)")
    axes[0].grid(alpha=0.25)

    axes[1].plot(moving_average(successes, window), color="#3d8b37")
    axes[1].set_ylabel("Success rate")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return True


def save_metrics(metrics: dict[str, dict[str, float]], output_path: Path) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["agent", "success_rate", "avg_steps_to_goal", "avg_reward"])
        for agent_name, values in metrics.items():
            writer.writerow(
                [
                    agent_name,
                    f"{values['success_rate']:.3f}",
                    f"{values['avg_steps_to_goal']:.2f}",
                    f"{values['avg_reward']:.3f}",
                ]
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate a Q-learning treasure hunter.")
    parser.add_argument("--episodes", type=int, default=5000)
    parser.add_argument("--eval-episodes", type=int, default=500)
    parser.add_argument("--random-start", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    def env_factory() -> GridWorld:
        return GridWorld(
            layout=DEFAULT_LAYOUT,
            random_start=args.random_start,
            max_steps=200,
            seed=args.seed,
        )

    train_env = env_factory()
    q_table, history = train_q_learning(train_env, episodes=args.episodes, seed=args.seed)

    learned_policy = q_policy(q_table, seed=args.seed)
    metrics = {
        "q_learning": evaluate_policy(env_factory, learned_policy, args.eval_episodes),
        "random": evaluate_policy(env_factory, random_policy(seed=args.seed), args.eval_episodes),
        "greedy_manhattan": evaluate_policy(
            env_factory,
            greedy_manhattan_policy(env_factory(), seed=args.seed),
            args.eval_episodes,
        ),
    }

    metrics_path = args.out_dir / "metrics.csv"
    save_metrics(metrics, metrics_path)

    curve_path = args.out_dir / "learning_curve.png"
    plotted = save_learning_curve(history, curve_path)

    policy = {state: learned_policy(state) for state in train_env.all_states()}
    policy_path = args.out_dir / "learned_policy.txt"
    policy_path.write_text(train_env.render_policy(policy), encoding="utf-8")

    print("Evaluation metrics")
    print("==================")
    for agent_name, values in metrics.items():
        print(
            f"{agent_name:16s} "
            f"success={values['success_rate']:.3f} "
            f"steps={values['avg_steps_to_goal']:.2f} "
            f"reward={values['avg_reward']:.3f}"
        )
    print()
    print(f"Saved metrics: {metrics_path}")
    print(f"Saved policy:  {policy_path}")
    if plotted:
        print(f"Saved curve:   {curve_path}")
    else:
        print("Skipped curve: matplotlib is not installed.")


if __name__ == "__main__":
    main()
