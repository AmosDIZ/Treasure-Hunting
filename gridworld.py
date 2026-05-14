from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable
import random


Action = int
State = tuple[int, int, int]

UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
ACTIONS: tuple[Action, ...] = (UP, DOWN, LEFT, RIGHT)
ACTION_NAMES = {
    UP: "Up",
    DOWN: "Down",
    LEFT: "Left",
    RIGHT: "Right",
}


@dataclass(frozen=True)
class GridLayout:
    rows: int
    cols: int
    start: tuple[int, int]
    treasure: tuple[int, int]
    key: tuple[int, int] | None
    obstacles: frozenset[tuple[int, int]]
    traps: frozenset[tuple[int, int]]


DEFAULT_LAYOUT = GridLayout(
    rows=10,
    cols=10,
    start=(0, 0),
    treasure=(9, 9),
    key=(2, 7),
    obstacles=frozenset(
        {
            (1, 3),
            (2, 3),
            (3, 3),
            (4, 3),
            (6, 1),
            (6, 2),
            (6, 3),
            (6, 4),
            (6, 5),
            (3, 7),
            (4, 7),
            (5, 7),
        }
    ),
    traps=frozenset({(1, 8), (5, 5), (8, 3), (8, 8)}),
)


class GridWorld:
    """Small tabular RL environment for treasure hunting."""

    def __init__(
        self,
        layout: GridLayout = DEFAULT_LAYOUT,
        random_start: bool = False,
        max_steps: int = 200,
        seed: int | None = None,
    ) -> None:
        self.layout = layout
        self.random_start = random_start
        self.max_steps = max_steps
        self.rng = random.Random(seed)
        self.agent_pos = layout.start
        self.has_key = False
        self.steps = 0

    def reset(self) -> State:
        self.steps = 0
        self.has_key = False
        self.agent_pos = self._sample_start() if self.random_start else self.layout.start
        return self.state

    @property
    def state(self) -> State:
        row, col = self.agent_pos
        return row, col, int(self.has_key)

    def step(self, action: Action) -> tuple[State, float, bool]:
        self.steps += 1
        current = self.agent_pos
        candidate = self._move(current, action)

        if not self._is_valid_cell(candidate):
            reward = -1.0
            next_pos = current
        else:
            next_pos = candidate
            reward = -0.1

        self.agent_pos = next_pos

        if self.layout.key is not None and self.agent_pos == self.layout.key:
            self.has_key = True

        done = False
        if self.agent_pos in self.layout.traps:
            reward = -10.0
            done = True
        elif self.agent_pos == self.layout.treasure and self._treasure_unlocked():
            reward = 10.0
            done = True
        elif self.steps >= self.max_steps:
            done = True

        return self.state, reward, done

    def all_states(self) -> Iterable[State]:
        for row in range(self.layout.rows):
            for col in range(self.layout.cols):
                if (row, col) in self.layout.obstacles:
                    continue
                for has_key in (0, 1):
                    yield row, col, has_key

    def render_policy(self, policy: dict[State, Action]) -> str:
        symbols = {UP: "^", DOWN: "v", LEFT: "<", RIGHT: ">"}
        lines: list[str] = []
        for row in range(self.layout.rows):
            cells: list[str] = []
            for col in range(self.layout.cols):
                pos = (row, col)
                state = (row, col, 1)
                if pos == self.layout.start:
                    cells.append("S")
                elif pos == self.layout.treasure:
                    cells.append("T")
                elif pos == self.layout.key:
                    cells.append("K")
                elif pos in self.layout.obstacles:
                    cells.append("#")
                elif pos in self.layout.traps:
                    cells.append("X")
                else:
                    cells.append(symbols.get(policy.get(state), "."))
            lines.append(" ".join(cells))
        return "\n".join(lines)

    def _sample_start(self) -> tuple[int, int]:
        candidates = [
            (row, col)
            for row in range(self.layout.rows)
            for col in range(self.layout.cols)
            if self._is_valid_cell((row, col))
            and (row, col) not in self.layout.traps
            and (row, col) != self.layout.treasure
            and (row, col) != self.layout.key
        ]
        return self.rng.choice(candidates)

    def _is_valid_cell(self, pos: tuple[int, int]) -> bool:
        row, col = pos
        return (
            0 <= row < self.layout.rows
            and 0 <= col < self.layout.cols
            and pos not in self.layout.obstacles
        )

    def _treasure_unlocked(self) -> bool:
        return self.layout.key is None or self.has_key

    @staticmethod
    def _move(pos: tuple[int, int], action: Action) -> tuple[int, int]:
        row, col = pos
        if action == UP:
            return row - 1, col
        if action == DOWN:
            return row + 1, col
        if action == LEFT:
            return row, col - 1
        if action == RIGHT:
            return row, col + 1
        raise ValueError(f"Unknown action: {action}")
