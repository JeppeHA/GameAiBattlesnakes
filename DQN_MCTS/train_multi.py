"""Train DQN as one of four snakes; the other three use move() from main.py.

Run: python train_multi.py --steps 200000
"""
import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import gymnasium as gym
import hisss
import numpy as np

HERE = Path(__file__).resolve().parent  # dqn_mcts, where hisss_tools.py is
sys.path.append(str(HERE.parent))       # the root folder, where main.py is

from hisss_tools import DELTAS, MOVES, TURN_LIMIT, seed_native
from main import move as rule_move

SIZE, PLAYERS, INPUTS = 11, 4, 11


def board(game, player):
    state = json.loads(hisss.to_battlesnake_json(game, player=player))
    # HISSS may omit repeated tail cells; the official API includes them.
    for snake in [state["you"], *state["board"]["snakes"]]:
        body = snake["body"]
        body += [dict(body[-1]) for _ in range(snake["length"] - len(body))]
    return state


def prepare_observation(state):
    """4 safe flags, 4 head-to-head risk flags, food dx/dy, health."""
    b, s = state["board"], state["you"]
    x, y = s["head"]["x"], s["head"]["y"]
    # The last segment moves away next turn (a stacked tail stays, as it appears twice).
    blocked = {(p["x"], p["y"]) for snake in b["snakes"] for p in snake["body"][:-1]}
    # Heads of other snakes that are at least as long as us.
    threats = [(o["head"]["x"], o["head"]["y"]) for o in b["snakes"]
               if o["id"] != s["id"] and o["length"] >= s["length"]]
    cells = [(x + dx, y + dy) for dx, dy in DELTAS]
    safe = [0 <= cx < b["width"] and 0 <= cy < b["height"] and (cx, cy) not in blocked
            for cx, cy in cells]
    risky = [any(abs(cx - hx) + abs(cy - hy) == 1 for hx, hy in threats) for cx, cy in cells]
    food = min(b["food"], key=lambda p: abs(p["x"] - x) + abs(p["y"] - y), default=s["head"])
    return np.array([*safe, *risky, (food["x"] - x) / (b["width"] - 1),
                     (food["y"] - y) / (b["height"] - 1), s["health"] / 100], dtype=np.float32)


class MultiEnv(gym.Env):
    action_space = gym.spaces.Discrete(4)
    observation_space = gym.spaces.Box(-1., 1., (INPUTS,), dtype=np.float32)

    def __init__(self):
        self.game, self.results = None, []

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.close()
        seed_native(self.np_random.integers(2**31 - 1))
        self.game = hisss.BattleSnakeGame(hisss.BattleSnakeConfig(
            w=SIZE, h=SIZE, num_players=PLAYERS, min_food=1, food_spawn_chance=15,
            all_actions_legal=True))
        return prepare_observation(board(self.game, 0)), {}

    def step(self, action):
        actions = []
        for player in self.game.players_at_turn():
            if player == 0:
                actions.append(int(action))
            else:
                with contextlib.redirect_stdout(io.StringIO()):  # hide main.py's prints
                    choice = rule_move(board(self.game, player))["move"]
                actions.append(MOVES.index(choice))

        old_length = self.game.player_lengths()[0]
        self.game.step(tuple(actions))
        dead = not self.game.is_player_alive(0)
        won = not dead and self.game.is_terminal()
        capped = not dead and not won and self.game.turns_played >= TURN_LIMIT

        if dead:
            reward = -1.0
        elif won:
            reward = 1.0
        else:
            reward = 0.3 if self.game.player_lengths()[0] > old_length else 0.01

        if dead or won or capped:
            self.results.append((won, self.game.turns_played))
        obs = (np.zeros(INPUTS, np.float32) if dead
               else prepare_observation(board(self.game, 0)))
        return obs, reward, dead or won, capped, {}

    def close(self):
        if self.game is not None:
            self.game.close()
            self.game = None


def main():
    import torch
    from stable_baselines3 import DQN

    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=200000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.set_num_threads(1)
    env = MultiEnv()
    path = HERE / "results" / "dqn_multi" / "dqn.zip"
    if path.exists():
        print("Continuing from", path)
        model = DQN.load(path, env)
    else:
        model = DQN("MlpPolicy", env, seed=args.seed, device="cpu", learning_rate=5e-4,
                    buffer_size=50000, learning_starts=1000, gamma=0.97,
                    train_freq=4, target_update_interval=1000,
                    exploration_fraction=0.3, exploration_final_eps=0.05,
                    policy_kwargs=dict(net_arch=[64, 64]))

    done_steps = 0
    while done_steps < args.steps:
        block = min(5000, args.steps - done_steps)
        model.learn(total_timesteps=block, reset_num_timesteps=False)
        done_steps += block
        recent = env.results[-100:]
        if recent:
            wins, turns = np.mean(recent, axis=0)
            print(f"{done_steps}/{args.steps} steps | last {len(recent)} games: "
                  f"win rate {wins:.0%}, turns {turns:.1f}")
        path.parent.mkdir(parents=True, exist_ok=True)
        model.save(path)
    env.close()


if __name__ == "__main__":
    main()
