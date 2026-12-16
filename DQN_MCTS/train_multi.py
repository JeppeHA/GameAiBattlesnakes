"""Train DQN as one of four snakes; the other three use move() from main.py.

Run: python train_multi.py --steps 200000
"""
import argparse
import contextlib
import io
import json
import sys
import os
import csv
import matplotlib.pyplot as plt
from pathlib import Path

import gymnasium as gym
import hisss
import numpy as np

HERE = Path(__file__).resolve().parent  # dqn_mcts, where hisss_tools.py is
sys.path.append(str(HERE.parent))       # the root folder, where main.py is

from hisss_tools import DELTAS, MOVES, TURN_LIMIT, seed_native, advance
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

    def get_last_step(self):
        last_row = 0
        path = HERE / "results" / "dqn_multi"
        if os.path.exists(path / "training.csv"):
            with open(path / "training.csv") as f:
                data = csv.reader(f)
                for row in data:
                    last_row = row[0]
            return int(last_row)
        return 0


    def __init__(self):
        self.game, self.history, self.steps, self.results = None, [], 0, []
        self.steps = self.get_last_step()
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.close()
        seed_native(self.np_random.integers(2**31 - 1))
        self.game = hisss.BattleSnakeGame(hisss.BattleSnakeConfig(
            w=SIZE, h=SIZE, num_players=PLAYERS, min_food=1, food_spawn_chance=15,
            all_actions_legal=True))
        self.score, self.apples = 0., 0
        return prepare_observation(board(self.game, 0)), {}

    def step(self, action):
        self.steps += 1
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

        self.score += reward
        #reward, dead, ate = advance(self.game, action)
        if dead == False and self.game.player_lengths()[0] > old_length:
            self.apples += 1

        if dead or won or capped:
            turns = self.game.turns_played
            self.history.append((self.steps, self.score, self.apples, turns))
            self.results.append((won, self.game.turns_played))
        obs = (np.zeros(INPUTS, np.float32) if dead
               else prepare_observation(board(self.game, 0)))
        return obs, reward, dead or won, capped, {}

    def close(self):
        if self.game is not None:
            self.game.close()
            self.game = None
def visualize(model, history, folder, seed):
    """See how training progressed, then watch what the agent learned.

    1. In training.png each dot is a completed game, placed at the training step
       where it ended. The line averages up to 20 games to make the trend visible.
    2. In greedy.gif we play one game. Now we always choose a move with
       the highest predicted Q-value. There are no random exploration moves or
       weight updates, so this replay can look different from the training games
       and should usually perform better.
    """
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(10,3), layout="constrained")
    for col, (ax, label) in enumerate(zip(axes, ["Return","Apples","Turns"]), start=1):
        if history:
            data = np.array(history)
            w = min(20, len(data))
            ax.scatter(data[:,0], data[:,col], s=3, alpha=0.2)
            ax.plot(data[w-1:,0], np.convolve(data[:,col], np.ones(w)/w, "valid"))
        ax.set(xlabel="Training steps", ylabel=label)
    fig.suptitle("Exploratory training episodes and trailing mean (up to 20 episodes)")
    fig.savefig(folder/"training.png", dpi=130)
    plt.close(fig)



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
        model = DQN("MlpPolicy", env, seed=args.seed, device="cpu", learning_rate=0.005,
                    buffer_size=50000, learning_starts=1000, gamma=0.97,
                    train_freq=4, target_update_interval=1000,
                    exploration_fraction=0.1, exploration_final_eps=0.05,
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


    #folder = Path("results") / "dqn_multi"
    #folder.mkdir(parents=True, exist_ok=True)
    #model.save(str(folder / "data.zip"))
    path = HERE / "results" / "dqn_multi"
    print(path)
    if not os.path.exists(path / "training.csv"):
        with (path / "training.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["training_step", "episode_return", "apples", "turns"])
            writer.writerows(env.history)
            visualize(model, env.history, path, args.seed)
            return model, env.history
    else:
        with(path / "training.csv").open("a", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(env.history)
            visualize(model, env.history, path, args.seed)
            return model, env.history




if __name__ == "__main__":
    main()
