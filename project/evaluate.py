"""Evaluate every trained model against the same baseline and log to CSV.

    python evaluate.py          play games (safe to stop and restart)
    python evaluate.py plot     make summary.csv and graphs
"""
import csv
import json
import os
import random
import sys
import traceback
from argparse import Namespace

STEPS = [100_000, 200_000, 300_000, 400_000, 500_000, 750_000, 1_000_000]
GAMMAS = [0.99, 0.995, 0.985]
LRS = [0.0003, 0.0005, 0.0001]
GAMES = 200          # per model
MAX_TURNS = 1000
OUT = "results"
GAMES_CSV = f"{OUT}/games.csv"
FIELDS = ["steps", "gamma", "lr", "game", "result", "turns", "ppo_slots",
          "actual_steps", "actual_gamma", "actual_lr", "error"]


def play(ppo, baseline):
    """One 2v2 game. Returns (result, turns, ppo_slots)."""
    import hisss
    from gamestate import GameStateBuilder

    moves = {"up": hisss.UP, "right": hisss.RIGHT,
             "down": hisss.DOWN, "left": hisss.LEFT}
    game = hisss.BattleSnakeGame(
        hisss.BattleSnakeConfig(4, 4, 11, 11, all_actions_legal=True))
    players = [ppo, ppo, baseline, baseline]
    random.shuffle(players)
    slots = "".join(str(i) for i, p in enumerate(players) if p is ppo)

    for turn in range(1, MAX_TURNS + 1):
        state = GameStateBuilder(json.loads(hisss.to_battlesnake_json(game, 1)))
        actions = tuple(moves[players[i].move(state.for_snake(i))]
                        for i in game.players_at_turn())
        game.step(actions)

        alive = [players[i] for i in range(4) if game.is_player_alive(i)]
        a, b = ppo in alive, baseline in alive
        if not (a and b):
            return ("win" if a else "loss" if b else "draw"), turn, slots
    return "timeout", MAX_TURNS, slots


def evaluate():
    from agent_based.agent import Agent as PPOAgent
    from main import BaseLineAgent

    os.makedirs(OUT, exist_ok=True)
    done = set()
    if os.path.exists(GAMES_CSV):
        with open(GAMES_CSV, newline="") as f:
            done = {(r["steps"], r["gamma"], r["lr"], r["game"])
                    for r in csv.DictReader(f) if r["result"] != "error"}
    new_file = not os.path.exists(GAMES_CSV)

    with open(GAMES_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        if new_file:
            writer.writeheader()

        for steps in STEPS:
            for gamma in GAMMAS:
                for lr in LRS:
                    path = f"./TestModels/{steps}-{gamma}-{lr}"
                    todo = [g for g in range(GAMES)
                            if (str(steps), str(gamma), str(lr), str(g)) not in done]
                    if not todo:
                        continue
                    if not os.path.exists(path):
                        print("missing", path)
                        continue

                    ppo = PPOAgent(Namespace(model=path))
                    baseline = BaseLineAgent(Namespace())
                    model = ppo.model
                    info = {
                        "steps": steps, "gamma": gamma, "lr": lr,
                        # what the saved model really used
                        "actual_steps": getattr(model, "num_timesteps", ""),
                        "actual_gamma": getattr(model, "gamma", ""),
                        "actual_lr": getattr(model, "learning_rate", ""),
                    }
                    print("evaluating", path)
                    for g in todo:
                        row = dict(info, game=g, error="")
                        try:
                            row["result"], row["turns"], row["ppo_slots"] = play(ppo, baseline)
                        except Exception as e:
                            traceback.print_exc()
                            row.update(result="error", error=repr(e))
                        writer.writerow(row)
                        f.flush()


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    df = pd.read_csv(GAMES_CSV)
    errors = (df.result == "error").sum()
    if errors:
        print(f"WARNING: {errors} games crashed, see the error column")
    df = df[df.result != "error"].copy()
    for r in ["win", "loss", "draw"]:
        df[r] = (df.result == r).astype(float)

    summary = df.groupby(["steps", "gamma", "lr"]).agg(
        games=("win", "size"), win_rate=("win", "mean"),
        loss_rate=("loss", "mean"), draw_rate=("draw", "mean"),
        mean_turns=("turns", "mean")).reset_index()
    summary.to_csv(f"{OUT}/summary.csv", index=False)

    for setting in ["gamma", "lr"]:
        for metric, column in [("win_rate", "win"), ("mean_turns", "turns")]:
            plt.figure(figsize=(8, 5))
            for value, group in df.groupby(setting):
                stats = group.groupby("steps")[column].agg(["mean", "sem"])
                plt.errorbar(stats.index, stats["mean"], yerr=1.96 * stats["sem"],
                             marker="o", capsize=3, label=f"{setting}={value}")
            plt.xlabel("training steps")
            plt.ylabel(metric)
            plt.legend()
            plt.grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig(f"{OUT}/{metric}_by_{setting}.png", dpi=150)
            plt.close()
    print("saved to", OUT)


if __name__ == "__main__":
    plot() if "plot" in sys.argv[1:] else evaluate()