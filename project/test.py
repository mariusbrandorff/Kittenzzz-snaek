from argparse import Namespace
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
import random
import subprocess
import sys
from typing import Literal

import hisss

from gamestate import GameStateBuilder
from iAgent import IAgent
from agent_based.agent import Agent as PPOAgent
from main import BaseLineAgent

script = "./main.py"

env = os.environ.copy()

@dataclass
class Model:
    steps: int
    gamma: float
    learning_rate: float
    path: str

    def __str__(self) -> str:
        return f"S{self.steps}G{self.gamma}L{self.learning_rate}"

    def __eq__(self, value: object) -> bool:
        return self.__hash__() == value.__hash__()

    def __hash__(self) -> int:
        return hash(self.path)

STEP_VALUES = [100_000, 200_000, 300_000, 400_000, 500_000, 750_000, 1_000_000]
# STEP_VALUES = [100_000, 400_000]
GAMMA_VALUES = [0.99, 0.995, 0.985]
LEARNING_RATES = [0.0003, 0.0005, 0.0001]

def train_models():

    to_train = len(STEP_VALUES) * len(GAMMA_VALUES) * len(LEARNING_RATES)
    models: list[Model] = []
    print(to_train, "models coming right up!")
    for steps in STEP_VALUES:
        for gamma in GAMMA_VALUES:
            for learning_rate in LEARNING_RATES:
                path = f"./TestModels/{steps}-{gamma}-{learning_rate}"
                model = Model(steps, gamma, learning_rate, path)
                models.append(model)
                if (not os.path.exists(path)): # Doesn't exist? Train it.
                    print(f"Steps: {steps} Gamma: {gamma} Learning: {learning_rate}")
                    env["GAMMA"] = str(gamma)
                    env["LEARNING_RATE"] = str(learning_rate)

                    result = subprocess.run(
                        [sys.executable, script, "agent", "-m", path, "train", "-s", str(steps)],
                        env=env,
                        check=True,
                        text=True,
                        capture_output=True,
                    )

                    print(result.stdout)
                    print(f"Steps: {steps} Omega: {gamma} Learning rate: {learning_rate}")
                to_train -= 1
                print(to_train, "models left to train!")
    
    return models

moves_to_actions = {
    "up": hisss.UP,
    "right": hisss.RIGHT,
    "down": hisss.DOWN,
    "left": hisss.LEFT,
}

def battle_agent(agent1: IAgent, agent2: IAgent) -> tuple[Literal[0, 1, 2], int]:
    config = hisss.BattleSnakeConfig(
        4,
        4,
        11,
        11,
        all_actions_legal=True,
    )
    game = hisss.BattleSnakeGame(config)
    players = [agent1, agent1, agent2, agent2]
    random.shuffle(players)
    steps = 0
    try:
        while not game.is_terminal():
            actions = []

            raw_state = json.loads(
                hisss.to_battlesnake_json(
                    game,
                    1,
                    # include_eliminated=True,
                )
            )

            gamestate = GameStateBuilder(
                raw_state
            )

            actions = []
            for player_i in game.players_at_turn():
                player = players[player_i]
                move = player.move(gamestate.for_snake(player_i))
                actions.append(moves_to_actions[move])

            game.step(tuple(actions))
            steps += 1

            survivors = [
                player_i
                for player_i in range(len(players))
                if game.is_player_alive(player_i)
            ]

            a_alive = any(players[i] is agent1 for i in survivors)
            b_alive = any(players[i] is agent2 for i in survivors)

            if not (a_alive and b_alive):
                return (1 if a_alive else 2 if b_alive else 0, steps)

            if len(survivors) == 0:
                return (0, steps)

    except Exception as e:
        raise e
    return (0, 0)

def pool_battle(model1: Model, agent1: IAgent, model2: Model, agent2: IAgent) -> Model | None:
    models: list[Model | None] = [None, model1, model2]
    # print(f"{model1.__str__()} VS {model2.__str__()}")

    winning_data = battle_agent(agent1, agent2)
    winner = models[winning_data[0]]

    if winner is None:
        # print("Draw")
        return None
    
    # print(winner.__str__(), "won after", winning_data[1], "steps")
    return winner

def battle_group(agents: dict[Model, IAgent], games: int = 5) -> tuple[dict[Model, int], int]:
    wins: dict[Model, int] = {}
    total_wins = 0
    futures: list[Future[Model | None]] = []
    with ThreadPoolExecutor(32) as pool:
        for i in range(games):
            for model1, agent1 in agents.items():
                for model2, agent2 in agents.items():
                    if model1 == model2:
                        continue
                    futures.append(pool.submit(pool_battle, model1, agent1, model2, agent2))

        for future in futures:
            result = future.result()
            if result == None:
                continue
            if (result not in wins): wins[result] = 0
            wins[result] += 1
            total_wins += 1
    # for model1, agent1 in agents.items():
    #     for model2, agent2 in agents.items():
    #         if model1 == model2:
    #             continue
    #         models: list[Model | None] = [None, model1, model2]
    #         print(f"{model1.__str__()} VS {model2.__str__()}")
    #         winning_data = battle_agent(agent1, agent2)
    #         winner = models[winning_data[0]]
    #         if winner is None:
    #             print("Draw")
    #             continue
    #         if winner not in wins:
    #             wins[winner] = 0
    #         wins[winner] += 1
    #         print(winner.__str__(), "won after", winning_data[1], "steps")
    return (wins, total_wins)

def battle_agents(models: list[Model]):
    agents: dict[Model, IAgent] = {}
    for model in models:
        agent = PPOAgent(Namespace(model=model.path))
        _ = agent.model # Force load model early
        agents[model] = agent

    step_winners: dict[int, Model] = {}
    for steps in STEP_VALUES:
        wins, total_wins = battle_group({a: agents[a] for a in agents if a.steps == steps})
        print(f"Total wins: {total_wins}")
        for model, model_wins in wins.items():
            print(f"{model}: {model_wins} ({(model_wins/total_wins)*100:.2f}%)")

        best = max(wins, key=lambda x: wins[x])
        step_winners[steps] = best

    print(step_winners)

    wins, total_wins = battle_group({w_model: agents[w_model] for w_model in step_winners.values()}, 25)
    print(f"Total wins: {total_wins}")
    for model, model_wins in wins.items():
        print(f"{model}: {model_wins} ({(model_wins/total_wins)*100:.2f}%)")
    


def main():
    models = train_models()
    battle_agents(models)
    print()


if __name__ == "__main__":
    main()
