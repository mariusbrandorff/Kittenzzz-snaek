from argparse import BooleanOptionalAction, Namespace, ArgumentParser, _SubParsersAction
import json
import random

from flask import Flask, request
import hisss
import numpy as np
from hisss import BattleSnakeConfig, BattleSnakeGame
from hisss.cpp.lib import CPP_LIB
import torch

from gamestate import GameStateBuilder
from blackoutGamestate import BlackoutGameState
from iAgent import IAgent
from agent_based.agent import Agent
from agent_based.constants import MOVES
from agent_based.observations import prepare_observation
from rule_based.SOISMCTS import SOISMCTSAgent
from rule_based.agent import RuleBasedAgent
from baseline.agent import BaseLineAgent


def main_agent(ns: Namespace) -> IAgent | None:
    if (ns.mode == "run"):
        print("Run agent")
        return Agent(ns)
    else:
        Agent(ns).train(ns.steps)
        return None # Just trained it

def main_rule(ns: Namespace) -> IAgent:
    if ns.version == "mcts":
        print("run MCTS")
        return RuleBasedAgent(ns)
    elif ns.version == "soismcts":
        print("run SO-ISMCTS")
        return SOISMCTSAgent(ns)
    else:
        raise ValueError(f"Unknown rule version: {ns.version}")

def run_tournament(ns: Namespace) -> None:
    if ns.games <= 0:
        raise ValueError("Number of games must be positive.")

    if ns.max_turns <= 0:
        raise ValueError("Maximum turns must be positive.")

    ppo_agent = Agent(ns)
    ppo_model = ppo_agent.model

    wins = 0
    losses = 0
    draws = 0
    timeouts = 0

    moves_to_actions = {
        "up": hisss.UP,
        "right": hisss.RIGHT,
        "down": hisss.DOWN,
        "left": hisss.LEFT,
    }

    print(f"Model: {ns.model}")
    print(f"Training timesteps: {ppo_model.num_timesteps}")
    print(f"Deterministic: {not ns.stochastic}")
    print(f"Number of games: {ns.games}")
    print(f"Seed: {ns.seed}")
    print()

    for game_number in range(ns.games):

        players = ns.players

        # Play seed twice, swapping player positions.
        game_seed = (ns.seed + game_number // players) % (2**31 - 1)

        random.seed(game_seed)
        np.random.seed(game_seed)
        torch.manual_seed(game_seed)

        ppo_player = game_number % players
        
        baseline_players = {
            player: BaseLineAgent(ns)
            for player in range(players)
            if player != ppo_player
        }

        CPP_LIB.lib.set_seed(game_seed)

        config = BattleSnakeConfig(
            num_actions=4,
            num_players=players,
            w=15 if ns.blackout else 11,
            h=15 if ns.blackout else 11,
            all_actions_legal=True,
            view_radius=5 if ns.blackout else None,
        )
        if ns.blackout:
            config.ec = hisss.restricted_standard_config().ec

        game = BattleSnakeGame(config)
        turns = 0

        try:
            while not game.is_terminal() and turns < ns.max_turns:
                actions = []

                for player in game.players_at_turn():

                    raw_state = json.loads(
                        hisss.to_battlesnake_json(
                            game,
                            player,
                            include_eliminated=True,
                        )
                    )

                    gamestate = GameStateBuilder(
                        raw_state
                    ).for_snake()

                    if player == ppo_player:
                        observation = prepare_observation(gamestate)

                        action, _ = ppo_model.predict(
                            observation,
                            deterministic=not ns.stochastic,
                        )

                        move = MOVES[int(action)]

                    else:
                        move = baseline_players[player].move_n(gamestate)

                    if move not in moves_to_actions:
                        raise ValueError(
                            f"Player {player} returned "
                            f"an invalid move: {move}"
                        )

                    actions.append(moves_to_actions[move])

                # Execute both players' moves simultaneously.
                game.step(tuple(actions))
                turns += 1

            survivors = [
                player
                for player in range(players)
                if game.is_player_alive(player)
            ]

            if survivors == [ppo_player]:
                result = "PPO win"
                wins += 1

            elif len(survivors) == 1:
                result = "Baseline win"
                losses += 1

            elif not survivors:
                result = "Draw (both eliminated)"
                draws += 1

            elif not game.is_terminal() and turns >= ns.max_turns:
                result = "Draw (turn limit)"
                timeouts += 1

            print(
                f"Game {game_number + 1}/{ns.games}: "
                f"{result} in {turns} turns "
                f"(seed={game_seed}, PPO player={ppo_player})"
            )

        finally:
            game.close()

    total_draws = draws + timeouts
    decisive_games = wins + losses

    print("\n--- Tournament results ---")
    print(f"Games:           {ns.games}")
    print(f"PPO wins:        {wins}")
    print(f"Baseline wins:   {losses}")
    print(f"Draws:           {draws}")
    print(f"Timeouts:        {timeouts}")

    print()
    print(f"PPO win rate:      {wins / ns.games:.1%}")
    print(f"Baseline win rate: {losses / ns.games:.1%}")
    print(f"Draw rate:         {total_draws / ns.games:.1%}")

    if decisive_games > 0:
        print(
            f"PPO decisive win rate: "
            f"{wins / decisive_games:.1%}"
        )

def agent_args(parser: ArgumentParser):
    parser.set_defaults(func=main_agent)

    subparser = parser.add_subparsers(title="modes", required=True)

    # Run
    run_parser = subparser.add_parser("run")
    run_parser.set_defaults(mode="run")

    run_parser.add_argument("-m", "--model", type=str, default=None)
    # Defaults
    run_parser.add_argument("-p", "--port", type=int, default=8000)
    run_parser.add_argument("-d", "--dry", action=BooleanOptionalAction, default=False)

    # Train
    train_parser = subparser.add_parser("train")
    train_parser.set_defaults(mode="train")

    train_parser.add_argument("-s", "--steps", type=int, default=20000)

def rule_args(parser: ArgumentParser):
    parser.set_defaults(func=main_rule)

    parser.add_argument("-i", "--iterations", type=int, default=64)
    parser.add_argument("-v", "--version", type=str, choices=["mcts", "soismcts"], default="mcts")

    # Defaults
    parser.add_argument("-p", "--port", type=int, default=8000)
    parser.add_argument("-d", "--dry", action=BooleanOptionalAction, default=False)

def arg_parser() -> ArgumentParser:
    parser = ArgumentParser()

    parser.add_argument("-b", "--blackout", action=BooleanOptionalAction, default=False)
    subparser = parser.add_subparsers(required=True, dest="command")
    
    agent_args(subparser.add_parser("agent"))
    rule_args(subparser.add_parser("rule"))
    
    tournament_parser = subparser.add_parser("tournament",)
    tournament_parser.set_defaults(func=run_tournament)
    tournament_parser.add_argument("--games", type=int, default=100)
    tournament_parser.add_argument("--model", type=str, default=None)
    tournament_parser.add_argument("--seed", type=int, default=1)
    tournament_parser.add_argument("--max-turns", type=int, default=500)
    tournament_parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample PPO actions instead of choosing the most likely action.",
    )
    tournament_parser.add_argument(
    "--players",
    type=int,
    choices=[2, 4],
    default=4,
)

    return parser

def build_game_state(state: dict, blackout: bool):
    if blackout:
        return BlackoutGameState(state)
    return GameStateBuilder(state).for_snake()

def main(agent: IAgent, port: int, args: Namespace):
    print(agent, port)
    print("Running")
    if (args.dry):
        agent.dry()
    else:
        print("Webserver")
        app = Flask("Battlesnake")

        @app.get("/")
        def on_info():
            return json.dumps(agent.info().to_json())

        @app.post("/start")
        def on_start():
            game_state = build_game_state(request.get_json(), args.blackout)
            agent.start(game_state)
            return "ok"

        @app.post("/move")
        def on_move():
            game_state = build_game_state(request.get_json(), args.blackout)
            return {"move": agent.move(game_state)}

        @app.post("/end")
        def on_end():
            game_state = build_game_state(request.get_json(), args.blackout)
            agent.end(game_state)
            return "ok"

        @app.after_request
        def identify_server(response):
            response.headers.set(
                "server", "battlesnake/github/starter-snake-python"
            )
            return response
    
        app.run("0.0.0.0", port)
    

if __name__ == "__main__":
    args = arg_parser().parse_args()
    if args.command == "tournament":
        args.func(args)
        raise SystemExit(0)

    agent = args.func(args) # Just believe it exists
    if agent == None:
        print("Training done!")
        exit(0)
    main(agent, args.port, args)
