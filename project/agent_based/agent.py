from argparse import Namespace
import json
import os
from copy import copy
from pathlib import Path
import time
from typing import Any, Literal, SupportsFloat
from PIL import Image, ImageDraw
import gymnasium as gym
from gymnasium import spaces
from hisss import BattleSnakeConfig, BattleSnakeGame
import hisss
from hisss.cpp.lib import CPP_LIB
import numpy as np
from pettingzoo import ParallelEnv
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import VecMonitor
import supersuit as ss
import torch

from agent_based.callbacks import SnakeStatsCallback
from gamestate import GameState, GameStateBuilder
from blackoutGamestate import BlackoutGameState
from iAgent import IAgent, InfoReturn
from agent_based.constants import MOVES
from agent_based.observations import prepare_observation

class Agent(IAgent):
    _model: PPO | None = None

    @property
    def model(self) -> PPO:
        if self._model == None:
            self._model = self.load_model()
        return self._model

    def __init__(self, ns):
        super().__init__(ns)
        self.blackout_state: BlackoutGameState() | None = None

    def info(self) -> InfoReturn:
        info = super().info()
        info.color = "#FF0"
        return info


    def start_n(self, gamestate):
        return super().start_n(gamestate)
    def start_b(self, gamestate):
        self.blackout_state = gamestate

    def move_n(self, gamestate: GameState) -> Literal['up'] | Literal['right'] | Literal['down'] | Literal['left']:
        mv, _ = self.model.predict(prepare_observation(gamestate), deterministic=False)
        # print(mv)
        return MOVES[int(mv)]

    def move_b(self, gamestate: BlackoutGameState):
        saved = self.blackout_state
        if saved is None or saved.id != gamestate.id or saved.you.id != gamestate.you.id:
            self.blackout_state = saved = gamestate
        elif saved is not gamestate and gamestate.turn >= saved.turn:
            saved.update(gamestate.state)
        return self.predict_b(saved)

    def predict_b(self, gamestate: BlackoutGameState):
        observation = prepare_observation(gamestate)
        mv, _ = self.model.predict(observation, deterministic=False)
        return MOVES[int(mv)]


    def end_n(self, gamestate):
        return super().end_n(gamestate)
    def end_b(self, gamestate):
        self.blackout_state = None


    def dry(self):
        return super().dry()

    def dry_step(self, game: BattleSnakeGame, gs: GameState | BlackoutGameState, view: BlackoutGameState | None = None) -> tuple[tuple[int], Image.Image]:
        actions, img =  super().dry_step(game, gs, view)
        observation = prepare_observation(gs)

        new_img = Image.new("RGB", (img.width + 120, img.height))
        new_img.paste(img, (120, 0))
        draw = ImageDraw.Draw(new_img)
        line_width = 120/4
        info_block = f"Health: {observation[26]:.2f}\nLength: {observation[27]:.2f}\n"
        info_block += f"Directions:\n({np.array2string(observation[:4], max_line_width=line_width, precision=2, separator=", ")})\n"
        info_block += f"Flood:\n({np.array2string(observation[5:8], max_line_width=line_width, precision=2, separator=", ")})"
        info_block += f"Foods:\n({observation[9]:.2f}, {observation[10]:.2f}), ({observation[11]:.2f}, {observation[12]:.2f}), ({observation[13]:.2f}, {observation[14]:.2f})\n"
        info_block += f"Enemies:\n{", ".join(f" {i+1}:\nHP: {observation[17+i*4]:.2f} L: {observation[18+i*4]:.2f}\nPos: ({observation[15 + i*4]:.2f}, {observation[16+i*4]:.2f})\n" for i in range(0, 3))}"
        info_block += f"ALL OF IT:\n{np.array2string(observation, max_line_width=line_width, precision=2)}"
        draw.text((5,5), info_block)
        # draw.text((5,25), f"Directions: ({np.array2string(observation[:4], max_line_width=120/8, precision=2, separator=", ")})")



        return actions, new_img

    def train(self, steps: int):
        threads = os.cpu_count()
        if threads is None: threads = 6
        torch_threads = 2

        batch_size = 256

        gamma = float(os.environ.get("GAMMA", "0.99"))
        learning_rate = float(os.environ.get("LEARNING_RATE") or 0.0003)

        print(f"""
-----------------------
Training Model
Steps: {steps}
Torch threads: {torch_threads}
Vec Env cpus: {threads - torch_threads}
Gamma: {gamma}
Learning rate: {learning_rate}
-----------------------
""")

        torch.set_num_threads(torch_threads)
        start_setup = time.perf_counter()
        env = MultiAgentEnv(self.ns)
        env = ss.black_death_v3(env)
        vec_env = ss.pettingzoo_env_to_vec_env_v1(env)
        vec_env = ss.concat_vec_envs_v1(
            vec_env,
            num_vec_envs=8,
            num_cpus=threads - torch_threads,
            base_class="stable_baselines3",
        )
        vec_env = VecMonitor(vec_env)



        model = PPO(
            "MlpPolicy",
            vec_env,
            n_steps=256,
            batch_size=batch_size,
            n_epochs=4,
            gamma=gamma,
            learning_rate=learning_rate,
            ent_coef=0.01,
            verbose=0,
            device="cpu"
        )
        model.set_logger(configure("./logs", ["stdout", "csv", "tensorboard"]))

        end_setup = time.perf_counter()

        start_learn = time.perf_counter()
        model.learn(total_timesteps=steps, progress_bar=True, callback=SnakeStatsCallback(batch_size * vec_env.num_envs))
        end_learn = time.perf_counter()

        self.save_model(model)
        vec_env.close()

        print(f"""
-----------------------
Setup time: {end_setup-start_setup}
Learning time: {end_learn-start_learn}
-----------------------
""")

    folder = "./models"

    def save_model(self, model: PPO):
        model_name: str
        if self.ns.model is not None:
            _dir, _ = os.path.split(self.ns.model)
            if os.path.isabs(self.ns.model) or _dir:
                model.save(self.ns.model)
                return
            model_name = self.ns.model
        else:
            model_name = f"{self.ns.steps}-{time.time()}"

        if self.ns.blackout: model_name = "blackout-" + model_name

        if not os.path.isdir(self.folder): os.mkdir(self.folder)
        save_path = os.path.join(self.folder, model_name)
        model.save(save_path + ".zip")

    def load_model(self) -> PPO:
        if self.ns.model is not None:
            model_path = self.ns.model
            if not os.path.exists(self.ns.model) and not os.path.exists(self.ns.model + ".zip"):
                model_path = os.path.join(self.folder, model_path)
                if not os.path.exists(model_path) and not os.path.exists(model_path + ".zip"): raise Exception("Path specified does not exist")
            print(f"Loading model: {os.path.basename(model_path)}")
            return PPO.load(model_path)

        models = sorted([(os.path.getctime(file), file) for file in Path(self.folder).rglob("*")], key=lambda x: x[0], reverse=True)
        if self.ns.blackout: models = [m for m in models if 'blackout' in m[1]]
        if len(models) == 0:
            raise Exception("No models found in models folder.")

        model = models[0]

        print(f"Loading model: {os.path.basename(model[1])}")
        return PPO.load(model[1], device="cpu")

class MultiAgentEnv(ParallelEnv):
    metadata = {"name": "battlesnake_v0"}
    ns: Namespace

    game: BattleSnakeGame | None = None
    history: list[tuple[int, float, int, ]] = []
    steps: int = 0

    h: int
    w: int
    n_players: int

    _states: dict[int, GameState | BlackoutGameState]

    def __init__(self, ns: Namespace, w:int = 11, h:int = 11, n_players:int = 4, max_cycles: int = 500) -> None:
        super().__init__()
        self.render_mode = None
        self.ns = ns

        self.w = w if not ns.blackout else 15
        self.h = h if not ns.blackout else 15
        self.n_players = n_players
        self.max_cycles = max_cycles

        # Ids
        self.possible_agents = [f"player_{i}" for i in range(n_players)]
        self.agents: list[str] = []

        self.action_spaces = {
            agent: spaces.Discrete(4) for agent in self.possible_agents
        }

    def observation_space(self, agent: Any) -> gym.Space:
        # 4 (safe moves) + 4 (fills) + 3*2 (3 closest foods(x,y)) + 3*4 (3 enemies(x,y,health,length)) + 1 (health) + 1 (snake length)
        size = 4 + 4 + 3*2 + 3*4 + 1 + 1
        return spaces.Box(
            -1., 1.,
            shape=(size,),
            dtype=np.float32
        )

    def action_space(self, agent: Any) -> gym.Space:
        return spaces.Discrete(4)


    def reset(self, seed: int | None = None, options: dict | None = None):
        # super().reset(seed=seed, options=options)
        self.close()

        np_random = np.random.default_rng(seed)
        game_seed = np_random.integers(2**31-1)
        CPP_LIB.lib.set_seed(int(game_seed) % (2**31 - 1))

        cfg: BattleSnakeConfig
        if not self.ns.blackout:
            cfg = BattleSnakeConfig(
                4, self.n_players, self.w, self.h,
                all_actions_legal=True,
            )
        else:
            cfg = hisss.restricted_standard_config()
            cfg.all_actions_legal = True
            cfg.w = self.w
            cfg.h = self.h
            cfg.num_players = self.n_players

        self.game = BattleSnakeGame(cfg)

        self.steps = 0
        self.agents = self.possible_agents.copy()

        infos = {agent: {} for agent in self.agents}
        self._states = {}
        self._alive = {p: True for p in range(self.n_players)}
        self._states = self._snapshot()
        observations = {a: prepare_observation(self._states[self._player_id(a)]) for a in self.agents}
        return observations, infos


    def step(self, actions: dict) -> tuple[dict, dict[Any, float], dict[Any, bool], dict[Any, bool], dict[Any, dict[str, Any]]]:
        # Error check
        if self.game is None:
            raise RuntimeError("Call reset() before step().")

        # Require one action for each currently living snake.
        if set(actions) != set(self.agents):
            raise ValueError(f"Expected actions for {self.agents}, got {list(actions)}")

        for agent, action in actions.items():
            if not self.action_spaces[agent].contains(action):
                raise ValueError(f"Invalid action {action} for {agent}")

        # Old values
        old_states, old_alive = self._states, self._alive
        old_agents = self.agents.copy()

        # Infos for logging
        infos = {agent: {} for agent in old_agents}

        # Step
        self.game.step(tuple(actions[p] for p in old_agents))
        self.steps += 1

        ## New values
        new_states, new_alive = self._snapshot(), {p: self.game.is_player_alive(p) for p in range(self.n_players)}
        self.agents = [
            agent for agent in old_agents if new_alive[self._player_id(agent)]
        ]

        # Reward
        rewards = {
            a: self._reward_for(self.game, self._player_id(a), old_states, old_alive, new_states, new_alive)
            for a in old_agents # Old agents were the ones alive this turn (Might have dies this turn too)
        }
        for a, r in rewards.items():
            infos[a]["reward"] = r

        # Observe
        observations = {
            a: prepare_observation(new_states[self._player_id(a)]) if a in self.agents
            else np.zeros(self.observation_space(a).shape or [], dtype=np.float32)
            for a in old_agents
        }

        # Save new
        self._states, self._alive = new_states, new_alive


        # Dead agents and game over TODO: Revamp this
        game_over = self.game.is_terminal()
        truncated_game = self.steps >= self.max_cycles and not game_over
        terminations = {
            agent: agent not in self.agents or game_over
            for agent in old_agents
        }

        for terminated in terminations:
            self.history.append((self.steps, rewards[terminated], self.game.turns_played))

        truncations = {agent: truncated_game for agent in old_agents}

        for a in old_agents:
            p = self._player_id(a)
            if old_alive[p] and not new_alive[p]:
                infos[a]["turns"] = self.steps
                elim = new_states[p].you.elimination
                if elim:
                    infos[a]["death_cause"] = elim.cause


        if game_over or truncated_game:
            # Keep the observations for the episode that just ended in infos.
            for agent in old_agents:
                infos[agent]["terminal_observation"] = observations[agent]

            # Start the next episode now; SB3 receives these as the next observations.
            reset_observations, _ = self.reset()
            observations = {
                agent: reset_observations[agent]
                for agent in old_agents
            }

        return observations, rewards, terminations, truncations, infos


    def close(self) -> None:
        if self.game is not None:
            self.game.close()
            self.game = None

    def _snapshot(self):
        if self.ns.blackout:
             return self._snapshot_blackout()
        if self.game is None:
            raise Exception("Game is None")
        gs_builder = GameStateBuilder(json.loads(hisss.to_battlesnake_json(self.game, 0, include_eliminated=True)))

        return {p: self._agent_state(p, gs_builder) for p in range(self.n_players)}

    def _snapshot_blackout(self):
        if self.game is None:
            raise Exception("Game is None")
        states = {}
        for p in range(self.n_players):
            previous = self._states.get(p)
            if previous is not None and not self._alive[p]:
                states[p] = previous
                continue
            raw = json.loads(hisss.to_battlesnake_json(self.game, p, include_eliminated=True))
            if isinstance(previous, BlackoutGameState) and self.game.is_player_alive(p):
                view = copy(previous)
                view.update(raw)
            else:
                view = BlackoutGameState(raw)
            states[p] = view
        return states


    def _player_id(self, agent: str) -> int:
        return int(agent.removeprefix("player_"))
    def _agent_state(self, player_id: int, gs_builder: GameStateBuilder):

        return gs_builder.for_snake(player_id)
    def _reward_for(self, game: BattleSnakeGame, player_id: int, old_states: dict[int, GameState], old_alive: dict[int, bool], new_states: dict[int, GameState], new_alive: dict[int, bool]) -> float:
        # This will go -100 - 100 as an int, so no floating point math.
        score: int = 0
        scores = {
            "food": 30,
            "win": 100,
            "death": -100,
        }

        old_state = old_states[player_id]
        was_alive = old_alive[player_id]
        new_state = new_states[player_id]
        is_alive = new_alive[player_id]

        if (old_state.you.length < new_state.you.length):
            # You grew!
            eat_mult = min(50/max(1, old_state.you.health), 2) # Max multiplier is 2
            score += int(scores['food'] * eat_mult)

        if game.is_terminal() and is_alive:
            score = scores["win"]
        elif was_alive and not is_alive: # Died this turn
            score = scores["death"]

        if (score == 0):
            score = 5 # Snake is surviving somehow

        return min(score, 100) / 100