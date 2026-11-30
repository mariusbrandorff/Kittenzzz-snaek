import json
import os
import time
from typing import Any, Literal, SupportsFloat
import gymnasium as gym
from gymnasium import spaces
from hisss import BattleSnakeConfig, BattleSnakeGame
import hisss
from hisss.cpp.lib import CPP_LIB
import numpy as np
from pettingzoo import ParallelEnv
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.env_util import make_vec_env
import supersuit as ss
import torch

from agent_based.deathcallback import DeathCauseCallback
from gamestate import GameState, GameStateBuilder
from iAgent import IAgent, InfoReturn

DELTAS = ((0, 1), (1, 0), (0, -1), (-1, 0))
MOVES = ("up", "right", "down", "left")

class Agent(IAgent):
    _model: PPO | None = None

    @property
    def model(self) -> PPO:
        if self._model == None:
            self._model = PPO.load("./battlesnake_ppo.zip", device="cpu")
        return self._model

    def __init__(self) -> None:
        super().__init__()

    def info(self) -> InfoReturn:
        info = super().info()
        info.color = "#FF0"
        return info
    
    def start(self, gamestate: GameState):
        return super().start(gamestate)

    def move(self, gamestate: GameState) -> Literal['up'] | Literal['right'] | Literal['down'] | Literal['left']:
        mv, _ = self.model.predict(prepare_observation(gamestate), deterministic=False)
        # print(mv)
        return MOVES[int(mv)]

    def end(self, gamestate: GameState):
        return super().end(gamestate)

    def dry(self):
        return super().dry()


    def train(self, steps: int):
        threads = os.cpu_count()
        if threads is None: threads = 6
        torch_threads = 2
        print(f"""
-----------------------
Training Model
Steps: {steps}
Torch threads: {torch_threads}
Vec Env cpus: {threads - torch_threads}
-----------------------
""")

        torch.set_num_threads(torch_threads)
        start_setup = time.perf_counter()
        env = MultiAgentEnv()
        env = ss.black_death_v3(env)
        vec_env = ss.pettingzoo_env_to_vec_env_v1(env)
        vec_env = ss.concat_vec_envs_v1(
            vec_env,
            num_vec_envs=8,
            num_cpus=threads - torch_threads,
            base_class="stable_baselines3",
        )

        model = PPO("MlpPolicy", vec_env, n_steps=256, batch_size=512, n_epochs=4,
                    gamma=0.99, ent_coef=0.01, verbose=1, device="cpu")
        end_setup = time.perf_counter()

        start_learn = time.perf_counter()
        model.learn(total_timesteps=steps, progress_bar=True, callback=DeathCauseCallback())
        end_learn = time.perf_counter()

        model.save("battlesnake_ppo2")
        vec_env.close()

        print(f"""
-----------------------
Setup time: {end_setup-start_setup}
Learning time: {end_learn-start_learn}
-----------------------
""")




def prepare_observation(state: GameState):
    board = state.board
    you = state.you
    body = state.you.body
    
    x, y = you.head.x, you.head.y

    blocked = [*(body if len(body) < you.length else body[:-1])]
    blocked += [segment for snake in board.snakes if snake.id != you.id for segment in snake.body] # Add enemies to blocked
    safe = [0 <= x+dx < board.width and 0 <= y+dy < board.height and (x+dx,y+dy) not in blocked
            for dx,dy in DELTAS]
    
    food_sorted = sorted(board.food, key=lambda f: you.head.distance(f))
    # Position relative to head / board size to fit into -1 to 1 float type (a percentage of how far to the board border kinda)
    foods = [food for f in food_sorted[:3] for food in ((f.x-x)/(board.width-1), (f.y-y)/(board.height-1))]
    foods.extend([0.0] * (6 - len(foods)))


    enemies_sorted = sorted(board.snakes, key=lambda e: you.head.distance(e.head))
    enemies = [
        enemy for e in enemies_sorted[1:]
        for enemy in (
            (e.head.x-x)/(board.width-1), 
            (e.head.y-y)/(board.height-1), 
            e.health / 100, 
            -1 if e.length < you.length else 1 if e.length > you.length else 0
        )
    ]
    enemies.extend([0.0] * (12 - len(enemies)))

    return np.array([
        *safe,
        *foods,
        *enemies,
        you.health/100,
    ], dtype=np.float32)

class MultiAgentEnv(ParallelEnv):
    metadata = {"name": "battlesnake_v0"}

    
    game: BattleSnakeGame | None = None
    history: list[tuple[int, float, int, ]] = []
    steps: int = 0

    h: int
    w: int
    n_players: int

    _states: dict[int, GameState]

    def __init__(self, w:int = 11, h:int = 11, n_players:int = 4, max_cycles: int = 500) -> None:
        super().__init__()
        self.render_mode = None

        self.w = w
        self.h = h
        self.n_players = n_players
        self.max_cycles = max_cycles

        # Ids
        self.possible_agents = [f"player_{i}" for i in range(n_players)]
        self.agents: list[str] = []

        self.action_spaces = {
            agent: spaces.Discrete(4) for agent in self.possible_agents
        }

    def observation_space(self, agent: Any) -> gym.Space:
        # 4 (safe moves) + 3*2 (3 closest foods(x,y)) + 3*4 (3 enemies(x,y,health,length(shorter, same or longer))) + 1 (health)
        size = 4+3*2+ 3*4 + 1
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
        
        self.game = BattleSnakeGame(BattleSnakeConfig(
            4, self.n_players, self.w, self.h,
            all_actions_legal=True
        ))
        self.steps = 0
        self.agents = self.possible_agents.copy()

        infos = {agent: {} for agent in self.agents}
        self._states = self._snapshot()
        self._alive = {p: True for p in range(self.n_players)}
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
        if self.game is None:
            raise Exception("Game is None")
        gs_builder = GameStateBuilder(json.loads(hisss.to_battlesnake_json(self.game, 0, include_eliminated=True)))

        return {p: self._agent_state(p, gs_builder) for p in range(self.n_players)}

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
            eat_mult = min(50/old_state.you.health, 2) # Max multiplier is 2
            score += int(scores['food'] * eat_mult)

        if game.is_terminal() and is_alive:
            score = scores["win"]
        elif was_alive and not is_alive: # Died this turn
            score = scores["death"]

        if (score == 0):
            score = 1 # Snake is surviving somehow

        return min(score, 100) / 100