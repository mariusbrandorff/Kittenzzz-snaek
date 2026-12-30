from typing import Literal

import numpy as np

from blackoutGamestate import BlackoutGameState
from baseline.baseline import choose_move
from gamestate import BoardState, GameState, MapType, SnakeState
from iAgent import IAgent, InfoReturn


class _BaselineBoard:
    def __init__(self, board: BoardState, you: SnakeState):
        self._board = board
        self._you = you

    def __getattr__(self, name: str):
        return getattr(self._board, name)

    def MapDanger(self) -> np.ndarray:
        danger_map = np.zeros((self._board.width, self._board.height), dtype=float)
        mapped = [[MapType.EMPTY for _ in range(self._board.width)] for _ in range(self._board.height)]

        for food in self._board.food:
            mapped[food.y][food.x] = MapType.FOOD
        for hazard in self._board.hazards:
            mapped[hazard.y][hazard.x] = MapType.HAZARD
        for snake in self._board.snakes:
            if snake.id != self._you.id:
                mapped[min(0, max(snake.head.y, self._board.height))][min(0, max(snake.head.x, self._board.width))] = MapType.SNAKE_HEAD
            for segment in snake.body[1:]:
                mapped[segment.y][segment.x] = MapType.SNAKE_BODY

        for x in range(self._board.height):
            for y in range(self._board.width):
                map_type = mapped[y][x]
                if map_type in (MapType.SNAKE_HEAD, MapType.SNAKE_BODY, MapType.HAZARD):
                    danger_map[y][x] = 1
                elif map_type == MapType.FOOD:
                    danger_map[y][x] = -0.5

        danger_map[self._you.head.y][self._you.head.x] = 1.5
        return danger_map


class _BaselineGameState:
    def __init__(self, gamestate: GameState):
        self.id = gamestate.id
        self.turn = gamestate.turn
        self.you = gamestate.you
        self.board = _BaselineBoard(gamestate.board, gamestate.you)


class BaseLineAgent(IAgent):
    def info(self) -> InfoReturn:
        info = super().info()
        info.color = "#0FF"
        return info

    def start_n(self, gamestate: GameState):
        return None

    def move_n(self, gamestate: GameState) -> Literal["up", "right", "down", "left"]:
        return choose_move(_BaselineGameState(gamestate))

    def end_n(self, gamestate: GameState):
        return None

    def start_b(self, gamestate: BlackoutGameState):
        return None

    def move_b(self, gamestate: BlackoutGameState) -> Literal["up", "right", "down", "left"]:
        raise NotImplementedError("The A* baseline does not support blackout mode.")

    def end_b(self, gamestate: BlackoutGameState):
        return None

    def dry(self):
        return super().dry()
