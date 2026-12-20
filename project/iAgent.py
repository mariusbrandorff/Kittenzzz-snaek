from abc import ABC, abstractmethod
from argparse import Namespace
from contextlib import closing
from dataclasses import dataclass
import json
from typing import Any, Literal
from PIL import Image, ImageDraw
import hisss
from hisss.cpp.lib import CPP_LIB

from gamestate import GameState, GameStateBuilder
from blackoutGamestate import BlackoutGameState

IMG_WIDTH = 300
IMG_HEIGHT = int(IMG_WIDTH * 1.4)

@dataclass
class InfoReturn:
    apiversion: str = "1"
    author: str = "kittenzzz snakeuh"
    color: str = "#FC8EAC"
    head: str = "villain"
    tail: str = "weight"

    def to_json(self):
        return self.__dict__

class IAgent(ABC):
    ns: Namespace

    def __init__(self, ns: Namespace):
        super().__init__()
        self.ns = ns

    @abstractmethod
    def info(self) -> InfoReturn:
        return InfoReturn()

    def start(self, gamestate: GameState | BlackoutGameState):
        return self.start_n(gamestate) if isinstance(gamestate, GameState) else self.start_b(gamestate)

    def move(self, gamestate: GameState | BlackoutGameState):
        return self.move_n(gamestate) if isinstance(gamestate, GameState) else self.move_b(gamestate)

    def end(self, gamestate: GameState | BlackoutGameState):
        return self.end_n(gamestate) if isinstance(gamestate, GameState) else self.end_b(gamestate)

    # region Normal
    @abstractmethod
    def start_n(self, gamestate: GameState):
        pass

    @abstractmethod
    def move_n(self, gamestate: GameState) -> Literal["up", "right", "down", "left"]:
        return "right"

    @abstractmethod
    def end_n(self, gamestate: GameState):
        pass

    # endregion
    # region Blackout
    @abstractmethod
    def start_b(self, gamestate: BlackoutGameState):
        pass

    @abstractmethod
    def move_b(self, gamestate: BlackoutGameState) -> Literal["up", "right", "down", "left"]:
        return "right"

    @abstractmethod
    def end_b(self, gamestate: BlackoutGameState):
        pass

    # endregion
    # region Dry
    @abstractmethod
    def dry(self):
        CPP_LIB.lib.set_seed(int("1") % 2 ** 31 - 1)  # THIS IS THE SEED, THE SEED IS 1

        config: hisss.BattleSnakeConfig
        if not self.ns.blackout:
            config = hisss.BattleSnakeConfig(4, 1, w=11, h=11, all_actions_legal=True)
        else:
            config = hisss.restricted_standard_config()
            config.all_actions_legal = True

        with closing(hisss.BattleSnakeGame(config)) as game:
            frames: list[Image.Image] = []

            b_info: list[list[Any]] = [[] for _ in game.players_alive()]

            views: dict[int, BlackoutGameState] = {}
            while not game.is_terminal():
                player_actions = []
                images = []
                for sId in game.players_alive():
                    if (not game.is_player_alive(sId)): continue
                    bsJson = json.loads(hisss.to_battlesnake_json(game, sId))

                    b_info[sId].append(bsJson)

                    gs_builder = GameStateBuilder(bsJson)
                    gs = gs_builder.for_snake(sId)
                    if self.ns.blackout:
                        if sId in views:
                            views[sId].update(bsJson)
                        else:
                            views[sId] = BlackoutGameState(bsJson)
                        actions, img = self.dry_step(game, gs, views[sId])
                    else:
                        actions, img = self.dry_step(game, gs)
                    images.append(img)
                    player_actions.append(actions[0])
                game.step(tuple(player_actions))
                im: Image = Image.blend(images[0], images[1], 1 / len(images))
                if len(images) > 2:
                    for imI in range(2, len(images) - 1):
                        im = Image.blend(im, images[imI], 1 / len(images))

                frames.append(im)
            _i = 0
            for i in b_info:
                json.dump(i, open(f"{_i}-json.json", "w+"))
                _i += 1

            frames[0].save("./test.gif", save_all=True, append_images=frames[1:], loop=0)

    def _dry_move(self, view: BlackoutGameState):
        return self.move_b(view)

    def dry_step(self, game: hisss.BattleSnakeGame, gs: GameState,
                 view: BlackoutGameState | None = None):

        img = Image.new("RGB", (IMG_WIDTH, IMG_HEIGHT))
        draw = ImageDraw.Draw(img)

        draw.text((5, 5), f"Food: {len(gs.board.food)}")
        draw.text((5, 15), "Snakes:")
        si = 0
        for snake in gs.board.snakes:
            draw.text((8, 25 + si * 10), f"{(snake.name)} ({snake.id}): Health: {snake.health}, Length: {snake.length}")

        board_img = gs.draw(IMG_WIDTH, IMG_WIDTH)
        img.paste(board_img, (0, IMG_HEIGHT - IMG_WIDTH))

        action = self._dry_move(view) if view is not None else self.move(gs)
        actions = tuple(
            [hisss.UP if action == "up" else hisss.DOWN if action == "down" else hisss.LEFT if action == "left" else hisss.RIGHT])

        return (actions, img)
    # endregion
