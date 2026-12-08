from math import sqrt
import random
from typing import Dict, List, Literal
from enum import Enum
from PIL import Image, ImageDraw

from hisss import BattleSnakeConfig
from hisss.game.state import BattleSnakeState

class Vector:
    def __init__(self, x: int, y: int) -> None:
        self.x = x
        self.y = y

    def __eq__(self, value: object):
        if (isinstance(value, Vector)):
            return self.x == value.x and self.y == value.y # && findes ikke :( gg det skal være 'and'
        elif (isinstance(value, tuple)):
            return self.x == value[0] and self.y == value[1]
        return False

    def __hash__(self):
        return hash((self.x, self.y))

    def __str__(self):
        return f"Vector({self.x}, {self.y})"

    """fd stands for From Dictionary"""
    @classmethod
    def fd(cls, d: Dict) -> "Vector":
        return Vector(d["x"], d["y"])

    def distance(self, other: "Vector") -> float:
        return sqrt(abs(other.x - self.x)**2 + abs(other.y - self.y)**2)

class MapType(Enum):
    EMPTY = 1
    SNAKE_HEAD = 2
    SNAKE_BODY = 3
    FOOD = 4
    HAZARD = 5

class Elimination:
    cause: Literal["snake-self-collision", "wall-collision"]
    turn: int
    by: str | None

    def __init__(self, elim: dict) -> None:
        self.cause = elim["cause"]
        self.turn = elim["turn"]
        self.by = elim["by"] if "by" in elim else None

class SnakeState:
    id: str
    name: str
    health: int
    body: List[Vector]
    head: Vector
    length: int
    elimination: Elimination | None
    
    @property
    def neck(self) -> Vector:
        return self.body[1]

    def __init__(self, snake: Dict) -> None:
        # Iterate over the body converting into vectors
        self.id = snake["id"]
        self.name = snake["name"]
        self.health = snake["health"]
        self.body = [Vector.fd(vd) for vd in snake["body"]]
        self.head = Vector.fd(snake["head"])
        self.length = snake["length"]
        self.elimination = Elimination(snake["elimination"]) if "elimination" in snake else None

    def __str__(self) -> str:
        return f"<id: {self.id}, name: {self.name}, health: {self.health}, head: {self.head.__str__()}, length: {self.length}, elimination: {self.elimination.__str__()}>"
        

class BoardState:
    height: int
    width: int
    food: List[Vector]
    hazards: List[Vector]
    snakes: List[SnakeState]
    size: Vector

    def __init__(self, board: Dict):
        self.height = board["height"]
        self.width = board["width"]
        self.food = [Vector.fd(vd) for vd in board["food"]]
        self.hazards = [Vector.fd(vd) for vd in board["hazards"]]
        self.snakes = [SnakeState(sd) for sd in board["snakes"]]
        

class GameStateBuilder:
    state: Dict

    id: str
    turn: int
    board: BoardState

    def __init__(self, state: Dict) -> None:
        self.state = state
        self.id = state["game"]["id"]
        self.turn = state["turn"]
        self.board = BoardState(state["board"])
        
    def for_snake(self, snake_id: int | None = None) -> "GameState":
        if snake_id is None:
            you = SnakeState(self.state["you"])
        else:
            you = [s for s in self.board.snakes if s.id == f"snake-{snake_id}"][0]
        return GameState(self.id, self.turn, self.board, you)


class GameState(GameStateBuilder):
    id: str
    turn: int
    board: BoardState
    you: SnakeState

    def __init__(self, id: str, turn: int, board: BoardState, you: SnakeState) -> None:
        self.id = id
        self.turn = turn
        self.board = board
        self.you = you
        
    def draw(self, width: int, height: int):
        image = Image.new("RGB", (width, height), "#BDB")
        draw = ImageDraw.Draw(image)
        
        TILE_WIDTH, TILE_HEIGHT = int(width/self.board.width), int(height/self.board.height)

        def tile_coords(x: int, y: int) -> tuple[int, int]:
            return (
                x*TILE_WIDTH,
                y*TILE_HEIGHT
            )

        for x in range(self.board.width):
            for y in range(self.board.height-1, -1, -1):
                _x, _y = tile_coords(x, y)
                draw.rectangle(
                    (
                        _x, # Start x 0
                        _y, # Start y 0
                        TILE_WIDTH + _x, # End x TILE_WIDTH
                        TILE_HEIGHT + _y # End y TILE_HEIGHT
                    ),
                    outline="#716B6B", width=1)
        
        for food in self.board.food:
            x, y = tile_coords(food.x, food.y)
            draw.circle((x + TILE_WIDTH/2, y + TILE_HEIGHT/2), min(TILE_WIDTH / 3, TILE_HEIGHT / 3), "#FBB")

        for snake in self.board.snakes:
            color = "#FFF"
            if snake.id == self.id:
                color = "#FAD"
            else:
                random.seed(snake.id)
                color = random.randint(0, 16581375) # 255^3
            
            for segment in snake.body:
                x, y = tile_coords(segment.x, segment.y)
                draw.rectangle(
                    (
                        x,
                        y,
                        TILE_WIDTH + x,
                        TILE_HEIGHT + y
                    ),
                    fill=color, width=0
                )

        
        return image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)