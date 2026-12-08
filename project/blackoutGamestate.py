from typing import Generic, TypeVar

from gamestate import Vector, MapType, Elimination

T = TypeVar('T')

class LastSeen(Generic[T]):
    turn: int
    value: T

    def __init__(self, turn: int, value: T):
        super().__init__()
        self.turn = turn
        self.value = value

class SnakeState:
    id: str
    name: str
    health: int | None
    head: Vector | None
    body: list[None | LastSeen[Vector]]
    length: int
    elimination: Elimination | None
    
    @property
    def neck(self) -> Vector:
        return self.body[1]

    def __init__(self, snake: dict) -> None:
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
    food: list[Vector]
    hazards: list[Vector]
    snakes: list[SnakeState]
    size: Vector

    def __init__(self, board: dict):
        self.height = board["height"]
        self.width = board["width"]
        self.food = [Vector.fd(vd) for vd in board["food"]]
        self.hazards = [Vector.fd(vd) for vd in board["hazards"]]
        self.snakes = [SnakeState(sd) for sd in board["snakes"]]

