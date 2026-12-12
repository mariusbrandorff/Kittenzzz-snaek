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
    health: int | LastSeen[int]
    head: Vector | LastSeen[Vector]
    body: list[None | LastSeen[Vector]]
    length: int | LastSeen[int]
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
    food: list[Vector] | LastSeen[list[Vector]]
    hazards: list[Vector] | LastSeen[list[Vector]]
    snakes: list[SnakeState]
    size: Vector

    def __init__(self, board: dict):
        self.height = board["height"]
        self.width = board["width"]
        self.food = [Vector.fd(vd) for vd in board["food"]]
        self.hazards = [Vector.fd(vd) for vd in board["hazards"]]
        self.snakes = [SnakeState(sd) for sd in board["snakes"]]

class BlackoutGameState:
    state: dict
    id: str
    turn: int
    board: BoardState
    you: SnakeState

    def __init__(self, state: dict) -> None:
        self.state = state
        self.id = state["game"]["id"]
        self.turn = state["turn"]
        self.board = BoardState(state["board"])
        self.history = []
        self.you = SnakeState(state["you"])

    def for_snake(self, snake_id: int | None = None) -> "BlackoutGameState":
        if snake_id is None:
            you = SnakeState(self.state["you"])
        else:
             you = [s for s in self.board.snakes if s.id == f"snake-{snake_id}"][0]
        return BlackoutGameState(self.id, self.turn, self.board, you, self.old_states)
    
class BlackoutGameStateHistory:
    history: list[BlackoutGameState]
    
    def __init__(self, history: list[BlackoutGameState]):
        self.history = history
    
    def add(self, state: BlackoutGameState):
        if self.history and self.history[-1].turn == state.turn:
            self.history[-1] = state
        else:
            self.history.append(state)
            
    def get(self, turn: int) -> BlackoutGameState | None:
        for state in self.history:
            if state.turn == turn:
                return state
        return None
        