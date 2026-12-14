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
    health: LastSeen[int] | None
    head: LastSeen[Vector] | None
    body: list[LastSeen[Vector] | None]
    length: LastSeen[int] | None
    elimination: Elimination | None
    
    @property
    def neck(self) -> Vector:
        return self.body[1]

    def __init__(self, snake: dict) -> None:
        # Iterate over the body converting into vectors
        self.id = snake["id"]
        self.name = snake["name"]
        self.health = snake["health"]
        self.body = [Vector.fd(vd) if vd is not None and vd["x"] >= 0 else None for vd in snake["body"]]
        self.head = Vector.fd(snake["head"]) if snake["head"]["x"] >= 0 else None
        self.length = snake["length"]
        self.elimination = Elimination(snake["elimination"]) if "elimination" in snake else None

    def __str__(self) -> str:
        return f"<id: {self.id}, name: {self.name}, health: {self.health}, head: {self.head.__str__()}, length: {self.length}, elimination: {self.elimination.__str__()}>"
    
class BoardState:   
    height: int
    width: int
    food: list[LastSeen[Vector] | None]
    hazards: LastSeen[list[Vector]] | list[None]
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
        self.you = SnakeState(state["you"])
        self.board.food = [LastSeen(self.turn, fruit) for fruit in self.board.food]
        for snake in self.board.snakes:
            snake.health = LastSeen(self.turn, snake.health) if snake.health is not None else None
            snake.length = LastSeen(self.turn, snake.length) if snake.length is not None else None
            snake.head = LastSeen(self.turn, snake.head) if snake.head is not None else None
            snake.body = [LastSeen(self.turn, s) for s in snake.body if s is not None]
    
    def update(self, state: dict):
        """Updates the current gamestate with new info from request"""
    
        new_turn = state["turn"]
        self.turn = new_turn
        new_board = BoardState(state["board"])
        self.you = SnakeState(state["you"])

        old_snakes = {s.id: s for s in self.board.snakes}
        old_fruits = {(f.value.x, f.value.y): f for f in self.board.food}
        new_snakes = {s.id: s for s in new_board.snakes if s.elimination is None}
        self.board.snakes = [s for s in self.board.snakes if s.id in new_snakes]
        
        for new_snake in new_snakes.values():
            old_snake = old_snakes[new_snake.id]
                
            # Update health, head, body, length
            old_snake.health = LastSeen(new_turn, new_snake.health) if new_snake.health is not None else old_snake.health
            old_snake.head = LastSeen(new_turn, new_snake.head) if new_snake.head is not None else old_snake.head
            seen = {(s.value.x, s.value.y) for s in new_snake.body if s is not None}
            old_snake.body = [LastSeen(new_turn, segment) if segment is not None else None for segment in new_snake.body] + [segment for segment in old_snake.body if (segment.value.x, segment.value.y) not in seen]
            # This length is sus, we cant trust it.
            old_snake.length = LastSeen(new_turn, new_snake.length) if new_snake.length is not None else old_snake.length
        
        for new_fruit in new_board.food:
            old_fruits[(new_fruit.x, new_fruit.y)] = LastSeen(new_turn, new_fruit)
        self.board.food = list(old_fruits.values())

        # Cleanup
        # Go over all things that WOULD be in current view area. If they aren't anymore remove them
        self.board.food = [f for f in self.board.food if f.turn == new_turn or self.you.head.distance(f.value.x, f.value.y) > 5]
        
        for snake in self.board.snakes:
            snake.body = [segment for segment in snake.body if segment.turn == new_turn or self.you.head.distance(segment.value.x, segment.value.y) > 5]