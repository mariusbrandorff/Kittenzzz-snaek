import numpy as np

from gamestate import GameState, Vector
from blackoutGamestate import BlackoutGameState
from .constants import DELTAS

def prepare_observation(state: GameState | BlackoutGameState):
    return prepare_observation_n(state) if isinstance(state, GameState) else prepare_observation_b(state)

#region Normal
def prepare_observation_n(state: GameState):
    board = state.board
    you = state.you
    body = state.you.body
    
    x, y = you.head.x, you.head.y
    board_size = state.board.width * state.board.height

    enemy_snakes = [snake for snake in board.snakes if snake.id != you.id]

    blocked = [*(body if len(body) < you.length else body[:-1])]
    blocked += [segment for s in enemy_snakes for segment in s.body] # Add enemies to blocked
    blocked = set(blocked)

    moves = [Vector(x+dx, y+dy) for dx, dy in DELTAS]

    # Safe: 0 is safe. 0.5 danger. 1 blocked.
    safety: list[float] = [.0, .0, .0, .0]
    for i in range(len(moves)):
        move = moves[i]
        if (0 <= move.x < board.width and 0 <= move.y < board.height and (move.x,move.y) not in blocked):
            for e in enemy_snakes:
                if e.head == (move.x, move.y):
                    safety[i] = 0.5
        else:
            safety[i] = 1.0

    flood = [.0, .0, .0, .0]
    floods: dict[Vector, set[Vector]] = {}
    for i in range(len(moves)):
        move = moves[i]
        if move in blocked:
            continue
        key_matches = [k for k, v in floods.items() if move in v]
        if len(key_matches) > 0:
            flood[i] = len(floods[key_matches[0]]) / board_size
            continue
        fill = floodfill(blocked, move, Vector(board.width, board.height))
        flood[i] = len(fill) / board_size
        floods[move] = fill
    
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
            e.length / board_size
        )
    ]
    enemies.extend([0.0] * (12 - len(enemies)))

    return np.array([
        *safety,
        *flood,
        *foods,
        *enemies,
        you.health/100,
        you.length/board_size
    ], dtype=np.float32)
# endregion

#region Blackout
def prepare_observation_b(state: BlackoutGameState):
    pass
# endregion


# region Helpers
def floodfill(blocked: set[Vector], start: Vector, size: Vector) -> set[Vector]:
    if start in blocked:
        return set()
    check = [start]
    values: set[Vector] = set()

    while len(check) > 0:
        checking = check.pop()
        values.add(checking)
        for dx, dy in DELTAS:
            _x = checking.x + dx
            _y = checking.y + dy
            v1 = Vector(_x, _y)
            if not (0 <= _x < size.x and 0 <= _y < size.y) or v1 in blocked or v1 in values:
                continue

            check.append(v1)
            values.add(v1)

        # if (len(check) == 0):
        #     break
    
    return values