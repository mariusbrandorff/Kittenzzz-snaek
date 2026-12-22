import sys
sys.path.insert(0, '../project')

from gamestate import GameState
from blackoutGamestate import BlackoutGameState, LastSeen

def set_game_state(game: GameState | BlackoutGameState):
    def vector(v):
        if isinstance(v, LastSeen):
            v = v.value
        if v is None:
            return None
        
        return {"x": v.x, "y": v.y}

    def snake(snake):
        def unwrap(value):
            if isinstance(value, LastSeen):
                return value.value
            return value
        
        return {
            "id": snake.id,
            "name": snake.name,
            "health": unwrap(snake.health),
            "body": [vector(v) for v in snake.body],
            "head": vector(snake.head),
            "length": unwrap(snake.length),
        }

    return {
        "game": {
            "id": game.id,
            "ruleset": {
                "settings": {}
            }
        },
        "turn": game.turn,
        "board": {
            "width": game.board.width,
            "height": game.board.height,
            "food": [vector(v) for v in game.board.food],
            "hazards": [vector(v) for v in game.board.hazards],
            "snakes": [snake(s) for s in game.board.snakes],
        },
        "you": snake(game.you),
    }