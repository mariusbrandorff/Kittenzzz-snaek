"""Supplied board I/O, rendering and HTTP transport. No learner or search policy."""
from contextlib import closing
import json
import numpy as np

# HISSS order: up, right, down, left. All four moves are allowed, including collisions.
MOVES = {0: "up", 1: "right", 2: "down", 3: "left"}
DELTAS = ((0, 1), (1, 0), (0, -1), (-1, 0))

def from_battlesnake(state):
    """Start a new native search from this request, including stacked-tail length."""
    import hisss
    #check_solo(state)

    b, s = state["board"], state["you"]
    rules = state["game"].get("ruleset", {}).get("settings", {})
    xy = lambda pts: [[p["x"], p["y"]] for p in pts]
    food = xy(b["food"])
    minimum = rules.get("minimumFood", 1)

    snakes = b["snakes"]
    num_snakes = len(snakes)
    snakes_pos = {
        i: xy(snake["body"])
        for i, snake in enumerate(snakes)
    }

    snakes_length = [snake["length"] for snake in snakes]
    snakes_health = [snake["health"] for snake in snakes]

    our_id = s["id"]
    our_player = next(
        (i for i, snake in enumerate(snakes)
             if snake["id"] == our_id),
        None   
    )

    game = hisss.BattleSnakeGame(hisss.BattleSnakeConfig(
        w=b["width"],
        h=b["height"],
        num_players=num_snakes,
        all_actions_legal=True,
        init_turns_played=state["turn"],
        init_snake_pos=snakes_pos,
        init_snake_len=snakes_length,
        init_snake_health=snakes_health,
        init_food_pos=food,
        min_food=min(len(food),
        rules.get("minimumFood", 1)),
        food_spawn_chance=rules.get("foodSpawnChance", 15)))
    if minimum > len(food):
        # HISSS validates initial food count separately from the next-turn spawn rule.
        # Keep this exact board, then reinitialise with its actual future minimum.
        current = game.get_state()
        game.cfg.min_food = minimum
        game.set_state(current)
    return game, our_player

def advance(game, action, our_player, rng):
    old_length = game.player_lengths()[our_player]

    actions = []

    # For-loop changes from for player in range(game.cfg.num_players)
    # as this would result in eg actions=[1, 2, 4] but steps only expects two values as game.players_at_turn() == 2
    # (see .venv\Lib\site-packages\hisss\game\battlesnake.py line 322)
    for player in game.players_at_turn():
        if player == our_player:
            actions.append(int(action))
        else:
            legal = game.available_actions(player)
            if not legal:
                actions.append(0)
            else:
                actions.append(rng.choice(legal))

    _, done, _ = game.step(tuple(actions))

    apple = int(not done and game.player_lengths()[our_player] > old_length)

    reward = -1.0 if done else 10.0 if apple else 0.01

    return reward, done, apple

def rollout_moves(game, our_player):
    body = game.player_pos(our_player)
    x, y = body[0]

    occupied = {
        tuple(pos)
        for player in range(game.cfg.num_players)
        for pos in game.player_pos(player)
    }

    occupied.discard(tuple(body[-1]))

    neck = tuple(body[1]) if len(body) > 1 else None

    moves = []

    for a, (dx, dy) in enumerate(DELTAS):
        next_pos = (x + dx, y + dy)

        if not (
             0 <= next_pos[0] < game.cfg.w and
             0 <= next_pos[1] < game.cfg.h
        ):
            continue
        if next_pos == neck or next_pos in occupied:
            continue

        moves.append(a)

    if len(moves) == 0:
        moves.append(0)
    
    return moves