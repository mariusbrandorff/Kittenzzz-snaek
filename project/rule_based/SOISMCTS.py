import sys
sys.path.insert(0, '../project')
import gamestate
import math
import random
import copy
from dataclasses import dataclass, field
from contextlib import closing

from typing import Literal
from gamestate import GameState
from blackoutGamestate import BlackoutGameState, LastSeen
from iAgent import IAgent, InfoReturn

from hisss import BattleSnakeGame
from rule_based.hisss_tools import advance, rollout_moves, MOVES, from_battlesnake

@dataclass
# Search tree
class Node:
    parent: "Node" = None
    depth: int = 0
    visits: int = 0 # n(v)
    total: float = 0. # r(v)
    children: dict[int, "Node"] = field(default_factory=dict)  # action -> node # c(v)

    # ISMCTS every child avaliable in the determinization
    availability: int = 0 # n'(v)

# UCB score function
def IS_score(node: Node, C=1.4):
    total = node.total
    visits = node.visits
    availability = node.availability
    return score_function(total, visits, availability, C)

def score_function(total, visits, availability, C): # MCTS uses parent_visits while SO-ISMCTS uses availability
    if visits == 0:
        return float("inf")
    return total/visits + C * math.sqrt(math.log(availability)/visits) #  UCB

def simulat(game: BattleSnakeGame, remaining_horizon: int, rng: random.Random, our_player) -> int:
    to_return = 0
    while not game.is_terminal() and remaining_horizon > 0:
            action = rng.choice(list(MOVES.keys()))
            rewards, _, _ = advance(game, action, our_player, rng)
            to_return += rewards
            remaining_horizon = remaining_horizon - 1
    return to_return

def select(root: Node, game: BattleSnakeGame, horizon: int, our_player, rng: random.Random, C=1.4) -> tuple[Node, int]:
    node = root
    prefix = 0

    #Stop conditions
    def game_terminal():
        return game.is_terminal()
    def reached_horizon():
        return node.depth >= horizon # As long as we have not reached the horizon we keep going

    while (not game_terminal()) and not reached_horizon():
            legal = MOVES # changed from rollout_moves as all actions are legal but not all are safe

            #for action in legal:
            #    if action in node.children:
            #        node.children[action].availability += 1

            #nonexpanded legal actions
            untried = [a for a in legal if a not in node.children]

            if untried: break
            if not node.children: break

            # Select the best child (highest UCB score)
            action, child = max(
                ((a, node.children[a]) for a in legal),
                key=lambda item: IS_score(item[1], C)
            )

            node = child
            rewards, _, _ = advance(game, action, our_player, rng)
            prefix += rewards
        
    return node, prefix
    #return node, 0

def expand(node: Node, game: BattleSnakeGame, horizon: int, rng: random.Random, our_player) -> tuple[Node, float]:
    if game.is_terminal() or node.depth >= horizon:
        return node, 0

    # Finds every child/action that have not yet been explored.

    legal = MOVES
    
    untried_actions = [a for a in legal if a not in node.children]

    if not untried_actions:
        return node, 0

    action = rng.choice(untried_actions)

    # New child node added to as the parent's children
    new_node = Node()
    new_node.parent = node
    new_node.depth = node.depth + 1
    new_node.availability = 1
    node.children[action] = new_node

    rewards, _, _ = advance(game, action, our_player, rng)

    return new_node, rewards
    #return new_node, 0

def backpropagate(node: Node, value):
    current_node = node
    while current_node is not None:
        current_node.visits += 1
        current_node.total += value

        if current_node.parent is not None:
            for sibling in current_node.parent.children.values():
                sibling.availability += 1

        current_node = current_node.parent

def battlesnake_move(state, iterations, rng: random.Random, isBlackout: bool, horizon=40, memory=None): #58
    #print(state["board"].keys())
    game, our_player = from_battlesnake(state)
    with closing(game):
        move = MOVES[SO_ISMCTS(iterations, game, horizon, rng, our_player, isBlackout, memory)]
        print(f"move = {move}")
        return move

"""Information Set MCTS"""
def SO_ISMCTS(n, game, horizon: int, rng, our_player, isBlackout: bool, memory=None):
    if n < 4 or horizon < 1 or game.is_terminal():
        raise ValueError("Search needs a live board, at least four iterations and a positive horizon.")
    
    root = Node()

    for _ in range(n):
        trail = deteminize(game, rng, isBlackout, memory)

        node, determinization_prefix = select(root, trail, horizon, our_player, rng, C=1.4)

        if (not trail.is_terminal()
            and node.depth < horizon
            and any(a not in node.children for a in MOVES)):
            node, determinization_reward = expand(node, trail, horizon, rng, our_player)
        else:
            determinization_reward = 0

        rollout_reward = simulat(trail, horizon-node.depth, rng, our_player)

        total_reward = (determinization_prefix + determinization_reward + rollout_reward)
        
        backpropagate(node, total_reward)
        #backpropagate(node, rollout_reward)

    if not root.children:
        return None
    
    best_child = max(root.children, key=lambda c: root.children[c].visits)

    for action, child in root.children.items():
        print(
            f"Action: {action}, \n"
            f"Visits: {child.visits}, \n"
            f"Reward: {child.total}, \n"
            f"Availability: {child.availability} \n ------"
        )

    return best_child

def deteminize(game, rng, isBlackout: bool, memory):
    if not isBlackout:
        return game.get_copy()

    return deteminized_game(memory, rng)

def deteminized_game(memory, rng):
    state = copy.deepcopy(memory.state)

    for snake in memory.board.snakes:
        raw_snake = next (
            (s for s in state["board"]["snakes"] if s["id"] == snake.id),
            None
        )

        if raw_snake is None:
            continue

        raw_snake["body"] = [
            {"x": segment.value.x, "y": segment.value.y}
            for segment in snake.body
            if segment is not None
        ]

    game, _ = from_battlesnake(state)

    return game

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

class RuleBasedAgent(IAgent):
    def info(self) -> InfoReturn:
        info =  super().info()
        info.color = "#0FF"
        return info
    
    def start_n(self, gamestate: GameState):
        #return super().start(gamestate)
        pass

    def move_n(self, gamestate: GameState) -> Literal['up'] | Literal['right'] | Literal['down'] | Literal['left']:
        return battlesnake_move(
            set_game_state(gamestate), 
            iterations=160, #160
            rng=random.Random(),
            isBlackout=False
        )    

    def end_n(self, gamestate: GameState):
        #return super().end(gamestate)
        pass

    def dry(self):
        return super().dry()

    def start_b(self, gamestate: GameState):
        #return super().start(gamestate)
        pass

    def move_b(self, gamestate: BlackoutGameState) -> Literal['up'] | Literal['right'] | Literal['down'] | Literal['left']:
        return battlesnake_move(
            set_game_state(gamestate), 
            iterations=160, #160
            rng=random.Random(),
            isBlackout=True,
            memory=gamestate
        )  
          

    def end_b(self, gamestate: GameState):
        #return super().end(gamestate)
        pass