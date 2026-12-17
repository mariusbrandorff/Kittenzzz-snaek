import sys
sys.path.insert(0, '../project')
import gamestate
import math
import random
from dataclasses import dataclass, field
from contextlib import closing

from typing import Literal
from gamestate import GameState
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
def score(node: Node, C=1.4):
    total = node.total
    visits = node.visits
    parent_visits = node.parent.visits
    return score_function(total, visits, parent_visits, C)
    
def IS_score(node: Node, C=1.4):
    total = node.total
    visits = node.visits
    availability = node.availability
    return score_function(total, visits, availability, C)

def score_function(total, visits, parent_visits, C): # MCTS uses parent_visits while SO-ISMCTS uses availability
    if visits == 0:
        return float("inf")
    return total/visits + C * math.sqrt(math.log(parent_visits)/visits) #  UCB = W/N + C × √(ln(P)/N)
    

def selection(root: Node, game: BattleSnakeGame, horizon: int, our_player, rng: random.Random, C=1.4) -> tuple[Node, int]:
    node = root
    prefix = 0

    #Stop conditions
    def game_terminal():
        return game.is_terminal()
    def reached_horizon():
        return node.depth >= horizon # As long as we have not reached the horizon we keep going

    while (not game_terminal()) and not reached_horizon():
            legal = rollout_moves(game, our_player)

            #nonexpanded legal actions
            untried = [a for a in legal if a not in node.children]

            if untried: break
            if not node.children: break

            # Select the best child (highest UCB score)
            action, child = max(
                ((a, node.children[a]) for a in legal),
                key=lambda item: score(item[1], C)
            )

            node = child
            rewards, _, _ = advance(game, action, our_player, rng)
            prefix += rewards
        
    return node, prefix

def exploration(node: Node, game: BattleSnakeGame, horizon: int, rng: random.Random, our_player) -> tuple[Node, float]:
    if game.is_terminal() or node.depth >= horizon:
        return node, 0

    # Finds every child/action that have not yet been explored.

    legal = rollout_moves(game, our_player)
    untried_actions = [a for a in legal if a not in node.children]

    if not untried_actions:
        return node, 0

    action = rng.choice(untried_actions)

    # New child node added to as the parent's children
    new_node = Node()
    new_node.parent = node
    new_node.depth = node.depth + 1
    node.children[action] = new_node

    rewards, _, _ = advance(game, action, our_player, rng)

    return new_node, rewards

def simulation(game: BattleSnakeGame, remaining_horizon: int, rng: random.Random, our_player) -> int:
    to_return = 0
    while not game.is_terminal() and remaining_horizon > 0:
            eligible_moves = rollout_moves(game, our_player)
            action = rng.choice(eligible_moves)
            rewards, _, _ = advance(game, action, our_player, rng)
            to_return += rewards
            remaining_horizon = remaining_horizon - 1
    return to_return

def backpropagation(node: Node, value: int):
    current_node = node
    while current_node != None:
        current_node.visits += 1
        current_node.total += value
        current_node = current_node.parent

def search(game: BattleSnakeGame, iterations, rng, our_player, horizon):
    if iterations < 4 or horizon < 1 or game.is_terminal():
        raise ValueError("Search needs a live board, at least four iterations and a positive horizon.")
    root = Node()
    total = 0
    for _ in range(iterations):
        with closing(game.get_copy()) as trial:
            node, prefix = selection(root, trial, horizon, our_player, rng)
            leaf, reward = exploration(node, trial, horizon, rng, our_player)
            tail = simulation(trial, horizon-leaf.depth, rng, our_player)
            backpropagation(leaf, prefix + reward + tail)

            print(f"iteration, total reward = {iterations}, {prefix + reward + tail}" )

            for action, child in root.children.items():
                print(
                    f"Action: {MOVES[action]},\n"
                    f"Visits: {child.visits},\n"
                    f"Total: {child.total:.3f},\n"
                    f"Average: {child.total / child.visits:.3f}, "
                )
                if child.total > total:
                    total = child.total

    print(f"Final total: {total}")
    return max(root.children, key=lambda a: root.children[a].total / root.children[a].visits)

    
def battlesnake_move(state, iterations, rng: random.Random, horizon=20): #58
    
    game, our_player = from_battlesnake(state)
    with closing(game):
        move = MOVES[search(
            game, 
            iterations, 
            rng,
            our_player,
            horizon
        )]
        #move = MOVES[ISMCTS(iterations, game, horizon, rng, our_player)]
        print(f"move = {move}")
        return move

"""Information Set MCTS"""
"""
def ISMCTS(n, game: BattleSnakeGame, horizon: int, rng, our_player,):
    if n < 4 or horizon < 1 or game.is_terminal():
        raise ValueError("Search needs a live board, at least four iterations and a positive horizon.")
    root = Node()

    for _ in range(n):
        determinization_0 = random.choice(game)
        trail = determinization_0.get_copy()
        node, determinization_prefix = IS_selection(root, trail, horizon, our_player, rng, C=1.4)

        if (not trail.is_terminal()
            and node.depth < horizon
            and any(a not in node.children for a in MOVES)):
            node, determinization_reward = IS_exploration(node, trail, horizon, rng, our_player)
        else:
            determinization_reward = 0

        rollout_reward = simulation(trail, horizon-node.depth, rng, our_player)

        total_reward = determinization_prefix + determinization_reward + rollout_reward
        
        IS_backpropagate(node, total_reward)

    if not root.children:
        return None
    
    best_child = max(root.children, key=lambda c: c.visits)

    return best_child


def IS_selection(root: Node, game: BattleSnakeGame, horizon: int, our_player, rng: random.Random, C=1.4) -> tuple[Node, int]:
    node = root
    prefix = 0

    #Stop conditions
    def game_terminal():
        return game.is_terminal()
    def reached_horizon():
        return node.depth >= horizon # As long as we have not reached the horizon we keep going

    while (not game_terminal()) and not reached_horizon():
            legal = MOVES # changed from rollout_moves as all actions are legal but not all are safe

            for action in legal:
                if action in node.children:
                    node.children[action].availability += 1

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

def IS_exploration(node: Node, game: BattleSnakeGame, horizon: int, rng: random.Random, our_player) -> tuple[Node, float]:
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

def IS_backpropagate(node: Node, value):
    current_node = node
    while current_node is not None:
        current_node.visits += 1
        current_node.total += value
        #legal = MOVES

        #for action in legal:
         #   if action in current_node.children:
          #      current_node.children[action].availability += 1

        current_node = current_node.parent

"""

class RuleBasedAgent(IAgent):
    def info(self) -> InfoReturn:
        info =  super().info()
        info.color = "#0FF"
        return info
    
    def start(self, gamestate: GameState):
        return super().start(gamestate)

    def move(self, gamestate: GameState) -> Literal['up'] | Literal['right'] | Literal['down'] | Literal['left']:
        return battlesnake_move(
            gamestate.raw_state, 
            iterations=60, #160
            rng=random.Random()
        )    

    def end(self, gamestate: GameState):
        return super().end(gamestate)

    def dry(self):
        return super().dry()