from agent_based.agent import DELTAS, MultiAgentEnv, floodfill
from gamestate import Vector


env = MultiAgentEnv()
for a in range(4):
    env.reset()
    h0 = env._states[0].you.head
    env.step({ag: a for ag in env.agents})
    h1 = env._states[0].you.head
    print(a, (h1.x - h0.x, h1.y - h0.y), "expected", DELTAS[a])


_map = """OOXXX
OOOOX
XXXOO"""
map_set: set[Vector] = set()
lines = _map.splitlines()
for y in range(len(lines)-1, -1, -1):
    line = lines[y]
    for x in range(len(line)):
        if line[x] == "X":
            map_set.add(Vector(x, y))

print([str(x) for x in floodfill(map_set, Vector(3, 2), Vector(5, 3))])
