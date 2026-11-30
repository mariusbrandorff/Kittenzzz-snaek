from agent_based.agent import DELTAS, MultiAgentEnv


env = MultiAgentEnv()
for a in range(4):
    env.reset()
    h0 = env._states[0].you.head
    env.step({ag: a for ag in env.agents})
    h1 = env._states[0].you.head
    print(a, (h1.x - h0.x, h1.y - h0.y), "expected", DELTAS[a])