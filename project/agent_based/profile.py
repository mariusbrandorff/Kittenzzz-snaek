import cProfile, pstats
import numpy as np

from agent_based.agent import MultiAgentEnv

env = MultiAgentEnv()
env.reset()

def run(n=3000):
    for _ in range(n):
        acts = {a: env.action_space(a).sample() for a in env.agents}
        env.step(acts)

cProfile.run("run()", "prof.out")
p = pstats.Stats("prof.out")
p.sort_stats("tottime").print_stats(15)   # where time is actually spent
p.sort_stats("cumtime").print_stats(15)