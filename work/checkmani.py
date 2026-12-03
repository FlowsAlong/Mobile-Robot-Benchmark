import gymnasium as gym, mani_skill.envs, numpy as np
from mani_adapter import make_fetch
env=make_fetch()
env.reset(seed=1)
r=env.unwrapped.agent
print(env.action_space, r.controller.action_mapping)
print(r.robot.get_qpos())
a=r.robot._objs[0]
print([(j.name,j.friction,j.damping if hasattr(j,'damping') else '') for j in a.active_joints])
print([l.name for l in a.links])
print([x for x in dir(a) if 'force' in x or 'qf' in x])
print(env.step(env.action_space.sample())[1:4])
