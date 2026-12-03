import robosuite as suite
env=suite.make('Lift',robots='PandaOmron',has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False,hard_reset=False,initialization_noise=None)
env.reset()
r=env.robots[0]
print(env.action_dim,r.composite_controller._action_split_indexes)
print(env.sim.model.joint_names, env.sim.model.body_names)
print(env.step(env.action_spec[0]*0)[1:3])
