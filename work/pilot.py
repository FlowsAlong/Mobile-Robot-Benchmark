"""Run with the desired backend name (robosuite or maniskill) and a CSV output path."""
import csv
import itertools
import math
import sys
import numpy as np

DT = 0.05
N = 160

class Robo:
    def __init__(self, payload):
        import mujoco
        import robosuite as suite
        from robosuite.controllers import load_composite_controller_config
        config = load_composite_controller_config(robot="PandaOmron")
        config["body_parts"]["right"] = dict(type="JOINT_POSITION", input_type="absolute",
                                             kp=150, interpolation=None, gripper=dict(type="GRIP"))
        self.env = suite.make("Lift", robots="PandaOmron", controller_configs=config,
                              has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
                              control_freq=20, initialization_noise=None, seed=17)
        self.env.reset()
        self.model = m = self.env.sim.model._model
        self.data = d = self.env.sim.data._data
        self.idx = m.joint("robot0_joint4").dofadr.item()
        self.arm = [m.joint(f"robot0_joint{j}").qposadr.item() for j in range(1, 8)]
        self.base = m.joint("mobilebase0_joint_mobile_forward").qposadr.item()
        link = m.body("gripper0_right_right_gripper")
        link.mass[0] += payload
        link.inertia[:] += 0.4 * payload * 0.04**2  # centered solid sphere
        mujoco.mj_setConst(m, mujoco.MjData(m))
        self.env.sim.forward()
        self.rest = d.qpos[self.arm].copy()

    def step(self, target, moving, time, resistance):
        d = self.data
        d.qfrc_applied[self.idx] = -resistance * math.tanh(d.qvel[self.idx] / 0.1)
        a = np.zeros(self.env.action_dim)
        a[:7] = target
        start, _ = self.env.robots[0].composite_controller._action_split_indexes["base"]
        a[start] = moving * 0.52 * math.sin(math.pi * time)
        self.env.step(a)
        return d.qpos[self.arm[3]], d.qvel[self.idx], d.qpos[self.base], d.qfrc_actuator[self.idx]

class Mani:
    def __init__(self, payload):
        from mani_adapter import make_fetch
        self.env = make_fetch()
        self.env.reset(seed=17)
        agent = self.env.unwrapped.agent
        self.robot = robot = agent.robot._objs[0]
        agent.reset(agent.keyframes["rest"].qpos)
        agent.controller.reset()
        names = [j.name for j in agent.robot.active_joints]
        self.arm = [names.index(n) for n in agent.arm_joint_names]
        self.idx = self.arm[3]
        self.base = names.index("root_x_axis_joint")
        self.rest = robot.qpos[self.arm].copy()
        self.mapping = agent.controller.action_mapping
        # Fetch position control normally disables link gravity as compensation.
        # Restore physical gravity so the wrist payload loads the arm.
        for body in robot.links:
            body.disable_gravity = False
        link = agent.robot.links_map["gripper_link"]._objs[0]
        link.mass += payload
        link.inertia = link.inertia + 0.4 * payload * 0.04**2

    def step(self, target, moving, time, resistance):
        robot = self.robot
        forces = np.zeros(robot.dof, dtype=np.float32)
        forces[self.idx] = -resistance * math.tanh(robot.qvel[self.idx] / 0.1)
        robot.qf = forces
        a = np.zeros(self.env.action_space.shape, dtype=np.float32)
        lo, hi = self.mapping["arm"]
        a[...,lo:hi] = target
        lo, _ = self.mapping["base"]
        a[...,lo] = moving * 0.2 * math.sin(math.pi * time)
        self.env.step(a)
        return robot.qpos[self.idx], robot.qvel[self.idx], robot.qpos[self.base], ""

def main(backend, output):
    simulator = {"robosuite": Robo, "maniskill": Mani}[backend]
    with open(output, "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["repeat","temperature_C","payload_kg","base_moving","wear","time_end_s",
                         "wear_fraction_at_step_start","target_rad","angle_rad","speed_rad_s",
                         "base_forward_m","actuator_Nm"])
        conditions = list(itertools.product([25,45], [0,1], [0,1], [0,1]))
        for run,(temp, mass, moving, wear) in enumerate(conditions + [conditions[-1]]):
            sim = simulator(mass)
            for k in range(N):
                t = k * DT
                fraction = wear * np.clip((t-2)/5, 0, 1)
                target = sim.rest.copy()
                target[3] += 0.30 * math.sin(math.pi*t)
                # Illustrative thermal friction offset, independent of mechanical wear.
                resistance = 0.3 + (temp-25)*0.03 + 2*fraction
                result = sim.step(target, moving, t, resistance)
                assert np.isfinite(result[:3]).all()
                writer.writerow([int(run == len(conditions)),temp,mass,moving,wear,(k+1)*DT,
                                 fraction,target[3],*result])
            sim.env.close()
            print(run+1, temp,mass,moving,wear,flush=True)

if __name__ == "__main__":
    main(*sys.argv[1:])
