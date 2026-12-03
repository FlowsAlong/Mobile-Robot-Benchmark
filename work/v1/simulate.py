"""Generate all trajectories and the separate scoring manifest."""
import csv
import math
from pathlib import Path
import numpy as np
from protocol import HZ, SECONDS, episodes, wear, base_command

class Robo:
    def __init__(self, payload, seed):
        import mujoco
        import robosuite as suite
        from robosuite.controllers import load_composite_controller_config
        config = load_composite_controller_config(robot="PandaOmron")
        config["body_parts"]["right"] = dict(type="JOINT_POSITION", input_type="absolute",
                                             kp=150, interpolation=None, gripper=dict(type="GRIP"))
        self.env = suite.make("Lift", robots="PandaOmron", controller_configs=config,
                              has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
                              control_freq=20, initialization_noise=None, seed=seed)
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

    def step(self, target, base_action, resistance):
        d = self.data
        d.qfrc_applied[self.idx] = -resistance * math.tanh(d.qvel[self.idx] / 0.1)
        a = np.zeros(self.env.action_dim)
        a[:7] = target
        start, _ = self.env.robots[0].composite_controller._action_split_indexes["base"]
        a[start] = base_action
        self.env.step(a)
        return d.qpos[self.arm[3]], d.qvel[self.idx], d.qpos[self.base], d.qfrc_actuator[self.idx]


def generate():
    folder = Path("data")
    folder.mkdir(exist_ok=True)
    with (folder/"observations.csv").open("w",newline="") as obs, (folder/"manifest.csv").open("w",newline="") as truth:
        writer = csv.writer(obs)
        writer.writerow(["episode","step","time_s","target_rad","angle_rad","speed_rad_s","torque_Nm","base_forward_m","base_command"])
        manifest = None
        for case in episodes():
            if manifest is None:
                manifest = csv.DictWriter(truth,fieldnames=list(case))
                manifest.writeheader()
            manifest.writerow(case)
            sim = Robo(case["payload_kg"],case["seed"])
            rng = np.random.default_rng(case["seed"])
            phase = rng.uniform(0,2*math.pi)
            for k in range(HZ*SECONDS):
                t = k/HZ
                target = sim.rest.copy()
                target[3] += 0.30 * math.sin(math.pi*t)
                action = base_command(t,case["motion"],phase)
                resistance = 0.4+0.024*(case["temp_C"]-20)+wear(t,case)
                q,v,x,torque = sim.step(target,action,resistance)
                observed = torque + rng.normal(0,0.08)
                assert np.isfinite([q,v,x,observed]).all()
                writer.writerow([case["episode"],k,(k+1)/HZ,target[3],q,v,observed,x,action])
            sim.env.close()
            print(case["episode"],flush=True)

if __name__ == "__main__":
    generate()
