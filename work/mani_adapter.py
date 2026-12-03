from dataclasses import replace
from unittest.mock import patch
from sapien.wrapper.urdf_loader import URDFLoader
import gymnasium as gym
import mani_skill.envs
from mani_skill.envs import sapien_env

def make_fetch():
    select = sapien_env.parse_sim_and_render_backend
    def physics_only(sim_backend, render_backend):
        return replace(select(sim_backend, render_backend), render_device=None, render_backend="none")
    build = URDFLoader._build_link
    def collisions_and_inertia(loader, link, builder):
        link.visuals.clear()
        return build(loader, link, builder)
    with patch.object(URDFLoader, "_build_link", collisions_and_inertia), patch.object(sapien_env, "parse_sim_and_render_backend", physics_only), patch.object(sapien_env.render_utils, "can_render", lambda device: False):
        return gym.make("Empty-v1", robot_uids="fetch", sim_backend="cpu", render_backend="none",
                        obs_mode="state", control_mode="pd_joint_pos",sim_config=dict(control_freq=20))
