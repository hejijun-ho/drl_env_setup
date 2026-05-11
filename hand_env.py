"""
Tetheria Aero Hand - Custom Gymnasium Environment
Task: rotate a cube about the Z axis using tendon-driven control.

Observation (45-dim):
  - 16 joint positions  (all hand joints)
  - 16 joint velocities
  -  7 tendon/sensor readings
  -  3 cube position (xyz)
  -  3 cube angular velocity (xyz)

Action (7-dim, normalised to [-1, 1]):
  - 4 finger tendons
  - 1 thumb CMC abduction
  - 2 thumb tendons
"""

import os
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces

SCENE_XML = os.path.join(
    os.path.dirname(__file__),
    "mujoco_menagerie", "tetheria_aero_hand_open", "scene_with_cube.xml"
)

# Actuator ctrl ranges (from right_hand.xml)
CTRL_RANGES = np.array([
    [0.058520, 0.110387],   # right_index_A_tendon
    [0.058520, 0.110387],   # right_middle_A_tendon
    [0.058520, 0.110387],   # right_ring_A_tendon
    [0.058520, 0.110387],   # right_pinky_A_tendon
    [-0.1,     1.75],       # right_thumb_A_cmc_abd
    [0.026152, 0.038389],   # right_th1_A_tendon
    [0.081568, 0.112138],   # right_th2_A_tendon
], dtype=np.float64)

HAND_JOINT_NAMES = [
    "right_index_mcp_flex", "right_index_pip", "right_index_dip",
    "right_middle_mcp_flex", "right_middle_pip", "right_middle_dip",
    "right_ring_mcp_flex", "right_ring_pip", "right_ring_dip",
    "right_pinky_mcp_flex", "right_pinky_pip", "right_pinky_dip",
    "right_thumb_cmc_abd", "right_thumb_cmc_flex",
    "right_thumb_mcp", "right_thumb_ip",
]

SENSOR_NAMES = [
    "len_if", "len_mf", "len_rf", "len_pf",
    "len_th1", "len_th2", "len_th_abd",
]

N_JOINTS  = len(HAND_JOINT_NAMES)   # 16
N_SENSORS = len(SENSOR_NAMES)       # 7
N_ACTS    = CTRL_RANGES.shape[0]    # 7
OBS_DIM   = N_JOINTS + N_JOINTS + N_SENSORS + 3 + 3   # 45


class AeroHandEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(self, render_mode=None, max_episode_steps=500,
                 reward_type="spin"):
        super().__init__()
        self.render_mode       = render_mode
        self.max_episode_steps = max_episode_steps
        self.reward_type       = reward_type
        self._step             = 0

        self.model = mujoco.MjModel.from_xml_path(SCENE_XML)
        self.data  = mujoco.MjData(self.model)

        def _scalar(x):
            return np.asarray(x).flat[0]

        # Joint qpos / qvel addresses
        self._jnt_qadr = np.array(
            [_scalar(self.model.joint(n).qposadr) for n in HAND_JOINT_NAMES], dtype=int
        )
        self._jnt_vadr = np.array(
            [_scalar(self.model.joint(n).dofadr) for n in HAND_JOINT_NAMES], dtype=int
        )

        # Sensor addresses
        self._sensor_adr = np.array(
            [_scalar(self.model.sensor(n).adr) for n in SENSOR_NAMES], dtype=int
        )

        # Cube freejoint qpos / qvel slices
        cube_qadr = _scalar(self.model.joint("cube_joint").qposadr)
        cube_vadr = _scalar(self.model.joint("cube_joint").dofadr)
        self._cube_pos_slice    = slice(cube_qadr,     cube_qadr + 3)
        self._cube_angvel_slice = slice(cube_vadr + 3, cube_vadr + 6)

        # Action decode helpers
        self._act_lo = CTRL_RANGES[:, 0]
        self._act_hi = CTRL_RANGES[:, 1]

        # Spaces
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(N_ACTS,), dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32
        )

        # Keyframe
        key_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        self._home_qpos = self.model.key_qpos[key_id].copy()
        self._home_ctrl = self.model.key_ctrl[key_id].copy()

        self._renderer = None
        self._viewer   = None

    # ------------------------------------------------------------------
    def _get_obs(self):
        jpos    = self.data.qpos[self._jnt_qadr]
        jvel    = self.data.qvel[self._jnt_vadr]
        sensors = self.data.sensordata[self._sensor_adr]
        cube_pos    = self.data.qpos[self._cube_pos_slice]
        cube_angvel = self.data.qvel[self._cube_angvel_slice]
        return np.concatenate(
            [jpos, jvel, sensors, cube_pos, cube_angvel], dtype=np.float32
        )

    def _decode_action(self, action):
        a = np.clip(action, -1.0, 1.0)
        return self._act_lo + 0.5 * (a + 1.0) * (self._act_hi - self._act_lo)

    def _compute_reward(self, action):
        cube_pos    = self.data.qpos[self._cube_pos_slice]
        cube_angvel = self.data.qvel[self._cube_angvel_slice]

        if self.reward_type == "spin":
            r_spin   =  1.0 * cube_angvel[2]
            r_action = -1.0 * float(np.mean(np.square(action)))
            return float(r_spin + r_action)

        elif self.reward_type == "grasp":
            target = np.array([0.15, 0.0, 0.05])
            r_dist = -np.linalg.norm(cube_pos - target)
            r_vel  = -0.1 * float(np.linalg.norm(cube_angvel))
            return float(r_dist + r_vel)

        return 0.0

    def _is_terminated(self):
        cube_z = self.data.qpos[self._cube_pos_slice][2]
        return bool(cube_z < -0.1)

    # ------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        self.data.qpos[:] = self._home_qpos
        self.data.ctrl[:] = self._home_ctrl

        rng = np.random.default_rng(seed)
        self.data.qpos[self._cube_pos_slice] += rng.uniform(-0.005, 0.005, 3)

        mujoco.mj_forward(self.model, self.data)
        self._step = 0
        return self._get_obs(), {}

    def step(self, action):
        self.data.ctrl[:] = self._decode_action(action)
        mujoco.mj_step(self.model, self.data)
        self._step += 1

        obs        = self._get_obs()
        reward     = self._compute_reward(action)
        terminated = self._is_terminated()
        truncated  = self._step >= self.max_episode_steps

        if terminated:
            reward -= 100.0

        return obs, reward, terminated, truncated, {}

    def render(self):
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, height=480, width=640)
            self._renderer.update_scene(self.data, camera="side")
            return self._renderer.render()
        if self.render_mode == "human":
            if self._viewer is None:
                import mujoco.viewer
                self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self._viewer.sync()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
