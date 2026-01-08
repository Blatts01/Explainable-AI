import gymnasium as gym
from gymnasium import spaces
import numpy as np
import time as t
import os
import shutil 

from PepperoniPizzaEnv import PepperoniPizzaEnvYOLO

class PepperoniPizzaGymEnv(gym.Env):

    metadata = {'render_modes': ['human'], 'render_fps': 1}

    def __init__(self, seed: int = None):
        super().__init__()
        self.env = PepperoniPizzaEnvYOLO()
        self.action_space = gym.spaces.Box(low=-1, high=1, shape=(18,))
        # Define observation space: (81,5)
        self.observation_space = spaces.Box(low=0.0, high=1, shape=(1+self.env.max_pepperonis, 5), dtype=np.float32)
        self.current_action = None
        self.clean_render_dir()

    def clean_render_dir(self):
        self._render_dir = os.path.join(os.getcwd(), 'renders')
        if os.path.exists(self._render_dir):
            shutil.rmtree(self._render_dir)
        os.makedirs(self._render_dir)

    def reset(self, seed: int = None, options: dict = None):
        obs, info = self.env.reset(seed=seed)
        self.current_action = None
        self.clean_render_dir()
        return obs, info

    def step(self, action):
        self.current_action = action
        observation, reward, terminated, truncated, info = self.env.step(action)
        return observation, reward, terminated, truncated, info

    def render(self, mode='human', save_path=None):
        frame_num = len(os.listdir(self._render_dir))
        save_path = os.path.join(self._render_dir if save_path is None else save_path)
        self.env.render_pizza_with_action(self.env.cut_angles, self.env.assigned_slices, save_path=save_path)

    def close(self):
        pass

# -----------------------------
# Demo usage
# -----------------------------
if __name__ == "__main__":
    gym_env = PepperoniPizzaGymEnv(seed=t.time_ns())
    obs, _ = gym_env.reset()
    print("Observation shape:", obs.shape)
    print("Global token:", obs[0])
    
    # Example: assign equal slices (centers evenly spaced, widths = 360/num_people)
    n = gym_env.num_people
    centers = np.linspace(0, 360-360/n, n) + 360/(2*n)
    widths = np.array([360.0/n]*n)
    action = np.concatenate([centers, widths])
    
    obs, reward, done, truncated, info = gym_env.step(action)
    print("Reward for equal slices:", reward)
    print("Per-person area:", info['person_area'])
    gym_env.render(show_slices=True)
