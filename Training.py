"""
Training script for PepperoniPizzaGymEnv with Attention-based PPO
- 1 attention head, 32D embedding
- PPO from stable-baselines3
- TensorBoard logging for training visualization
- Saves pizza render as PNG instead of plt.show() (headless friendly)
"""

import os
import torch
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.env_util import make_vec_env
import matplotlib.pyplot as plt
import time as t
# -----------------------------
# Import your gym environment
# -----------------------------
from GymEnv import PepperoniPizzaGymEnv

# -----------------------------
# Custom attention-based feature extractor
# -----------------------------
class PepperoniAttentionExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Box, embedding_dim: int = 32):
        super().__init__(observation_space, features_dim=embedding_dim)
        seq_len, feature_dim = observation_space.shape
        self.embedding = torch.nn.Linear(feature_dim, embedding_dim)
        self.attention = torch.nn.MultiheadAttention(embed_dim=embedding_dim, num_heads=1, batch_first=True)
        self.pool = torch.nn.AdaptiveAvgPool1d(1)  # pool over sequence

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        x = self.embedding(observations)  # (batch, seq_len, 32)
        attn_output, _ = self.attention(x, x, x)
        attn_output = attn_output.transpose(1,2)  # (batch, 32, seq_len)
        pooled = self.pool(attn_output).squeeze(-1)  # (batch, 32)
        return pooled

# -----------------------------
# Headless pizza renderer for saving
# -----------------------------
def save_pizza_render(env, step, output_dir="renders"):
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"pizza_step_{step:05d}.png")
    env.render(save_path=path)
    return os.path

# -----------------------------
# Create vectorized environment
# -----------------------------
env = PepperoniPizzaGymEnv()
env.reset()

# -----------------------------
# PPO model with custom attention
# - Output layer must produce 18 float values for action space (18,)
# -----------------------------
policy_kwargs = dict(
    features_extractor_class=PepperoniAttentionExtractor,
    features_extractor_kwargs=dict(embedding_dim=32),
    net_arch=[128, 128]  # MLP after attention (increased for 18 outputs)
)

# TensorBoard log directory
log_dir = "./logs/ppo_pepperoni"
os.makedirs(log_dir, exist_ok=True)

model = PPO("MlpPolicy", env, policy_kwargs=policy_kwargs,
            verbose=1, batch_size=32, n_steps=128, learning_rate=3e-4, 
            seed=42, tensorboard_log=log_dir)

# TensorBoard callback for logging
#tensorboard_callback = TensorBoardCallback(verbose=1)

# -----------------------------
# Training loop with render snapshots
# -----------------------------
total_steps = 10000
render_interval = 1000
reward_history = []

print(f"Starting training for {total_steps} steps...")
print(f"Action space: {env.action_space}")
print(f"TensorBoard logs saved to: {log_dir}")

model.learn(total_timesteps=total_steps, 
            progress_bar=True, reset_num_timesteps=True)

# Collect rewards during final evaluation
obs, info = env.reset()
for step in range(render_interval):
    action, _states = model.predict(obs, deterministic=False)
    observation, reward, terminated, truncated, info = env.step(action)
    reward_history.append(float(reward))
    
    if (step + 1) % render_interval == 0:
        save_pizza_render(env, step + 1)
        print(f"Step {step + 1}: reward={reward:.3f}, saved render.")

# Print final statistics
print(f"\nFinal average reward: {np.mean(reward_history):.3f}")
print(f"Final reward std: {np.std(reward_history):.3f}")

# -----------------------------
# Save trained model
# -----------------------------
model_path = "ppo_pepperoni_attention"
model.save(model_path)
print(f"\nModel saved to {model_path}")
print(f"View training with: tensorboard --logdir={log_dir}")
