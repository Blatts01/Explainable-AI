import os
import torch
import torch.nn as nn
import gymnasium as gym
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from GymEnv import PepperoniPizzaGymEnv

# -----------------------------
# Transformer-based extractor
# -----------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        return x + self.pe[:, : x.size(1), :]

class PepperoniTransformerExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Box, d_model=64, n_heads=4, n_layers=2, mlp_dim=128):
        # observation_space.shape should be (seq_len, feature_dim)
        seq_len, feat_dim = observation_space.shape
        super().__init__(observation_space, features_dim=d_model)
        self.seq_len = seq_len
        self.feat_dim = feat_dim

        # initial projection
        self.input_proj = nn.Linear(feat_dim, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_len=seq_len)

        # small transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, batch_first=True, dim_feedforward=d_model*2, activation='relu')
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # pool and optional MLP
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_dim),
            nn.ReLU(),
            nn.Linear(mlp_dim, d_model),
            nn.ReLU()
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        # observations: (batch, seq_len, feat_dim)
        x = self.input_proj(observations)            # (batch, seq_len, d_model)
        x = self.pos_enc(x)
        x = self.transformer(x)                      # (batch, seq_len, d_model)
        x = x.transpose(1, 2)                        # (batch, d_model, seq_len)
        x = self.pool(x).squeeze(-1)                 # (batch, d_model)
        x = self.mlp(x)
        return x

# -----------------------------
# Environment and model
# -----------------------------
env = PepperoniPizzaGymEnv()
env.reset()

policy_kwargs = dict(
    features_extractor_class=PepperoniTransformerExtractor,
    features_extractor_kwargs=dict(d_model=64, n_heads=4, n_layers=2, mlp_dim=128),
    net_arch=[256, 256],  # larger policy/value heads after features
)

log_dir = "./logs/sac_pepperoni"
os.makedirs(log_dir, exist_ok=True)

model = SAC(
    "MlpPolicy",
    env,
    policy_kwargs=policy_kwargs,
    verbose=1,
    buffer_size=int(1e6),   # large replay buffer
    learning_rate=3e-4,
    batch_size=128,         # tune: 64-256
    tau=0.01,
    gamma=0.99,
    train_freq=1,
    gradient_steps=1,
    tensorboard_log=log_dir,
    seed=42,
)

# Train: prefer many environment steps in sim, then fine-tune on real
total_steps = 200_000  # train in sim; for final real-world runs you'll fine-tune with your 16-sample constraints
model.learn(total_timesteps=total_steps, progress_bar=True)

# Save model
model.save("sac_pepperoni_transformer")
print("Saved model.")
