import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import wandb
from brax import envs
from brax.training.agents.ppo import train as ppo
from brax.io import model
import datetime

from envs.walking_env import SymmetricWalkerWrapper, NarutoWalkerWrapper

wandb.init(
    project="humanoid-walker",
    name=f"ppo-baseline-{datetime.datetime.now().strftime('%m%d_%H%M')}",
    config={
        "env_name": "humanoid",
        "algo": "PPO",
        "num_timesteps": 10_000,
        "num_envs": 2048,
        "learning_rate": 3e-4
    },
    mode="disabled" # Set to "disabled" to turn off Wandb logging during testing
)

env_name = 'humanoid'
env = envs.get_environment(env_name=env_name, backend='mjx')
env = NarutoWalkerWrapper(SymmetricWalkerWrapper(env))

def progress_callback(num_steps, metrics):
    print(f"Step: {num_steps}, Reward: {metrics['eval/episode_reward']:.2f}")
    wandb.log(metrics, step=num_steps)

print("Starting JAX compilation for Brax (PPO) + MJX (Physics)...")

make_inference_fn, params, _ = ppo.train(
    environment=env,
    num_timesteps=wandb.config.num_timesteps, 
    num_evals=20, # Increased this to 20 so Wandb updates the charts more frequently!
    reward_scaling=0.1,
    episode_length=1000,
    normalize_observations=True,
    action_repeat=1,
    unroll_length=20,
    num_minibatches=32,
    num_updates_per_batch=8,
    discounting=0.99,
    learning_rate=wandb.config.learning_rate,
    entropy_cost=1e-3,
    num_envs=wandb.config.num_envs,            
    batch_size=1024,
    seed=0,
    progress_fn=progress_callback,
    kl_target=0.01
)

# 3. Save the model locally AND upload it to Wandb
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
model_path = f"models/local_model-humanoid_walker_{timestamp}.pkl"
model.save_params(model_path, params)

# Upload the final brain file as an "Artifact" so you never lose it
artifact = wandb.Artifact(name="humanoid_ppo_weights", type="model")
artifact.add_file(model_path)
wandb.log_artifact(artifact)

wandb.finish()