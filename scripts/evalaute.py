import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import jax.numpy as jnp
from brax import envs
from brax.training.agents.ppo import train as ppo
from brax.io import model, html
from envs.walking_env import SymmetricWalkerWrapper, NarutoWalkerWrapper

env = envs.get_environment('humanoid', backend='mjx')
env = SymmetricWalkerWrapper(env)
#env = NarutoWalkerWrapper(SymmetricWalkerWrapper(env))

print("Reconstructing neural network architecture...")

make_inference_fn, _, _ = ppo.train(
    environment=env,
    num_timesteps=0, 
    normalize_observations=True,
    episode_length=1000
)

# 3. Load the Trained Brain
model_path = "models/humanoid_walker_20260318_193849.pkl" 
params = model.load_params(model_path)

# Compile the environment and the AI's brain for maximum speed
print("JIT Compiling physics and AI...")
jit_reset = jax.jit(env.reset)
jit_step = jax.jit(env.step)
jit_inference = jax.jit(make_inference_fn(params))

# 4. The Rollout Loop
print("Simulating 1,000 steps of walking...")
rng = jax.random.PRNGKey(42)  # Seed the random number generator
state = jit_reset(rng)
rollout = [state.pipeline_state] # Store the first frame

for i in range(1000):
    rng, act_rng = jax.random.split(rng)
    
    ctrl, _ = jit_inference(state.obs, act_rng)
    #ctrl = jnp.zeros(env.action_size)
    
    state = jit_step(state, ctrl)
    rollout.append(state.pipeline_state)
    
    if state.done:
        print(f"Episode terminated at step {i}! The robot fell over.")
        break

# 5. Render the 3D Webpage
print("Rendering 3D animation to HTML...")
webpage = html.render(env.sys.tree_replace({'opt.timestep': env.dt}), rollout)

with open("renders/humanoid_walking.html", "w") as f:
    f.write(webpage)

