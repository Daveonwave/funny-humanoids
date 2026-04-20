import jax
import jax.numpy as jnp
from brax import envs

class SymmetricWalkerWrapper(envs.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        # IDs of the left and right hips y-coordinate
        self.l_thigh_idx = 4 
        self.r_thigh_idx = 7 

    def step(self, state, action):
        state = self.env.step(state, action)
        # state.pipeline_state holds the raw MuJoCo data (qpos, qvel, etc.)
        qvel = state.pipeline_state.qvel
        
       # Control cost: we penalize large muscle activations to encourage efficiency.
        ctrl_cost = 0.1 * jnp.sum(jnp.square(action))
        
        # Symmetry penalty: we penalize the difference in velocity between left and right thighs.
        l_thigh_vel = qvel[self.l_thigh_idx]
        r_thigh_vel = qvel[self.r_thigh_idx]
        symmetry_penalty = 2.0 * jnp.square(l_thigh_vel + r_thigh_vel)
        
        custom_reward = state.reward - ctrl_cost - symmetry_penalty
        return state.replace(reward=custom_reward)
    
    
class NarutoWalkerWrapper(envs.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        
        # IDs of the right shoulder and elbow
        self.r_shoulder1_idx = 11
        self.r_shoulder2_idx = 12
        self.r_elbow_idx = 13
        
        # IDs of the left shoulder and elbow
        self.l_shoulder1_idx = 14
        self.l_shoulder2_idx = 15
        self.l_elbow_idx = 16
        
        self.desired_pose = {
            'r_shoulder1': -0.4,  
            'r_shoulder2': -0.4,  
            'r_elbow': -0.4,      
            'l_shoulder1': 0.4,  
            'l_shoulder2': 0.4,  
            'l_elbow': -0.4       
        }
        
    def step(self, state, action):
        state = self.env.step(state, action)
        qpos = state.pipeline_state.qpos
        
        ctrl_cost = 0.1 * jnp.sum(jnp.square(action))
        
        # Naruto pose penalty: we penalize the deviation from the desired arm pose.
        r_shoulder1_pos = qpos[self.r_shoulder1_idx]
        r_shoulder2_pos = qpos[self.r_shoulder2_idx]
        r_elbow_pos = qpos[self.r_elbow_idx]
        
        l_shoulder1_pos = qpos[self.l_shoulder1_idx]
        l_shoulder2_pos = qpos[self.l_shoulder2_idx]
        l_elbow_pos = qpos[self.l_elbow_idx]
        
        naruto_penalty = 2.0 * (jnp.square(r_shoulder1_pos - self.desired_pose['r_shoulder1']) + 
                                  jnp.square(r_shoulder2_pos - self.desired_pose['r_shoulder2']) + 
                                  jnp.square(r_elbow_pos - self.desired_pose['r_elbow']) + 
                                  jnp.square(l_shoulder1_pos - self.desired_pose['l_shoulder1']) + 
                                  jnp.square(l_shoulder2_pos - self.desired_pose['l_shoulder2']) + 
                                  jnp.square(l_elbow_pos - self.desired_pose['l_elbow']))
        
        custom_reward = state.reward - ctrl_cost - naruto_penalty
        return state.replace(reward=custom_reward)