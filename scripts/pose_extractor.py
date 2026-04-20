import mujoco
import mujoco.viewer
import time
import numpy as np

xml_path = "assets/scene.xml"
model = mujoco.MjModel.from_xml_path(xml_path)
data = mujoco.MjData(model)

model.opt.gravity[:] = [0, 0, 0]

print("Starting viewer... Press SPACE to pause/unpause physics.")
print("Use the 'Control' tab on the right to move joints.")

with mujoco.viewer.launch_passive(model, data) as viewer:
    
    while viewer.is_running():
        mujoco.mj_step(model, data)
        viewer.sync()
        
        # Every ~2 seconds, print the current array of joint angles
        # This allows you to pose the hand, wait a second, and copy the array!
        if int(time.time() * 10) % 20 == 0:
            # We round to 3 decimals to keep the array clean
            current_pose = np.round(data.qpos, 3)
            print(f"\n--- Current Pose Array ---")
            print(f"[{', '.join(map(str, current_pose))}]")
            
        time.sleep(0.05)