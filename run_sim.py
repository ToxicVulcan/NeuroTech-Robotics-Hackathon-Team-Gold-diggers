import time
from pathlib import Path
import numpy as np
import mujoco
import mujoco.viewer

#---Loading Robotis OP3 model---

ROOT=Path(__file__).resolve().parent
model_path=ROOT / "scene.xml"
print("directory:", ROOT)
print("model path:", model_path)
print("model exists:", model_path.exists())
model = mujoco.MjModel.from_xml_path(str(ROOT / "scene.xml"))
data=mujoco.MjData(model)
mujoco.mj_forward(model, data)
print("OP3 loaded successfully.")
print("Bodies:", model.nbody, "Joints:", model.njnt, "Actuators:", model.nu )
print("Simulation timestep:", model.opt.timestep)
print("Simulation frequency:", 1.0/model.opt.timestep,"Hz")

#---Actuator Initialization---

for i in range(model.nu):
    joint_id = model.actuator_trnid[i, 0]
    qpos_address = model.jnt_qposadr[joint_id]
    data.ctrl[i] = data.qpos[qpos_address]

#---Actuator Identification---

for i in range(model.nu):
    name=mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
    print(f"{i}: {name}")

head_id=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_ACTUATOR,"head_pan_act")
if head_id==-1:
    raise ValueError("head pan actuator not found")
joint_id=model.actuator_trnid[head_id,0]
qpos_id=model.jnt_qposadr[joint_id]
initial_position=float(data.qpos[qpos_id])
print("head actuator ID:", head_id)
print("initial position:", initial_position)

#---Start---

last_report_time=0.0
last_real_time=time.perf_counter()
with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        start=time.perf_counter()
        if data.time<0.1:
            data.ctrl[head_id]=initial_position+0.25
        else:
            data.ctrl[head_id]=initial_position
        print(f"simulation time: {data.time:.3f} | head target: {data.ctrl[head_id]:.3f}")
        mujoco.mj_step(model, data)
        current_real_time=time.perf_counter()
        if current_real_time - last_real_time >= 1.0:
            print(f"Sim time: {data.time:.2f}s | Real time elapsed: {current_real_time - start:.2f}s")
            last_real_time=current_real_time
        viewer.sync()
        elapsed=time.perf_counter()-start
        remaining=model.opt.timestep-elapsed
        if remaining>0:
            time.sleep(remaining)