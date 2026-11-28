
import mujoco
import mujoco.viewer
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "scene.xml"

model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
data = mujoco.MjData(model)
# Prevent rotation around the vertical axis
data.qvel[5] = 0

actuator_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_ACTUATOR,
    "l_hip_pitch_act"
)

if actuator_id == -1:
    raise ValueError("Actuator not found")

with mujoco.viewer.launch_passive(model, data) as viewer:
    start = time.time()

    while viewer.is_running():
        elapsed = time.time() - start

        # Alternate between two joint positions
        data.ctrl[actuator_id] = 0.25 if int(elapsed / 2) % 2 == 0 else -0.25

        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)
