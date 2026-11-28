import time, math
import mujoco, mujoco.viewer

model = mujoco.MjModel.from_xml_path("scene.xml")
data = mujoco.MjData(model)

def act(name):
    return model.actuator(name + "_act").id

# Walking settings
SPEED = 1.0       # steps per second
STRIDE = 0.25     # hip swing in radians
LIFT = 0.35       # extra knee bend to lift the foot
CROUCH = 0.5      # base knee bend for a stable stance
direction = 1     # 1 = forward, -1 = backward

def gait(t):
    p = 2 * math.pi * SPEED * t * direction
    ctrl = {}
    for side, sign, phase in (("l", 1, 0.0), ("r", -1, math.pi)):
        swing = math.sin(p + phase)
        lift = max(0.0, math.cos(p + phase))
        hip = -CROUCH / 2 - STRIDE * swing
        knee = CROUCH + LIFT * lift
        ankle = -CROUCH / 2 + STRIDE * swing * 0.5
        # Right joints have mirrored axes, so their sign flips
        ctrl[f"{side}_hip_pitch"] = sign * hip
        ctrl[f"{side}_knee"] = sign * knee
        ctrl[f"{side}_ank_pitch"] = sign * ankle
        # Shift weight side to side
        ctrl[f"{side}_hip_roll"] = 0.08 * math.sin(p)
        ctrl[f"{side}_ank_roll"] = -0.08 * math.sin(p)
    # Arms swing opposite to the legs for balance
    ctrl["l_sho_pitch"] = 0.3 * math.sin(p + math.pi)
    ctrl["r_sho_pitch"] = -0.3 * math.sin(p)
    return ctrl

with mujoco.viewer.launch_passive(model, data) as viewer:
    start = time.time()
    while viewer.is_running():
        t = data.time
        # Switch direction every 6 seconds
        direction = 1 if int(t // 6) % 2 == 0 else -1
        # Let the robot settle for 1 second before walking
        if t > 1.0:
            for joint, angle in gait(t - 1.0).items():
                data.ctrl[act(joint)] = angle
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(max(0, model.opt.timestep - (time.time() - start - t)))
