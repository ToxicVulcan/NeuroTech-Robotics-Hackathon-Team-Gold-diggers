# walk_forward.py  (FAST version: 10x stepping rate)
# OP3 humanoid in MuJoCo: crouch, lean the body forward, then step forward quickly
# (shift weight onto one foot -> lift the other leg and swing it forward -> put it down -> repeat).
#
# Joint axes in op3.xml:
#   hip_pitch, knee : left = +Y, right = -Y   (so right side uses sign -1)
#   ank_pitch       : opposite of the knee axis -> foot stays flat when ankle = hip + knee
#   hip_roll        : -X on both sides; ank_roll : +X on both sides -> same value on both = foot flat

import time, math
import mujoco, mujoco.viewer

model = mujoco.MjModel.from_xml_path("scene.xml")
data = mujoco.MjData(model)
dt = model.opt.timestep

def act(name):
    """Actuator id for a joint (actuators are named <joint>_act)."""
    return model.actuator(name + "_act").id

# ---------------- Settings (tested for fast walking) ----------------
SPEED = 4.0       # gait cycles per second (one cycle = left step + right step). Was 0.4
STRIDE = 0.15     # hip swing in radians (bigger = longer steps, but less stable when fast)
LIFT = 0.40       # extra knee bend to lift the swinging foot (smaller = faster, more stable)
CROUCH = 0.5      # base knee bend for a stable stance
LEAN = 0.05       # shifts the center of mass FORWARD (radians, try 0.04 to 0.07)
ROLL = 0.06       # side-to-side weight shift onto the standing foot
ROLL_SIGN = -1    # if the robot leans AWAY from the standing foot, change to +1
ROLL_LEAD = 0.2   # weight shift happens slightly BEFORE the foot lifts (fraction of a cycle)

T_SETTLE = 1.0    # seconds with zero command so the robot lands on the floor
T_CROUCH = 2.0    # seconds to ramp smoothly into the crouch
T_RAMP = 3.0      # seconds to fade the stepping in

def gait(phase, amp):
    """Joint targets. phase in [0,1): left leg swings in [0,0.5), right leg in [0.5,1).
    amp 0 = just standing, amp 1 = full stepping."""
    ctrl = {}
    for side, sign, offset in (("l", 1, 0.0), ("r", -1, 0.5)):
        ph = (phase + offset) % 1.0
        swing = ph < 0.5                       # is this leg in the air?
        s = ph * 2 if swing else (ph - 0.5) * 2
        c = math.cos(math.pi * s)

        # Swinging leg moves from behind to in front; standing leg slides back under the body
        hip_swing = STRIDE * c if swing else -STRIDE * c
        lift = math.sin(math.pi * s) if swing else 0.0   # foot height only while swinging

        hip = -CROUCH / 2 - LEAN + amp * hip_swing
        knee = CROUCH + amp * LIFT * lift
        ankle = hip + knee                     # keeps the foot flat (correct sign for OP3)

        ctrl[f"{side}_hip_pitch"] = sign * hip
        ctrl[f"{side}_knee"] = sign * knee
        ctrl[f"{side}_ank_pitch"] = sign * ankle

        # Weight shift: body moves over the standing foot before the other foot lifts.
        # Same value on hip and ankle roll, on both legs.
        roll = ROLL_SIGN * ROLL * amp * math.sin(2 * math.pi * (phase + ROLL_LEAD))
        ctrl[f"{side}_hip_roll"] = roll
        ctrl[f"{side}_ank_roll"] = roll
    return ctrl

phase = 0.0
last_print = -1.0

with mujoco.viewer.launch_passive(model, data) as viewer:
    wall0 = time.time()
    while viewer.is_running():
        t = data.time

        if t > T_SETTLE:
            blend = min(1.0, (t - T_SETTLE) / T_CROUCH)           # smooth crouch, no sudden jump
            t_walk = T_SETTLE + T_CROUCH
            amp = 0.0
            if t > t_walk:
                amp = min(1.0, (t - t_walk) / T_RAMP)             # fade stepping in
                phase = (phase + SPEED * dt) % 1.0                # phase never jumps
            for joint, angle in gait(phase, amp).items():
                data.ctrl[act(joint)] = blend * angle

        mujoco.mj_step(model, data)
        viewer.sync()

        # Debug output twice per second
        if t - last_print >= 0.5:
            last_print = t
            x, y, z, w = data.qpos[0], data.qpos[1], data.qpos[2], data.qpos[3:7]
            up = 1 - 2 * (w[1] ** 2 + w[2] ** 2)                  # 1.0 = upright, 0 = lying down
            status = "FALLEN" if up < 0.6 else "ok"
            print(f"[DEBUG] t={t:5.1f}s  x={x:+.3f}  y={y:+.3f}  height={z:.3f}  upright={up:.2f}  "
                  f"phase={phase:.2f}  {status}")

        # Run at real-time speed
        ahead = data.time - (time.time() - wall0)
        if ahead > 0:
            time.sleep(ahead)
