# walk_fixed.py
# Humanoid walking test for MuJoCo.
# MODE = "stand" -> robot only holds a crouched standing pose (test this FIRST)
# MODE = "walk"  -> robot also walks forward/backward, reversing every SWITCH_EVERY seconds

import time, math
import mujoco, mujoco.viewer

model = mujoco.MjModel.from_xml_path("scene.xml")
data = mujoco.MjData(model)
dt = model.opt.timestep

def act(name):
    """Return the actuator id for a joint name (actuators are named <joint>_act)."""
    return model.actuator(name + "_act").id

# ---------------- Settings (tune these) ----------------
MODE = "stand"      # "stand" or "walk"
SPEED = 0.5         # steps per second (slower = more stable)
STRIDE = 0.20       # hip swing in radians
LIFT = 0.30         # extra knee bend to lift the foot
CROUCH = 0.5        # base knee bend for a stable stance
ROLL = 0.08         # side-to-side weight shift in radians
ROLL_SIGN = 1       # change to -1 if the robot leans AWAY from the standing foot
ROLL_LEAD = 0.6     # shift weight slightly BEFORE the foot lifts (radians of phase)
ARM = 0.3           # arm swing in radians

T_SETTLE = 1.0      # seconds with zero command so the robot drops onto the floor
T_CROUCH = 2.0      # seconds to ramp smoothly into the crouch
AMP_RATE = 0.3      # how fast walking fades in/out (per second)
SWITCH_EVERY = 12.0 # seconds between forward/backward switches

# ---------------- Startup check: actuator types ----------------
for i in range(model.nu):
    name = model.actuator(i).name
    is_position = (model.actuator_biastype[i] == 1)   # 1 = position-type actuator
    kp = model.actuator_gainprm[i][0]
    rng = model.actuator_ctrlrange[i] if model.actuator_ctrllimited[i] else "none"
    kind = "POSITION (ok)" if is_position else "TORQUE (wrong for angle commands!)"
    print(f"[ACT] {name:16s} {kind}  kp={kp:.1f}  ctrlrange={rng}")

# Is the first joint a free joint (needed for height/tilt debug)?
has_free = model.njnt > 0 and model.jnt_type[0] == 0   # 0 = free joint

# ---------------- Pose / gait ----------------
def pose(phase, amp):
    """Joint angle targets. amp = 0 -> standing pose, amp = 1 -> full walking."""
    ctrl = {}
    for side, sign, offset in (("l", 1, 0.0), ("r", -1, math.pi)):
        s = math.sin(phase + offset)
        c = math.cos(phase + offset)
        swing = amp * s                      # forward/back hip swing
        lift = amp * max(0.0, c)             # foot lift (only in the swing half)

        hip = -CROUCH / 2 - STRIDE * swing
        knee = CROUCH + LIFT * lift
        ankle = -(hip + knee)                # keeps the foot flat on the ground

        # Right joints have mirrored axes, so their sign flips
        ctrl[f"{side}_hip_pitch"] = sign * hip
        ctrl[f"{side}_knee"] = sign * knee
        ctrl[f"{side}_ank_pitch"] = sign * ankle

        # Weight shift: peaks just before the left foot lifts, so the body
        # is already over the other foot. Hip and ankle cancel (foot stays flat).
        shift = ROLL_SIGN * ROLL * amp * math.cos(phase + ROLL_LEAD)
        ctrl[f"{side}_hip_roll"] = shift
        ctrl[f"{side}_ank_roll"] = -shift

    # Arms swing opposite to the legs (flip a sign here if they swing the wrong way)
    ctrl["l_sho_pitch"] = -ARM * amp * math.sin(phase)
    ctrl["r_sho_pitch"] = -ARM * amp * math.sin(phase)
    return ctrl

# ---------------- Main loop ----------------
phase = 0.0                 # gait phase, advanced smoothly (never jumps)
amp = 0.0                   # walking amplitude 0..1
cur_dir = 1                 # current walking direction
walk_t0 = T_SETTLE + T_CROUCH
last_print = -1.0

with mujoco.viewer.launch_passive(model, data) as viewer:
    wall0 = time.time()
    while viewer.is_running():
        t = data.time

        if t > T_SETTLE:
            # Blend from zero command to the target pose (no sudden jump)
            blend = min(1.0, (t - T_SETTLE) / T_CROUCH)

            if MODE == "walk" and t > walk_t0:
                want_dir = 1 if int((t - walk_t0) // SWITCH_EVERY) % 2 == 0 else -1
                if want_dir != cur_dir:
                    # Fade out to a standstill, then reverse
                    amp = max(0.0, amp - AMP_RATE * dt)
                    if amp == 0.0:
                        cur_dir = want_dir
                else:
                    amp = min(1.0, amp + AMP_RATE * dt)
                phase += 2 * math.pi * SPEED * cur_dir * dt

            for joint, angle in pose(phase, amp).items():
                data.ctrl[act(joint)] = blend * angle

        mujoco.mj_step(model, data)
        viewer.sync()

        # Debug output twice per second
        if t - last_print >= 0.5:
            last_print = t
            if has_free:
                w, x, y, z = data.qpos[3:7]
                up_z = 1 - 2 * (x * x + y * y)   # 1.0 = upright, 0 = lying down
                status = "FALLEN" if up_z < 0.5 else "ok"
                print(f"[DEBUG] t={t:5.1f}s height={data.qpos[2]:.3f} upright={up_z:.2f} "
                      f"amp={amp:.2f} dir={cur_dir} {status}")
            else:
                print(f"[DEBUG] t={t:5.1f}s amp={amp:.2f} dir={cur_dir}")

        # Run at real-time speed
        ahead = data.time - (time.time() - wall0)
        if ahead > 0:
            time.sleep(ahead)
