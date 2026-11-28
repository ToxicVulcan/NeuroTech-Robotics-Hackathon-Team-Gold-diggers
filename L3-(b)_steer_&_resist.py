# walk_side_push.py
# OP3 humanoid in MuJoCo: WALK FORWARD while getting SIDEWAYS PUSHES (L3 "resist" sub-level).
#
#   The robot walks straight ahead. Every 4 seconds it gets a sideways punch that changes its
#   speed by 0.2 m/s, alternating LEFT, RIGHT, LEFT, ... It keeps its balance with the ankles and
#   hips (torso tilt + gyro feedback) and steers itself back onto the straight line, without
#   stopping and without falling.
#
#   MODE "demo"  (default): 2 m, slow walk, lasts about 1 minute, ~14 pushes  -> nice to watch
#   MODE "full"           : the competition task, 3 m within 60 s (takes ~30 s), 7 pushes
#
# HOW TO RUN (same folder as scene.xml and op3.xml):
#     python walk_side_push.py                 -> demo (window)
#     python walk_side_push.py full            -> competition 3 m run (window)
#     python walk_side_push.py full --headless -> no window, runs fast, prints PASS/FAIL
#
# IN THE WINDOW (same keys as balance_push.py):
#     Arrow keys  -> extra push: UP forward, DOWN backward, LEFT to its left, RIGHT to its right
#     Backspace / Reset button -> the robot crouches again and the run starts from the beginning
#     A red arrow on the torso shows each push for a moment.
#
# act(), pose(), torso_yaw_deg(), the crouch start and the foot friction are the same as in
# twist_body.py. leg_ik(), Gait and Walker are the tested ones from op3_l3_steer_and_resist.py.

import sys, time, math, contextlib
import numpy as np
import mujoco, mujoco.viewer

model = mujoco.MjModel.from_xml_path("scene.xml")
data = mujoco.MjData(model)
dt = model.opt.timestep

def act(name):
    """Actuator id for a joint (actuators are named <joint>_act)."""
    return model.actuator(name + "_act").id

# ---------------- Choose the run ----------------
MODE = "demo"          # "demo" or "full"   (a command-line argument overrides this)
MODES = {
    #          distance (m), walking speed (m/s), time limit (s)
    "demo": dict(DIST=2.0, SPEED=0.035, LIMIT=90.0),   # ~57 s walk, about 1 minute to watch
    "full": dict(DIST=3.0, SPEED=0.10,  LIMIT=60.0),   # competition: 3 m within 60 s (~30 s)
}

# ---------------- Push settings ----------------
PUSH_DV = 0.2          # sideways speed change of each punch (m/s)
PUSH_EVERY = 4.0       # seconds between punches
FIRST_PUSH = 4.0       # first punch this many seconds after the walk starts
PUSH_SIDE = "alternate"   # "alternate" (left, right, left ...), "left" or "right"
KEY_PUSH_DV = 0.2      # speed change of an arrow-key push (m/s)

# ---------------- Viewing ----------------
PLAYBACK_SPEED = 1.0   # 1.0 = real time, 2.0 = fast-forward x2 (physics is the same)
FPS = 60               # pictures per second drawn in the window

# ---------------- Settings from twist_body.py (unchanged) ----------------
CROUCH = 0.5           # knee bend for a stable stance
START_HEIGHT = 0.28    # robot starts already crouched, dropped from just above the floor
FOOT_FRICTION = 2.0    # grippy feet so they do not slide
FOOT_TORSION = 0.05    # resistance to the foot spinning on the floor

# ---------------- Walking settings (tested) ----------------
STEP_TIME = 0.56       # seconds for one full gait cycle (left step + right step)
DOUBLE_SUPPORT = 0.25  # fraction of the cycle with both feet on the floor
WALK_HEIGHT = 0.185    # hip-to-ankle height while walking (m) -> knees bent
FOOT_LIFT = 0.035      # how high the swing foot is lifted (m)
SWAY = 0.022           # sideways body sway over the standing foot (m)
FOOT_WIDTH = 0.008     # extra sideways gap per foot (m), keeps the feet from touching
FOOT_X = -0.005        # feet slightly behind the hips (m)
LEAN = 0.10            # forward torso lean (rad)
K_PITCH, K_GYRO_PITCH = 0.5, 0.10   # balance feedback: torso pitch angle / pitch rate
K_ROLL, K_GYRO_ROLL = 0.5, 0.10     # balance feedback: torso roll angle / roll rate

# ---------------- Make the feet grip the floor (unchanged) ----------------
FEET = [model.body("l_ank_roll_link").id, model.body("r_ank_roll_link").id]
for g in range(model.ngeom):
    if model.geom_bodyid[g] in FEET and model.geom_contype[g] > 0:
        model.geom_friction[g] = [FOOT_FRICTION, FOOT_TORSION, 0.0001]
        model.geom_condim[g] = 4            # 4 = also resist spinning (torsional friction)

def pose(yaw_cmd, roll_cmd):
    """Joint targets: crouch + same hip_yaw on both legs + same roll on both legs."""
    ctrl = {}
    for side, sign in (("l", 1), ("r", -1)):          # right leg joints are mirrored
        hip = -CROUCH / 2
        knee = CROUCH
        ankle = hip + knee                             # keeps the foot flat (correct sign for OP3)
        ctrl[f"{side}_hip_pitch"] = sign * hip
        ctrl[f"{side}_knee"] = sign * knee
        ctrl[f"{side}_ank_pitch"] = sign * ankle
        ctrl[f"{side}_hip_roll"] = roll_cmd
        ctrl[f"{side}_ank_roll"] = roll_cmd
        ctrl[f"{side}_hip_yaw"] = yaw_cmd
    return ctrl

def torso_yaw_deg(q):
    """Torso heading in degrees: negative = turned RIGHT, positive = turned LEFT."""
    w, x, y, z = q
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))

# ---------------- Leg inverse kinematics ----------------
THIGH, SHANK = 0.11015, 0.11     # hip-pitch -> knee and knee -> ankle-pitch lengths (from op3.xml)
HIP_Y = 0.035                    # hip joints sit 3.5 cm left/right of the body centre
ROLL_X = -0.024                  # hip roll axis sits 2.4 cm behind the hip yaw axis

def leg_ik(side, x, y, z, foot_yaw, body_roll, body_pitch):
    """Joint targets for one leg.
    x, y, z  : wanted ankle position relative to the hip, in a LEVEL frame turned with the body
               (x forward, y left, z up, so z is negative)
    foot_yaw : wanted foot heading relative to the body (rad, + = left)
    body_roll, body_pitch : torso tilt the leg should hold while the foot stays flat."""
    sign = 1 if side == "l" else -1                   # right leg joints are mirrored (like pose())
    # level frame -> body frame (undo torso pitch, then roll)
    c, s = math.cos(body_pitch), math.sin(body_pitch)
    x, z = c * x - s * z, s * x + c * z
    c, s = math.cos(body_roll), math.sin(body_roll)
    y, z = c * y + s * z, -s * y + c * z
    # hip_yaw turns the leg about the yaw axis (which is ROLL_X in front of the roll axis)
    x += ROLL_X
    c, s = math.cos(foot_yaw), math.sin(foot_yaw)
    x, y = c * x + s * y, -s * x + c * y
    x -= ROLL_X
    # roll: lean the leg sideways; pitch: 2-link leg (thigh + shank) in the leg plane
    a = math.atan2(y, -z)
    side_len = math.hypot(y, z)
    d = min(math.hypot(x, side_len), THIGH + SHANK - 1e-4)
    knee = math.pi - math.acos((THIGH**2 + SHANK**2 - d**2) / (2 * THIGH * SHANK))
    hip = -math.atan2(x, side_len) - math.acos((THIGH**2 + d**2 - SHANK**2) / (2 * THIGH * d))
    roll = -a                                          # same roll sign rule as pose()
    return {
        f"{side}_hip_yaw": -foot_yaw,                  # + hip_yaw = foot turns right vs body
        f"{side}_hip_roll": roll,
        f"{side}_ank_roll": roll - body_roll,          # hip_roll = ank_roll -> foot flat
        f"{side}_hip_pitch": sign * hip,
        f"{side}_knee": sign * knee,
        f"{side}_ank_pitch": sign * (hip + knee + body_pitch),   # ankle = hip + knee -> foot flat
    }

# ---------------- Gait (stepping pattern) ----------------
class Gait:
    """Phase 0..0.5: LEFT foot swings, 0.5..1: RIGHT foot swings. A standing foot slides
    backwards under the body at the commanded speed; the swing foot is lifted and placed
    ahead. The body sways sideways over the standing foot."""
    def __init__(self):
        self.phase = 0.0
        self.amp = 0.0          # 0 = standing still, 1 = full steps (ramps smoothly)

    def stance_foot(self, tau, nom, v):
        """Where a standing foot is (relative to the body) tau seconds after mid-stance."""
        vx, vy, wz = v
        px, py = nom[0] - vx * tau, nom[1] - vy * tau
        a = -wz * tau
        c, s = math.cos(a), math.sin(a)
        return c * px - s * py, s * px + c * py, a

    def feet(self, v):
        T, ds = STEP_TIME, DOUBLE_SUPPORT
        t_swing = 0.5 * T * (1 - ds)
        t_stance = T - t_swing
        s0, s1 = ds / 4, 0.5 - ds / 4                  # swing window inside each half cycle
        out = {}
        for side, sign, offset in (("l", 1, 0.0), ("r", -1, 0.5)):
            nom = (FOOT_X, sign * (HIP_Y + FOOT_WIDTH))
            ph = (self.phase - offset) % 1.0
            if s0 <= ph < s1 and self.amp > 0:         # swinging
                k = (ph - s0) / (s1 - s0)
                A = self.stance_foot(t_stance / 2, nom, v)      # lift-off
                B = self.stance_foot(-t_stance / 2, nom, v)     # touch-down
                m = (1 - math.cos(math.pi * k)) / 2
                x, y, yaw = (A[i] + (B[i] - A[i]) * m for i in range(3))
                out[side] = (x, y, FOOT_LIFT * self.amp * math.sin(math.pi * k), yaw, False)
            else:                                      # standing
                tau = ((ph - s1) % 1.0) * T - t_stance / 2
                x, y, yaw = self.stance_foot(tau, nom, v)
                out[side] = (x, y, 0.0, yaw, True)
        sway = SWAY * self.amp * math.sin(2 * math.pi * self.phase)   # + = feet move left = body right
        return out, sway

# ---------------- Walker = gait + balance ----------------
def body_angles():
    w, x, y, z = data.qpos[3:7]
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    return roll, pitch

def upright():
    w = data.qpos[3:7]
    return 1 - 2 * (w[1] ** 2 + w[2] ** 2)            # 1.0 = upright

class Walker:
    def __init__(self):
        self.gait = Gait()
        self.walking = False
        self.cmd = [0.0, 0.0, 0.0]      # wanted forward speed (m/s), sideways (m/s), turn (rad/s)
        self.v = [0.0, 0.0, 0.0]        # smoothed command actually used
        self.t0 = data.time

    def step(self):
        if getattr(self, "turner", None) is not None:   # staged turn in progress
            self.turner.step()
            return
        g = self.gait
        blend = min(1.0, (data.time - self.t0) / 1.0)  # 1 s blend from pose() crouch to walk stance
        # start / stop stepping smoothly (only stop when both feet are down)
        if self.walking:
            g.amp = min(1.0, g.amp + dt / 0.6)
        else:
            g.amp = max(0.0, g.amp - dt / 0.6)
        if g.amp > 0:
            g.phase = (g.phase + dt / STEP_TIME) % 1.0
        else:
            g.phase = 0.0
        # smooth the speed commands (accel limits)
        for i, lim in enumerate((0.4, 0.3, 1.2)):
            e = self.cmd[i] * g.amp - self.v[i]
            self.v[i] += max(-lim * dt, min(lim * dt, e))

        roll, pitch = body_angles()
        gyro = data.qvel[3:6]                           # body angular velocity (body frame)
        feet, sway = g.feet(self.v)
        ctrl = {}
        for side, sign in (("l", 1), ("r", -1)):
            x, y, lift, yaw, standing = feet[side]
            w = 1.0 if standing else 0.0               # balance feedback only on standing legs
            hold_pitch = LEAN - w * (K_PITCH * (pitch - LEAN) + K_GYRO_PITCH * gyro[1])
            hold_roll = -w * (K_ROLL * roll + K_GYRO_ROLL * gyro[0])
            ctrl.update(leg_ik(side, x, y + sway - sign * HIP_Y, -WALK_HEIGHT + lift, yaw,
                               hold_roll, hold_pitch))
        start = pose(0.0, 0.0)
        for joint, angle in ctrl.items():
            data.ctrl[act(joint)] = (1 - blend) * start[joint] + blend * angle

def heading():
    return math.radians(torso_yaw_deg(data.qpos[3:7]))

def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi

def follow_line(walker, p0, line_yaw, speed):
    """Walk along the line through p0 with direction line_yaw. Returns distance done along it."""
    dx, dy = data.qpos[0] - p0[0], data.qpos[1] - p0[1]
    along = dx * math.cos(line_yaw) + dy * math.sin(line_yaw)
    cross = -dx * math.sin(line_yaw) + dy * math.cos(line_yaw)          # + = left of the line
    want_yaw = line_yaw - max(-0.5, min(0.5, 2.0 * cross))              # steer back onto the line
    err = wrap(want_yaw - heading())
    walker.cmd = [speed * max(0.0, 1 - abs(err) / 0.5), 0.0, max(-0.6, min(0.6, 2.0 * err))]
    return along, cross

# ---------------- Start already crouched (same as twist_body.py) ----------------
def reset_robot():
    mujoco.mj_resetData(model, data)
    for joint, angle in pose(0.0, 0.0).items():
        data.qpos[model.joint(joint).qposadr[0]] = angle
        data.ctrl[act(joint)] = angle
    data.qpos[2] = START_HEIGHT
    mujoco.mj_forward(model, data)


# ---------------- Pushes ----------------
TORSO = model.body("body_link").id

class Pusher:
    """A push = an instant change of the whole robot's velocity (same as the competition's
    delta-v). It also remembers the push for drawing the red arrow."""
    def __init__(self):
        self.arrow = None              # (direction xy, time of push)
        self.count = 0
    def push(self, fwd, left, dv):
        y = heading()
        dx = math.cos(y) * fwd - math.sin(y) * left
        dy = math.sin(y) * fwd + math.cos(y) * left
        data.qvel[0] += dx * dv
        data.qvel[1] += dy * dv
        self.arrow = (np.array([dx, dy]), data.time)

def draw_arrow(viewer, pusher):
    """Red arrow pointing the way the robot was pushed (shown 0.5 s)."""
    scn = viewer.user_scn
    scn.ngeom = 0
    if pusher.arrow is None or data.time - pusher.arrow[1] > 0.5:
        return
    d = pusher.arrow[0]
    p = data.xpos[TORSO]
    a = np.array([p[0] - 0.18 * d[0], p[1] - 0.18 * d[1], p[2] + 0.05])
    b = np.array([p[0] - 0.04 * d[0], p[1] - 0.04 * d[1], p[2] + 0.05])
    g = scn.geoms[0]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9),
                        np.array([1.0, 0.1, 0.1, 1.0], dtype=np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.012, a, b)
    scn.ngeom = 1

# ---------------- The run: walk straight, punched sideways every PUSH_EVERY s ----------------
class PushWalk:
    def __init__(self, walker, pusher, mode):
        self.w, self.p = walker, pusher
        self.cfg = MODES[mode]
        self.mode = mode
        self.stage = "wait"; self.result = None; self.pushes = 0
        self.max_off = 0.0; self.along = 0.0; self.cross = 0.0
    def update(self):
        w, t, c = self.w, data.time, self.cfg
        if self.stage == "wait" and t >= 0.5:
            self.p0 = (data.qpos[0], data.qpos[1]); self.yaw0 = heading()
            self.t_start = t; self.next_push = t + FIRST_PUSH
            w.walking = True; self.stage = "walking"
            print(f"[RUN  ] start: walk {c['DIST']:g} m at {c['SPEED']:g} m/s, "
                  f"sideways punch dv={PUSH_DV:g} m/s every {PUSH_EVERY:g} s")
        elif self.stage == "walking":
            self.along, self.cross = follow_line(w, self.p0, self.yaw0, c["SPEED"])
            self.max_off = max(self.max_off, abs(self.cross))
            if t >= self.next_push:
                if PUSH_SIDE == "alternate":
                    d = 1 if self.pushes % 2 == 0 else -1
                else:
                    d = 1 if PUSH_SIDE == "left" else -1
                self.p.push(0, d, PUSH_DV)
                self.pushes += 1; self.next_push += PUSH_EVERY
                print(f"[PUSH ] t={t - self.t_start:5.1f}s  punch #{self.pushes} to the "
                      f"{'LEFT ' if d > 0 else 'RIGHT'} (dv={PUSH_DV:g} m/s)")
            if self.along >= c["DIST"]:
                used = t - self.t_start
                ok = used <= c["LIMIT"]
                self.result = (ok, f"{c['DIST']:g} m in {used:.1f} s (limit {c['LIMIT']:g} s), "
                                   f"{self.pushes} punches, never fell, max {self.max_off*100:.0f} cm off the line")
                w.walking = False; w.cmd = [0.0, 0.0, 0.0]; self.stage = "done"
            elif t - self.t_start > c["LIMIT"]:
                self.result = (False, f"only {self.along:.2f} m in {c['LIMIT']:g} s"); self.stage = "done"
    def status(self):
        return f"walked={self.along:4.2f} m  off-line={self.cross*100:+4.0f} cm  punches={self.pushes}"

def run(mode, viewer=None, keys=None):
    reset_robot()
    walker, pusher = Walker(), Pusher()
    test = PushWalk(walker, pusher, mode)
    print(f"\n========== {mode.upper()}: walk {MODES[mode]['DIST']:g} m with sideways punches ==========")
    last_print, last_draw, last_time = -1.0, 0.0, data.time
    last_wall = time.time()
    wall0, sim0 = time.time(), data.time
    done_at = None
    while True:
        if viewer is not None and not viewer.is_running():
            return test.result
        with (viewer.lock() if viewer is not None else contextlib.nullcontext()):
            # Backspace / Reset button -> crouch again and start the run over
            if viewer is not None and data.time < last_time:
                reset_robot()
                walker, pusher = Walker(), Pusher()
                test = PushWalk(walker, pusher, mode)
                wall0, sim0 = time.time(), data.time
                print("[RESET] robot crouched again, run restarts")
            # arrow keys: 265 = up, 264 = down, 263 = left, 262 = right
            while keys:
                k = keys.pop(0)
                if k == 265: pusher.push(1, 0, KEY_PUSH_DV)
                elif k == 264: pusher.push(-1, 0, KEY_PUSH_DV)
                elif k == 263: pusher.push(0, 1, KEY_PUSH_DV)
                elif k == 262: pusher.push(0, -1, KEY_PUSH_DV)
            if test.result is None:
                test.update()
            walker.step()
            mujoco.mj_step(model, data)
            last_time = data.time
            if upright() < 0.6 and test.result is None:
                test.result = (False, f"FELL at t={data.time:.1f}s")

        if test.result is not None and done_at is None:
            done_at = data.time
            ok, msg = test.result
            print(f"[RESULT] {mode}: {'PASS' if ok else 'FAIL'}  -  {msg}")
            if viewer is None:
                return test.result
            print("[INFO] The robot keeps standing. Backspace = run again, close the window to finish.")
        if done_at is not None and viewer is not None and data.time < done_at:   # reset after the end
            done_at = None

        if viewer is not None and time.time() - last_draw >= 1.0 / FPS:
            draw_arrow(viewer, pusher)
            viewer.sync()                              # draw FPS times a second, not every 2 ms step
            last_draw = time.time()
        t = data.time
        if t - last_print >= 0.5 and done_at is None:  # debug output twice per second
            rtf = (t - last_print) / max(1e-6, time.time() - last_wall) if last_print >= 0 else 0.0
            last_wall, last_print = time.time(), t
            roll, pitch = body_angles()
            print(f"[DEBUG] t={t:5.1f}s  pos=({data.qpos[0]:+.2f}, {data.qpos[1]:+.2f}) m  "
                  f"heading={torso_yaw_deg(data.qpos[3:7]):+6.1f} deg  "
                  f"roll={math.degrees(roll):+5.1f} pitch={math.degrees(pitch):+5.1f}  upright={upright():.2f}  "
                  + (f"speed={rtf:4.2f}x  " if viewer is not None else "") + test.status())
        if viewer is not None:
            # keep to PLAYBACK_SPEED x real time. Sleep only when > 5 ms ahead (Windows sleeps
            # at least ~15 ms, sleeping after every 2 ms step made it crawl)
            ahead = (data.time - sim0) / PLAYBACK_SPEED - (time.time() - wall0)
            if ahead > 0.005:
                time.sleep(ahead)
            elif ahead < -0.2:                         # computer too slow: don't try to catch up
                wall0, sim0 = time.time(), data.time

def main():
    args = [a.lower() for a in sys.argv[1:] if not a.startswith("--")]
    mode = args[0] if args else MODE
    if mode not in MODES:
        print(f"unknown mode {mode!r}, use one of {list(MODES)}"); return
    if "--headless" in sys.argv:
        run(mode)
        return
    keys = []
    def key_callback(keycode):           # called by the viewer: just remember the key
        keys.append(keycode)
    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        run(mode, viewer, keys)

if __name__ == "__main__":
    main()
