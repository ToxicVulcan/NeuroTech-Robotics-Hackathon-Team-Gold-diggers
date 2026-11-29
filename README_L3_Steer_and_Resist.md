# Level 3 — Steer and Resist (L3 A, B and C)

## 1. Overview

This single Python program combines all three L3 tasks for the ROBOTIS OP3 humanoid in MuJoCo:

- **L3(a) — Follow a course:** walk forward, turn left by 90 degrees, walk forward again, then stop.
- **L3(b) — Walk while resisting sideways pushes:** travel forward while the simulation gives alternating sideways pushes.
- **L3(c) — Walk at the faster commanded speed:** cover the required distance within the shorter time limit.

The script accepts `a`, `b`, `c` or `all` as the scenario argument.

## 2. What the challenge asks for

The hackathon problem statement lists these L3 criteria:

| Part | Required task | Time limit |
|---|---|---:|
| A | Forward 2 m, turn 90° left on the spot, forward 1 m, stop | 90 s |
| B | Walk 3 m while taking a sideways push of Δv = 0.2 m/s every 4 s | 60 s |
| C | Command 0.25 m/s and walk 3 m | 20 s; average 0.15 m/s or more |

The uploaded combined code sets the A/B/C plans and prints a PASS/FAIL result using its own scoring checks. For B, the code's score checks completion within 60 seconds and at least 3 m of travel; for C, it checks reaching the 3 m distance within 20 seconds. It also reports the maximum sideways drift, but its displayed drift is diagnostic rather than a separate pass condition in the current score function.

## 3. How the controller works

Every control update follows this order:

1. **Sense:** read the robot's position, direction, speed and torso orientation from MuJoCo.
2. **Task:** decide whether the current action is walking, turning or stopping.
3. **Speed control:** compare requested forward speed with measured speed and make a small stride adjustment.
4. **Heading control:** compare the desired direction with the direction the robot is facing and adjust the hip-yaw movement.
5. **Balance:** estimate how far the body is moving away from the support area and adjust the legs to bring it back.
6. **Joint targets:** send the calculated hip, knee and ankle targets to the actuators.

The code runs the control update every four physics steps. The comments describe this as a 125 Hz control update for the model's configured timestep.

## 4. The three tasks in plain language

### A. Follow a course

The robot first walks 2 m along its starting direction. It then turns 90 degrees to the left while staying roughly in place. Finally, it walks 1 m in the new direction and settles.

The controller tracks both the distance along the intended path and sideways error. If the robot drifts off the line, it adjusts its heading to point back toward the path.

### B. Resist sideways pushes

The robot walks forward for 3 m. Every 4 seconds, the simulation changes its sideways velocity by 0.2 m/s. The push direction alternates.

The robot must keep walking, correct its balance and return toward its intended path. It should not simply stop whenever it is disturbed.

### C. Faster commanded walk

The robot is asked to walk at a 0.25 m/s command and cover 3 m within 20 seconds. The script uses a speed target and a stride adjustment to help the robot approach the requested speed.

## 5. Physics explained simply

### Centre of mass

The centre of mass (COM) is the point where the robot's weight can be thought of as concentrated. If it moves too far beyond the foot or feet supporting the robot, the robot starts to tip.

### Capture point — “where would the robot need to step?”

The controller calculates a simple balance estimate using the COM position and sideways speed. This estimate is called the lateral capture point in the code. It combines:
- where the COM is now; and
- how far the body may continue moving because it has sideways speed.

This is useful because a robot can be leaning only a little but still be moving quickly enough to fall.

### Speed control

The controller compares requested speed with measured forward speed. If the robot is slower than requested, it can increase stride slightly. If it is too fast, it can reduce stride. The change is limited so the leg motion does not jump suddenly.

### Heading control

The controller compares the direction the robot should face with the direction it is facing. Hip-yaw movement is adjusted to reduce the difference.

### Balance correction

The controller uses a planned side-to-side weight shift and feedback corrections through the leg joints. It also makes a small forward/back correction based on torso pitch.

### Friction

The feet need enough grip to push against the floor. If friction is too low, the robot may slide instead of moving its body. The script increases foot friction and adds resistance to foot twisting in the simulation model.

## 6. Kinematics — how joint movement creates foot movement

The gait function creates joint targets for both legs:
- hip pitch moves the leg forward and backward;
- knee bend lifts the foot during the swing;
- ankle pitch is coordinated with hip and knee so the foot stays approximately level;
- hip roll and ankle roll help shift weight sideways;
- hip yaw helps change the robot's direction.

The combined L3 controller uses this joint-space gait pattern. It is not the same as a full foot-position inverse-kinematics solver. In simple terms, this controller directly creates coordinated joint angles for the walking pattern rather than asking for an arbitrary foot location and solving all joint angles from that location.

## 7. Main settings in the uploaded combined file

| Setting | Meaning |
|---|---|
| `STEP_CYCLE_HZ` | Number of left-right gait cycles per second |
| `CROUCH` | Base knee bend |
| `LIFT` | Extra knee bend to lift the swing foot |
| `STRIDE_NOM` | Normal hip swing used for walking |
| `V_CRUISE` | Main forward speed target |
| `KP_V`, `KI_V` | Speed correction strength |
| `K_YAW`, `K_YAWD` | Heading correction strength |
| `KP_Y` | Sideways balance correction strength |
| `KP_P`, `KD_P` | Forward/back balance correction |
| `PUSH_DV` | Sideways velocity change used for B |
| `PUSH_PERIOD` | Time between B pushes |
| `T_LIMIT` | Time allowed for each scenario |
| `PLAN` | Ordered actions for A, B and C |

The exact values are in the Python file. Tune carefully and keep a record of each change.

## 8. How to run

Place the combined Python file in the same working folder as `scene.xml` and every asset referenced by that XML.

Install the dependencies:

```bash
python -m pip install mujoco
```

Run one scenario with the viewer:

```bash
python "L3-steer_and_resist (a,b,c combines).py" a
python "L3-steer_and_resist (a,b,c combines).py" b
python "L3-steer_and_resist (a,b,c combines).py" c
```

Run all three scenarios in headless mode and print a summary:

```bash
python "L3-steer_and_resist (a,b,c combines).py" all
```

Run one scenario without the viewer:

```bash
python "L3-steer_and_resist (a,b,c combines).py" b --headless
```

Run with a viewer but without real-time pacing:

```bash
python "L3-steer_and_resist (a,b,c combines).py" b --fast
```

## 9. Development errors and what they taught us

These are engineering issues identified during development and code review. They are not claims that every item occurred in every final run.

### Error 1 — Balance feedback was enabled too late

An earlier controller waited 1.5 seconds before gradually enabling feedback. In a walking robot, the first few steps are already a difficult period. If the robot starts to fall before the correction is active, later feedback cannot undo that fall.

**Lesson:** bring balance support in early, and use a gentle ramp rather than leaving the robot unsupported at the beginning.

### Error 2 — Turning balance feedback off when the robot was already tilted

An earlier condition set the feedback strength to zero when the upright score became too low. That removed the correction precisely when the robot needed help.

**Lesson:** do not automatically switch off recovery just because the robot is tilted. Use sensible correction limits and safe recovery behavior instead.

### Error 3 — Continuing the gait while trying to stop

If the walking phase keeps advancing while the controller is supposed to settle, the legs may continue making walking movements after reaching the target.

**Lesson:** stopping is a separate control state. Fade out the foot lift and stride, settle the body, and only then count the final stand.

### Error 4 — Reaching a target too close to the minimum distance

A controller that stops a few centimetres before the nominal target can fail a “at least 3 m” requirement even if the result looks close.

**Lesson:** allow a small distance margin, then judge using the actual measured distance rather than the requested target alone.

### Error 5 — Confusing a visually good walk with a measured pass

A robot can look as if it is walking well but still miss speed, time, distance or drift requirements.

**Lesson:** use the terminal log and the official test script. Record measured distance, completion time, number of pushes and maximum drift.

### Error 6 — Mixing different versions of the walking code

The project contains several walking and resistance versions. They do not all use the same speed, stride, lift or controller structure.

**Lesson:** identify the exact file used for each result. This README describes the combined L3 A/B/C file named in this folder, not the separate standalone L3(b) prototype.

## 10. What to save as evidence

For each part, save:
- a video of the complete task, ideally 60 seconds or less as requested by the challenge;
- the terminal output showing the scenario and PASS/FAIL line;
- measured distance and completion time;
- for B, the number/timing of pushes and maximum sideways drift;
- a short note of any tuning change and why it was made.

Do not claim PASS based only on a visual demonstration. Run the exact official test setup and keep the logs.

## 11. Limitations and assumptions

- The script reads orientation, position and velocity from MuJoCo's model state. It does not define a separate physical accelerometer sensor in this Python file.
- The combined L3 controller estimates COM-related balance information from MuJoCo state. It is not a hardware sensor implementation.
- The combined L3 gait uses coordinated joint targets. The separate L3(b) file contains a `leg_ik()` function, but that does not mean the combined A/B/C file uses that same inverse-kinematics implementation.
- The B score in this combined file does not enforce a maximum drift threshold in its pass/fail condition, even though it reports maximum drift. Compare the log with any additional official judging checks.
- Simulation results depend on the exact scene, robot model, MuJoCo version and test seed.
