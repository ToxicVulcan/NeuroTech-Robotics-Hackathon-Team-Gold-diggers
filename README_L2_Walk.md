# Level 2 — Walk Forward (L2)

## 1. Purpose

This file creates a repeating forward-walking motion for the ROBOTIS OP3 humanoid in MuJoCo. It is the **L2-walk** file, not the separate “rag walk” file. The rag-walk version was supplied only as a reference and is not the code documented here.

The current `L2-walk.py` is a basic gait demonstration: it places the robot in a crouched starting pose, alternates the legs, and prints basic position and upright-status information. It is useful for understanding and tuning the walking pattern.

## 2. What the challenge asks for

The hackathon problem statement specifies the following L2 target:

- Commanded forward speed: **0.10 m/s**.
- Walk **3 m within 40 seconds**.
- Sideways drift must be no more than **0.30 m**.
- At least **5 steps per foot**.
- No shuffling, sliding or hopping.
- At the end, stop and stand still for **5 seconds**.

These are the judging requirements. They should not be confused with what the current short gait-demo file automatically measures.

## 3. What the supplied code currently does

The program:

1. Loads the MuJoCo scene and creates the simulation data.
2. Finds actuators by their joint names.
3. Starts the robot in a crouched pose at a height of 0.28 m.
4. Runs a repeating gait cycle at 4 cycles per second. One cycle contains a left-leg swing and a right-leg swing.
5. Fades in the body weight shift, foot lift and stride over different time intervals.
6. Prints the robot's position, height, upright estimate and gait phase twice per simulated second.
7. Updates the viewer in real time.

**Important:** this version does not contain a 3 m goal, a 0.10 m/s speed controller, a 40-second pass/fail scorer, a sideways-drift limit check, a step counter, or a five-second final standing timer. Those checks need to be added or performed by the official test script before claiming that this file alone satisfies the full L2 challenge.

## 4. How one walking cycle works

The gait has two alternating halves:

- First half: the left leg swings while the right leg supports the body.
- Second half: the right leg swings while the left leg supports the body.

During a swing:
- The hip moves the leg forward.
- The knee bends to lift the foot.
- The ankle is adjusted with the hip and knee so the foot stays approximately level.

During support:
- The foot stays on the floor.
- The body shifts sideways toward that supporting foot.
- The other leg prepares for its next swing.

The program uses smooth sine and cosine curves rather than sudden joint changes. This makes the motion less abrupt.

## 5. Physics in simple language

### Balance while walking

A person cannot lift one foot and keep the body centred between both feet. The body must move over the foot that stays on the floor. The robot does the same thing using a planned side-to-side shift.

### Forward movement

The legs swing forward and backward. The floor pushes back on the planted foot through friction, helping the robot move forward instead of simply sliding.

### Why lift the foot?

If the moving foot stays on the floor, it can scrape or drag. Bending the knee raises it so it can move forward and land again.

### Why ramp the motion in?

Starting with the full walking motion instantly can disturb the robot. The code gradually increases the side shift, lift and stride so the movement builds up more smoothly.

## 6. Main settings

| Setting | Value in this file | Meaning |
|---|---:|---|
| `SPEED` | 4.0 cycles/s | How quickly the left-right gait repeats |
| `STRIDE` | 0.15 rad | Hip swing amount |
| `LIFT` | 0.20 rad | Extra knee bend during swing |
| `CROUCH` | 0.5 rad | Base knee bend |
| `LEAN` | 0.05 rad | Small forward body lean |
| `ROLL` | 0.06 rad | Side-to-side weight shift |
| `START_HEIGHT` | 0.28 m | Initial body height |
| `RAMP_ROLL` | 0.3 s | Time to build up weight shift |
| `RAMP_LIFT` | 0.5 s | Time to build up foot lift |
| `RAMP_STRIDE` | 0.8 s | Time to build up stride |

These are the values in the uploaded file, not official target values for every L2 judging run.

## 7. How to run

Keep `L2-walk.py`, `scene.xml` and all referenced robot assets in the expected working directory.

Install the Python packages:

```bash
python -m pip install mujoco
```

Run:

```bash
python L2-walk.py
```

The MuJoCo viewer opens. The terminal prints debug information about the robot while the viewer remains open. Close the viewer to stop the demonstration.

## 8. What to measure for the actual L2 submission

For the judging run, record these values from the official test script or an added measurement/logger:

| Measurement | Required result |
|---|---:|
| Forward distance | At least 3.0 m |
| Average/commanded forward speed | 0.10 m/s command |
| Completion time | 40 s or less |
| Sideways drift | 0.30 m or less |
| Steps | At least 5 per foot |
| Final standing period | 5 s |
| Foot behavior | No shuffling, sliding or hopping |

A useful video should show the whole robot and the path, with terminal/log output visible or saved separately.

## 9. Lessons from developing the walk

- A fast leg cycle does not automatically mean the robot travels at the required speed. Measure actual distance over time.
- Lifting a foot before shifting weight onto the other foot makes falling more likely.
- Increasing stride or foot lift too quickly can destabilize the robot.
- A visually convincing walk is not enough: the distance, time, drift, step count and final stand must all be checked.
- A stop condition must be designed separately from the repeating gait. Otherwise the robot may keep stepping after it reaches the target.

## 10. Limitations of this file

This is a gait demonstration, not a complete L2 scoring controller. It does not yet implement the full challenge's distance-and-time target or the required five-second stand. Do not describe it as a verified L2 pass unless the complete test is run and its measurements meet the criteria.
