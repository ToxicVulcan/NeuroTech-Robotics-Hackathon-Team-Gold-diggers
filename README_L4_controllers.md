# OP3 L4 starter controllers

These files were created from the supplied L1/L2/L3 Python sources and the hackathon
problem statement.

## L4(A) — Rough-ground walking

Run from the directory containing `scene.xml` and its referenced assets:

```powershell
python L4A_rough_ground.py --headless
```

This starts from the supplied L3 walking/controller structure, with a slower gait,
shorter nominal stride, and larger swing-knee command intended to improve clearance
over bumps up to 1.5 cm. It targets 3.08 m and scores at least 3.00 m within 60 seconds.

Limitation: this is a conservative first controller, not a terrain-aware footstep
planner. It does not identify each bump or measure local ground height. It assumes
the rough-ground course is already loaded in the scene/test environment. A run on a
flat scene does not establish L4(A).

## L4(C) — Forward/backward push recovery

Run from the directory containing `scene.xml` and its referenced assets:

```powershell
python L4C_push_recovery.py --test
```

Based on the supplied L1 balance/recovery controller, this test applies Δv=0.7 m/s
over 0.1 s, once forward and once backward. It checks whether the robot is upright,
nearly stationary, and back in the standing state after the recovery window.

Interactive mode:

```powershell
python L4C_push_recovery.py
```

## Assumptions and verification status

- Python environment has `mujoco` and `numpy` installed.
- Run from the folder containing `scene.xml`, or update the model path.
- The code expects the OP3 actuator/body names used by your existing scripts.
- These are standalone simulation scripts. They do not yet implement the official
  evaluator's `reset()` / `step()` controller-class interface described in the
  problem statement. The evaluator API was not among the supplied files.
- Both scripts have been syntax-checked. They have NOT been run against your local
  `scene.xml`, rough-ground scene, or official evaluator. No PASS claim is made.

## References

- User-provided L1, L2 and L3 source files.
- Hackathon Problem Statement, page 3: L4(A) and L4(C).
- ROBOTIS MuJoCo Menagerie: https://github.com/ROBOTIS-GIT/robotis_mujoco_menagerie
  (check the OP3 directory's own licence before redistributing model assets).
