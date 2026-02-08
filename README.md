# SO100 Gravity-Load Calibration

Interactive calibration tool to measure the relationship between **computed gravity torque** (from URDF/Pinocchio) and **raw servo load** (from Feetech STS3215) on the SO-ARM100 robot.

![Calibration screenshot](docs/screenshot.png)

## Why?

To implement gravity compensation on the SO100, we need to know how the servo's `Present_Load` register relates to actual joint torque. This tool collects data to find that mapping.

## How it works

**Step-based capture** (Relax → Pose → Capture):

1. Press **Relax** — servos go limp (`Torque_Enable=0`)
2. Move the arm by hand to any pose
3. Press **Capture** — servos lock (`Torque_Enable=1`), wait for settle, then read position & load
4. Gravity torque is computed from joint angles via Pinocchio; raw load is read from the servo
5. One sample is recorded per joint; scatter plots update with linear regression

This approach avoids the problem of hand force contaminating load readings (which happens if you try to record while the servo is holding position and you push it).

## Findings

From 18-pose calibration on a single SO100 unit:

| Joint | Slope | R² | Notes |
|-------|-------|----|-------|
| shoulder_pan | — | — | Rotation axis parallel to gravity, ~0 torque (no compensation needed) |
| **shoulder_lift** | **-137** | **0.92** | Strong linear relationship |
| **elbow_flex** | **-123** | **0.80** | Good linear relationship |
| **wrist_flex** | **-371** | **0.93** | Strong, but small torque range |
| wrist_roll | — | — | Tiny gravity torque, mostly in dead zone |
| gripper | — | — | No gravity load |

### Key observations

- **Dead zone**: STS3215 reports `Present_Load = 0` when |load| < ~20 units. This is a hardware limitation of the servo's load sensing.
- **Linear relationship confirmed** for shoulder_lift, elbow_flex, and wrist_flex (the joints that bear gravity load).
- **Scale factor**: `scale = -1/slope` converts gravity torque (N·m) to raw load units.

## Prerequisites

- Python 3.10+
- [lerobot](https://github.com/huggingface/lerobot) installed with feetech support: `pip install lerobot[feetech]`
- SO-ARM100 URDF: `git clone https://github.com/TheRobotStudio/SO-ARM100.git SO-ARM100-urdf`
- Pinocchio: `pip install pin`

## Usage

```bash
python calibrate.py
```

Edit the constants at the top of `calibrate.py` to match your setup:

```python
FOLLOWER_PORT = "/dev/ttyACM0"  # Serial port for your SO100
URDF_PATH = "./SO-ARM100-urdf/Simulation/SO101/so101_new_calib.urdf"
```

## Configuration

| Constant | Default | Description |
|----------|---------|-------------|
| `SETTLE_TIME` | 1.0 s | Wait after enabling torque before reading load |
| `LOAD_READ_COUNT` | 5 | Number of load readings averaged per capture |
| `DEAD_ZONE_THRESHOLD` | 20 | Raw load values below this are shown as dead zone (gray ×) |

## Related

- [pollen-robotics/so100_gravity_compensation](https://github.com/pollen-robotics/so100_gravity_compensation) — Pinocchio gravity torque demo (simulation only, no servo calibration)
- [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) — SO100 hardware and URDF

## License

Apache 2.0
