# !/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Gravity-vs-load calibration tool for SO100 robot arm.

Step-based approach:
  1. Press "Relax" → servos go limp, move arm by hand to desired pose
  2. Press "Capture" → servos lock, position & load are read, sample recorded
  3. Repeat for many poses; scatter plots show gravity_torque vs raw_load with linear fit.

Prerequisites:
    pip install -e ".[feetech]"
    git clone https://github.com/TheRobotStudio/SO-ARM100.git SO-ARM100-urdf
"""

import time
import tkinter as tk

import matplotlib
import numpy as np
import pinocchio as pin

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from lerobot.robots.so_follower import SO100Follower, SO100FollowerConfig
from lerobot.utils.robot_utils import precise_sleep

# --- Configuration ---
FOLLOWER_PORT = "/dev/ttyACM0"  # WSL: usbipd attach required
URDF_PATH = "./SO-ARM100-urdf/Simulation/SO101/so101_new_calib.urdf"
FPS = 30
SETTLE_TIME = 1.0  # Seconds to wait after enabling torque before reading load
LOAD_READ_COUNT = 5  # Number of load readings to average per capture
LOAD_READ_INTERVAL = 0.05  # Seconds between consecutive load reads
DEAD_ZONE_THRESHOLD = 20  # |raw_load| below this is servo dead zone


def compute_gravity_torques(
    model: pin.Model,
    data: pin.Data,
    motor_names: list[str],
    joint_ids: list[int],
    positions_deg: dict[str, float],
) -> dict[str, float]:
    """Compute per-joint gravity torque from current positions using pinocchio."""
    q = pin.neutral(model)
    for name, jid in zip(motor_names, joint_ids):
        idx_q = model.joints[jid].idx_q
        q[idx_q] = np.deg2rad(positions_deg.get(name, 0.0))

    gravity = pin.computeGeneralizedGravity(model, data, q)

    torques = {}
    for name, jid in zip(motor_names, joint_ids):
        idx_v = model.joints[jid].idx_v
        torques[name] = float(gravity[idx_v])
    return torques


class CalibrationGUI:
    """Record gravity_torque vs raw_load, scatter plot + linear fit per joint."""

    def __init__(self, motor_names: list[str]):
        self.motor_names = motor_names
        self.running = True
        self.action_requested = False

        # Recorded data: {joint_name: {"gravity": [...], "raw_load": [...]}}
        self.data: dict[str, dict[str, list[float]]] = {
            name: {"gravity": [], "raw_load": []} for name in motor_names
        }

        self.root = tk.Tk()
        self.root.title("SO100 Gravity-Load Calibration")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        # === Controls ===
        ctrl_frame = tk.Frame(self.root, padx=10, pady=5)
        ctrl_frame.pack(fill="x")

        self.action_btn = tk.Button(
            ctrl_frame, text="Relax", font=("Arial", 12, "bold"),
            bg="#f44336", fg="white", width=10, command=self._on_action
        )
        self.action_btn.pack(side="left", padx=5)

        self.clear_btn = tk.Button(
            ctrl_frame, text="Clear", font=("Arial", 12),
            width=8, command=self._clear_data
        )
        self.clear_btn.pack(side="left", padx=5)

        self.count_var = tk.StringVar(value="Samples: 0")
        tk.Label(ctrl_frame, textvariable=self.count_var, font=("Arial", 12)).pack(side="left", padx=10)

        # === Scatter plots: one subplot per joint ===
        n = len(motor_names)
        cols = 3
        rows = (n + cols - 1) // cols

        self.fig = Figure(figsize=(12, 4.0 * rows), dpi=100)
        self.axes: dict[str, matplotlib.axes.Axes] = {}
        self._scatter_active: dict[str, object] = {}
        self._scatter_dead: dict[str, object] = {}
        self._fit_lines: dict[str, matplotlib.lines.Line2D] = {}
        self._fit_texts: dict[str, matplotlib.text.Text] = {}

        colors = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4"]

        for i, name in enumerate(motor_names):
            ax = self.fig.add_subplot(rows, cols, i + 1)
            ax.set_title(name, fontsize=10, fontweight="bold")
            ax.set_xlabel("Gravity torque (N·m)", fontsize=8)
            ax.set_ylabel("Raw load (units)", fontsize=8)
            ax.grid(True, alpha=0.3)
            ax.tick_params(labelsize=7)
            self.axes[name] = ax

            c = colors[i % len(colors)]
            # Dead zone points: dimmed
            sc_dead = ax.scatter([], [], s=30, alpha=0.2, color="gray", marker="x")
            self._scatter_dead[name] = sc_dead
            # Active points: used for fit
            sc = ax.scatter([], [], s=40, alpha=0.7, color=c, edgecolors="black", linewidths=0.5)
            self._scatter_active[name] = sc
            line, = ax.plot([], [], color="black", linewidth=2, linestyle="--")
            self._fit_lines[name] = line
            txt = ax.text(
                0.05, 0.95, "", transform=ax.transAxes,
                fontsize=8, verticalalignment="top",
                bbox={"boxstyle": "round", "facecolor": "wheat", "alpha": 0.8},
            )
            self._fit_texts[name] = txt

        self.fig.tight_layout(pad=2.0)

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=5, pady=5)

        # === Status ===
        self.status_var = tk.StringVar(value="Ready")
        tk.Label(self.root, textvariable=self.status_var, font=("Arial", 10), pady=3).pack()

    def _on_close(self):
        self.running = False
        self.root.destroy()

    def _on_action(self):
        self.action_requested = True

    def _clear_data(self):
        for name in self.motor_names:
            self.data[name]["gravity"].clear()
            self.data[name]["raw_load"].clear()
        self.count_var.set("Samples: 0")
        self._update_plots()

    def set_button(self, text: str, color: str):
        self.action_btn.config(text=text, bg=color)

    def add_sample(self, gravity_torques: dict[str, float], raw_loads: dict[str, float]):
        for name in self.motor_names:
            self.data[name]["gravity"].append(gravity_torques.get(name, 0.0))
            self.data[name]["raw_load"].append(float(raw_loads.get(name, 0)))
        n = len(self.data[self.motor_names[0]]["gravity"])
        self.count_var.set(f"Samples: {n}")

    def _update_plots(self):
        for name in self.motor_names:
            grav = np.array(self.data[name]["gravity"])
            load = np.array(self.data[name]["raw_load"])
            ax = self.axes[name]

            if len(grav) == 0:
                self._scatter_active[name].set_offsets(np.empty((0, 2)))
                self._scatter_dead[name].set_offsets(np.empty((0, 2)))
                self._fit_lines[name].set_data([], [])
                self._fit_texts[name].set_text("")
                ax.set_xlim(-1, 1)
                ax.set_ylim(-1, 1)
                continue

            # Split into active (outside dead zone) and dead (inside dead zone)
            active_mask = np.abs(load) >= DEAD_ZONE_THRESHOLD
            dead_mask = ~active_mask

            # Show all points (dead = dimmed gray x, active = colored circles)
            if np.any(active_mask):
                self._scatter_active[name].set_offsets(
                    np.column_stack([grav[active_mask], load[active_mask]])
                )
            else:
                self._scatter_active[name].set_offsets(np.empty((0, 2)))

            if np.any(dead_mask):
                self._scatter_dead[name].set_offsets(
                    np.column_stack([grav[dead_mask], load[dead_mask]])
                )
            else:
                self._scatter_dead[name].set_offsets(np.empty((0, 2)))

            # Manual axis limits from ALL data
            g_min, g_max = grav.min(), grav.max()
            l_min, l_max = load.min(), load.max()
            g_margin = max((g_max - g_min) * 0.15, 0.01)
            l_margin = max((l_max - l_min) * 0.15, 1.0)
            ax.set_xlim(g_min - g_margin, g_max + g_margin)
            ax.set_ylim(l_min - l_margin, l_max + l_margin)

            # Fit only on active (non-dead-zone) points
            n_active = int(np.sum(active_mask))
            n_total = len(grav)

            if n_active < 2:
                self._fit_lines[name].set_data([], [])
                self._fit_texts[name].set_text(
                    f"n={n_total} ({n_active} active)\nneed more non-dead-zone samples"
                )
                continue

            grav_fit = grav[active_mask]
            load_fit = load[active_mask]

            # Linear fit: raw_load = slope * gravity + intercept
            coeffs = np.polyfit(grav_fit, load_fit, 1)
            slope, intercept = coeffs

            # R²
            predicted = np.polyval(coeffs, grav_fit)
            ss_res = np.sum((load_fit - predicted) ** 2)
            ss_tot = np.sum((load_fit - np.mean(load_fit)) ** 2)
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

            # Fit line spanning full x range
            g_range = np.array([g_min - g_margin, g_max + g_margin])
            self._fit_lines[name].set_data(g_range, np.polyval(coeffs, g_range))

            # scale = -1/slope (gravity opposes load)
            scale_est = -1.0 / slope if abs(slope) > 1e-6 else float("inf")
            self._fit_texts[name].set_text(
                f"slope={slope:.1f}\n"
                f"intercept={intercept:.1f}\n"
                f"R²={r2:.4f}\n"
                f"scale≈{scale_est:.6f}\n"
                f"n={n_total} ({n_active} active)"
            )

        self.canvas.draw_idle()

    def update_plots(self):
        """Public method to trigger plot refresh."""
        self._update_plots()

    def update(self):
        self.root.update_idletasks()
        self.root.update()

    def set_status(self, text: str):
        self.status_var.set(text)


def main():
    follower_config = SO100FollowerConfig(
        port=FOLLOWER_PORT,
        id="force_monitor",
        use_degrees=True,
    )
    follower = SO100Follower(follower_config)
    motor_names = list(follower.bus.motors.keys())

    # Build pinocchio model for gravity torque calculation
    model = pin.buildModelFromUrdf(URDF_PATH)
    data = model.createData()
    joint_ids = []
    for name in motor_names:
        jid = model.getJointId(name)
        if jid >= model.njoints:
            raise ValueError(f"Joint '{name}' not found in URDF model")
        joint_ids.append(jid)

    follower.connect()

    gui = CalibrationGUI(motor_names)
    gui.set_status("HOLDING - press Relax to begin")

    print("Gravity-Load Calibration Tool (step mode)")
    print("  1. Press 'Relax' → servos go limp")
    print("  2. Move arm by hand to desired pose")
    print("  3. Press 'Capture' → servos lock, sample recorded")
    print("  4. Repeat for many poses")
    print("  Close window to quit")

    state = "holding"
    pose_count = 0

    try:
        while gui.running:
            t0 = time.perf_counter()
            gui.update()

            if gui.action_requested:
                gui.action_requested = False

                if state == "holding":
                    # Relax: disable torque so user can move the arm
                    follower.bus.disable_torque()
                    state = "limp"
                    gui.set_button("Capture", "#4CAF50")
                    gui.set_status("LIMP - move arm to desired pose, then press Capture")

                elif state == "limp":
                    # Capture: enable torque, wait for settle, read & record
                    follower.bus.enable_torque()
                    gui.set_status("Settling... hold still")
                    gui.update()
                    time.sleep(SETTLE_TIME)

                    robot_obs = follower.get_observation()
                    positions = {name: robot_obs.get(f"{name}.pos", 0.0) for name in motor_names}

                    # Average multiple load readings to reduce noise
                    load_accumulator: dict[str, list[float]] = {name: [] for name in motor_names}
                    for _ in range(LOAD_READ_COUNT):
                        reading = follower.bus.sync_read("Present_Load", normalize=False)
                        for name in motor_names:
                            load_accumulator[name].append(float(reading.get(name, 0)))
                        time.sleep(LOAD_READ_INTERVAL)
                    raw_loads = {name: np.mean(vals) for name, vals in load_accumulator.items()}

                    gravity_torques = compute_gravity_torques(
                        model, data, motor_names, joint_ids, positions
                    )

                    gui.add_sample(gravity_torques, raw_loads)
                    gui.update_plots()
                    pose_count += 1

                    state = "holding"
                    gui.set_button("Relax", "#f44336")
                    gui.set_status(f"HOLDING - pose #{pose_count} captured ({pose_count} samples)")

            precise_sleep(max(1.0 / FPS - (time.perf_counter() - t0), 0.0))

    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        # Re-enable torque before disconnecting so arm doesn't drop
        if state == "limp":
            follower.bus.enable_torque()
        follower.disconnect()


if __name__ == "__main__":
    main()
