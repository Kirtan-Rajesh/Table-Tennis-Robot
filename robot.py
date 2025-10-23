#!/usr/bin/env python3

import mujoco
import mujoco.viewer
import numpy as np
import time
import random

MODEL_PATH = "/home/kirtan/mujoco_env/pingpong_robot/models/pingpong_robot.xml"

class PingPongSimulation:
    """Ping pong simulation with manual joint control."""
    def __init__(self, xml_path):
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        # Ball and racket IDs
        self.ball_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ball")

        # Robot joints
        self.joint_names = ["joint1","joint2","joint3","joint4","joint5"]
        self.joint_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn) for jn in self.joint_names]

        # Actuators
        self.actuator_names = ["motor1","motor2","motor3","motor4","motor5"]
        self.actuator_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, an) for an in self.actuator_names]

        # Manual joint positions (radians) for testing
        self.manual_q = [-2,1.4,0,1,-0.4]

        # Ball launch parameters
        self.base_launch_pos = np.array([0.06, -1.2, 0.6])
        self.base_launch_vel = np.array([0.0, 5.0, 1])

    def launch_ball(self):
        """Launch ball with realistic ping pong velocities."""
        mujoco.mj_resetData(self.model, self.data)
        ball_joint_adr = self.model.body_jntadr[self.ball_body_id]

        # Position
        pos = self.base_launch_pos.copy()
        self.data.qpos[ball_joint_adr:ball_joint_adr+3] = pos
        self.data.qpos[ball_joint_adr+3:ball_joint_adr+7] = [1,0,0,0]

        # Velocity
        vel = self.base_launch_vel.copy()
        self.data.qvel[ball_joint_adr:ball_joint_adr+3] = vel
        self.data.qvel[ball_joint_adr+3:ball_joint_adr+6] = [0,0,0]

        mujoco.mj_forward(self.model, self.data)

    def send_manual_joint_targets(self):
        """Directly set joint angles."""
        for i, aid in enumerate(self.actuator_ids):
            self.data.ctrl[aid] = float(self.manual_q[i])

    def step(self):
        """Single simulation step with manual control."""
        self.send_manual_joint_targets()
        mujoco.mj_step(self.model, self.data)

        # Return ball height to detect ground hit
        ball_joint_adr = self.model.body_jntadr[self.ball_body_id]
        ball_z = self.data.qpos[ball_joint_adr+2]
        return ball_z > 0

    def run_simulation(self, num_launches=3):
        launch_count = 0

        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            viewer.cam.distance = 5.0
            viewer.cam.elevation = -15
            viewer.cam.azimuth = 90
            viewer.cam.lookat[:] = [0,-1,0.5]

            # Launch first ball
            self.launch_ball()
            launch_count += 1

            while viewer.is_running() and launch_count <= num_launches:
                alive = self.step()
                viewer.sync()

                if not alive:
                    print(f"Ball hit ground. Launch {launch_count} completed.")
                    if launch_count < num_launches:
                        time.sleep(1.0)
                        self.launch_ball()
                        launch_count += 1
                    else:
                        print("✅ All launches completed")
                        break

def main():
    sim = PingPongSimulation(MODEL_PATH)
    sim.run_simulation(num_launches=5)

if __name__ == "__main__":
    main()
