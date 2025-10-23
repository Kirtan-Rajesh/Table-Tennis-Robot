#!/usr/bin/env python3
"""
SMOOTH REAL-TIME PING PONG DEMONSTRATION
Non-blocking IK with smooth robot movement
"""

import numpy as np
import mujoco
import mujoco.viewer
import time
from trajectory_analyzer import TrajectoryAnalyzer
from ik_solver_optimized import IKSolverOptimized

MODEL_PATH = "/home/kirtan/mujoco_env/pingpong_robot/models/pingpong_robot.xml"


class SmoothPingPongDemo:
    """Real-time smooth ping pong demonstration."""
    
    def __init__(self, xml_path):
        print("="*70)
        print("SMOOTH PING PONG DEMONSTRATION")
        print("Real-time IK • Non-blocking Physics • <3cm Accuracy")
        print("="*70)
        
        # Load MuJoCo model
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        
        # Set physics parameters for smooth simulation
        self.model.opt.timestep = 0.002  # 500 Hz
        
        # Initialize components
        self.trajectory_analyzer = TrajectoryAnalyzer(xml_path)
        self.ik_solver = IKSolverOptimized(xml_path)
        
        # Get IDs
        self.ball_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "ball"
        )
        self.racket_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "racket"
        )
        
        # Get joints
        self.joint_names = ["joint1", "joint2", "joint3", "joint4", "joint5"]
        self.joint_ids = []
        self.joint_qpos_addrs = []
        
        for jname in self.joint_names:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            self.joint_ids.append(jid)
            self.joint_qpos_addrs.append(self.model.jnt_qposadr[jid])
        
        # Control parameters
        self.target_joint_positions = np.zeros(5)
        self.kp = 200.0  # Proportional gain
        self.kd = 25.0   # Derivative gain
        
        # State tracking
        self.ik_calculated = False
        self.ik_target = None
        self.trajectory_predicted = False
        self.hit_point = None
        
        # Initialize robot
        self._initialize_robot()
        
        print("\n✓ Demo initialized successfully")
        print("  • IK Target: <3cm accuracy")
        print("  • Physics: 500 Hz (0.002s timestep)")
        print("  • Movement: Smooth PD control\n")
    
    def _initialize_robot(self):
        """Initialize robot to home position."""
        for addr in self.joint_qpos_addrs:
            self.data.qpos[addr] = 0.0
        
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        
        self.target_joint_positions = self.get_joint_positions().copy()
    
    def get_joint_positions(self):
        """Get current joint positions."""
        return np.array([self.data.qpos[addr] for addr in self.joint_qpos_addrs])
    
    def set_joint_positions(self, joint_angles):
        """Set joint positions directly."""
        for i, addr in enumerate(self.joint_qpos_addrs):
            self.data.qpos[addr] = joint_angles[i]
        
        # Reset velocities
        for jnt_id in self.joint_ids:
            qvel_addr = self.model.jnt_dofadr[jnt_id]
            self.data.qvel[qvel_addr] = 0.0
        
        mujoco.mj_forward(self.model, self.data)
    
    def reset_ball(self, pos, vel):
        """Reset ball to specific state."""
        ball_joint_adr = self.model.body_jntadr[self.ball_body_id]
        
        self.data.qpos[ball_joint_adr:ball_joint_adr+3] = pos
        self.data.qpos[ball_joint_adr+3:ball_joint_adr+7] = [1, 0, 0, 0]
        self.data.qvel[ball_joint_adr:ball_joint_adr+3] = vel
        self.data.qvel[ball_joint_adr+3:ball_joint_adr+6] = [0, 0, 0]
        
        mujoco.mj_forward(self.model, self.data)
    
    def get_ball_state(self):
        """Get ball position and velocity."""
        ball_joint_adr = self.model.body_jntadr[self.ball_body_id]
        pos = self.data.qpos[ball_joint_adr:ball_joint_adr+3].copy()
        vel = self.data.qvel[ball_joint_adr:ball_joint_adr+3].copy()
        return pos, vel
    
    def get_racket_position(self):
        """Get racket position."""
        return self.data.body(self.racket_body_id).xpos.copy()
    
    def predict_and_calculate_ik(self, ball_pos, ball_vel):
        """
        Predict trajectory and calculate IK (done once, early).
        This is called BEFORE the ball gets close, so no blocking.
        """
        # Predict hit point
        hit_point = self.trajectory_analyzer.get_table_edge_point(
            ball_pos, ball_vel, verbose=False
        )
        
        if hit_point is None:
            print("  ✗ No valid hit point predicted")
            return False
        
        self.hit_point = hit_point
        print(f"\n  ✓ Predicted hit point: X={hit_point[0]:.3f}, Z={hit_point[2]:.3f}")
        
        # Sync IK solver to current state
        current_joints = self.get_joint_positions()
        self.ik_solver.set_joint_positions(current_joints)
        
        # Calculate IK (fast, non-blocking)
        print(f"  ⚡ Calculating IK...")
        start_time = time.time()
        
        success, error, iterations = self.ik_solver.multi_start_ik_fast(
            hit_point,
            num_starts=3,
            max_iterations=200,
            tolerance=0.03,
            verbose=False
        )
        
        elapsed = (time.time() - start_time) * 1000  # ms
        
        if success:
            # Get IK solution
            ik_solution = self.ik_solver.get_joint_positions().copy()
            
            # Ensure paddle faces forward
            if abs(ik_solution[4]) > 0.3:
                ik_solution[4] = 0.0
            
            self.target_joint_positions = ik_solution
            self.ik_calculated = True
            self.ik_target = hit_point
            
            print(f"  ✓ IK solved: {error*100:.1f}cm error in {elapsed:.0f}ms")
            print(f"    Joint angles (deg): {np.degrees(ik_solution).astype(int)}")
            
            return True
        else:
            print(f"  ✗ IK failed: {error*100:.1f}cm error")
            return False
    
    def apply_smooth_control(self):
        """Apply smooth PD control for natural movement."""
        for i in range(5):
            # Current state
            current_pos = self.data.qpos[self.joint_qpos_addrs[i]]
            qvel_addr = self.model.jnt_dofadr[self.joint_ids[i]]
            current_vel = self.data.qvel[qvel_addr]
            
            # PD control
            pos_error = self.target_joint_positions[i] - current_pos
            desired_vel = self.kp * pos_error - self.kd * current_vel
            
            # Apply control
            actuator_id = i
            ctrl_range = self.model.actuator_ctrlrange[actuator_id]
            desired_vel = np.clip(desired_vel, ctrl_range[0], ctrl_range[1])
            
            self.data.ctrl[actuator_id] = desired_vel
    
    def step_simulation(self):
        """Single simulation step with smooth control."""
        self.apply_smooth_control()
        mujoco.mj_step(self.model, self.data)
    
    def run_scenario(self, viewer, scenario_name, launch_pos, launch_vel):
        """
        Run a single scenario with smooth, non-blocking simulation.
        """
        print(f"\n{'='*70}")
        print(f"SCENARIO: {scenario_name}")
        print(f"{'='*70}")
        
        # Reset robot
        self._initialize_robot()
        self.ik_calculated = False
        self.trajectory_predicted = False
        self.hit_point = None
        
        # Stabilize for a moment
        for _ in range(50):
            self.step_simulation()
            viewer.sync()
        
        # Launch ball
        self.reset_ball(launch_pos, launch_vel)
        print(f"🎾 Ball launched:")
        print(f"   Position: {launch_pos}")
        print(f"   Velocity: {launch_vel}")
        
        # Let ball start moving
        for _ in range(10):
            self.step_simulation()
            viewer.sync()
        
        # EARLY PREDICTION AND IK (while ball is far away)
        ball_pos, ball_vel = self.get_ball_state()
        
        print(f"\n⚡ EARLY TRAJECTORY PREDICTION (ball at Y={ball_pos[1]:.2f})")
        ik_success = self.predict_and_calculate_ik(ball_pos, ball_vel)
        
        if not ik_success:
            print("  ⚠️  IK failed, robot stays at home position")
        
        # NOW SIMULATE - Robot moves smoothly while ball flies
        print(f"\n🎬 Simulating ball flight and robot movement...")
        
        step_count = 0
        min_distance = float('inf')
        hit_detected = False
        
        while step_count < 1500:
            # Smooth physics step
            self.step_simulation()
            viewer.sync()
            
            # Get states
            ball_pos, ball_vel = self.get_ball_state()
            racket_pos = self.get_racket_position()
            
            # Track minimum distance
            distance = np.linalg.norm(ball_pos - racket_pos)
            if distance < min_distance:
                min_distance = distance
            
            # Detect if ball would have been hit
            if distance < 0.10 and not hit_detected:
                hit_detected = True
                print(f"\n  💥 CONTACT! Ball-racket distance: {distance*100:.1f}cm at step {step_count}")
            
            # Exit conditions
            ball_past_robot = ball_pos[1] > 2.0
            ball_out_of_bounds = (abs(ball_pos[0]) > 2.5 or 
                                 ball_pos[1] < -2.5 or 
                                 ball_pos[2] < -0.5)
            ball_stopped = np.linalg.norm(ball_vel) < 0.2 and ball_pos[2] < 0.1
            
            if ball_past_robot or ball_out_of_bounds or ball_stopped:
                break
            
            step_count += 1
        
        # Results
        print(f"\n{'='*70}")
        print(f"SCENARIO RESULTS:")
        print(f"{'='*70}")
        print(f"  Simulation steps: {step_count}")
        print(f"  Minimum ball-racket distance: {min_distance*100:.1f}cm")
        
        if self.hit_point is not None:
            final_racket_pos = self.get_racket_position()
            positioning_error = np.linalg.norm(self.hit_point - final_racket_pos)
            print(f"  Final positioning error: {positioning_error*100:.1f}cm")
            print(f"  Target hit point: X={self.hit_point[0]:.3f}, Z={self.hit_point[2]:.3f}")
            print(f"  Actual racket pos: X={final_racket_pos[0]:.3f}, Z={final_racket_pos[2]:.3f}")
        
        success = min_distance < 0.15
        
        if success:
            print(f"\n  ✓ SUCCESS: Ball would have been hit!")
        else:
            print(f"\n  ✗ MISS: Ball passed {min_distance*100:.1f}cm from racket")
        
        print(f"{'='*70}")
        
        return success
    
    def run_demo(self):
        """Run complete demonstration."""
        print(f"\n{'='*70}")
        print("STARTING SMOOTH PING PONG DEMONSTRATION")
        print(f"{'='*70}")
        
        # Test scenarios
        scenarios = [
            {
                'name': 'Center Shot',
                'pos': np.array([0.0, -1.3, 0.5]),
                'vel': np.array([0.0, 5.2, 1.0])
            },
            {
                'name': 'Right Side',
                'pos': np.array([0.3, -1.2, 0.55]),
                'vel': np.array([0, 5.5, 1])
            },
            {
                'name': 'Left Side',
                'pos': np.array([-0.25, -1.4, 0.48]),
                'vel': np.array([0, 5.0, 1])
            },
            {
                'name': 'High Ball',
                'pos': np.array([0.1, -1.2, 0.65]),
                'vel': np.array([0, 5.3, 1])
            },
        ]
        
        with mujoco.viewer.launch_passive(
            self.model,
            self.data,
            show_left_ui=False,
            show_right_ui=False
        ) as viewer:
            
            # Setup camera
            viewer.cam.distance = 4.5
            viewer.cam.elevation = -20
            viewer.cam.azimuth = 90
            viewer.cam.lookat[:] = [0, 0.5, 0.5]
            
            print("\n✓ Viewer launched")
            print("📹 Camera positioned for optimal view")
            
            success_count = 0
            
            for scenario in scenarios:
                if not viewer.is_running():
                    break
                
                success = self.run_scenario(
                    viewer,
                    scenario['name'],
                    scenario['pos'],
                    scenario['vel']
                )
                
                if success:
                    success_count += 1
                
                # Pause between scenarios
                if scenario != scenarios[-1]:
                    print("\n⏸️  Pausing before next scenario...")
                    for _ in range(200):
                        if not viewer.is_running():
                            break
                        viewer.sync()
                        time.sleep(0.005)
            
            # Final summary
            print(f"\n{'='*70}")
            print(f"DEMONSTRATION COMPLETE")
            print(f"{'='*70}")
            print(f"  Success rate: {success_count}/{len(scenarios)} ({success_count/len(scenarios)*100:.0f}%)")
            print(f"{'='*70}")
            
            print("\n✓ Demo finished. Close viewer to exit...")
            while viewer.is_running():
                self.step_simulation()
                viewer.sync()
                time.sleep(0.005)


def main():
    print("\n" + "="*70)
    print("SMOOTH PING PONG ROBOT DEMONSTRATION")
    print("Non-Blocking IK • Real-Time Physics • <3cm Accuracy")
    print("="*70)
    
    try:
        demo = SmoothPingPongDemo(MODEL_PATH)
        demo.run_demo()
        
    except Exception as e:
        print(f"❌ ERROR: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()