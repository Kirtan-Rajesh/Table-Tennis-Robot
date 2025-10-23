#!/usr/bin/env python3
"""
Table Tennis Robot - COMPLETE FIXED Ball Trajectory Estimation System

Critical fixes:
1. Proper bounce physics matching MuJoCo
2. Early prediction triggering (when ball passes Y=-0.8m)
3. Realistic simulation speed with frame limiting
4. Correct visualization of trajectories
5. Fast, reliable prediction for robot control

Author: Kirtan Rajesh
Date: October 2025
"""

import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import argparse

try:
    import mujoco
    import mujoco.viewer
except ImportError:
    print("ERROR: mujoco not installed. Run: pip install mujoco")
    sys.exit(1)

# Import predictor
from ball_ode_predictor import predict_intersection_ballistic

# ============================================================================
# CONFIGURATION - REALISTIC PARAMETERS
# ============================================================================

# CORRECTED CONFIGURATION - MATCHING ROBOT XML TABLE POSITION
CONFIG = {
    'model_path': "pingpong_table_only.xml",
    'plane_y': 1.37,  # Robot hitting plane (same as robot position)
    'sim_dt': 0.001,  # Simulation timestep (1ms)
    'render_fps': 60, # Visualization frame rate
    
    'ball': {
        'mass': 0.0027,
        'radius': 0.02,
        'Cd': 0.15,        # ← INCREASE from 0.05
        'rho': 1.2,        # ← INCREASE from 0.5 (closer to real air)
        'mag_coeff': 0.0,
    },
    
    'launch': {
        'x_range': [-0.4, 0.4],      # WIDER random X
        'y_start': -1.2,            # SAME as robot XML: "0.0 -1.35 0.652"
        'z_start': 0.65,            # SAME as robot XML ball start height
        'vx_range': [-0.3, 0.3],     # WIDER lateral
        'vy_range': [5.5, 6.0],      # FASTER forward to reach robot
        'vz_range': [-1.0, -0.5],    # Downward to hit table
        'spin_range': [-10, 10],     # Small spin
    },
    
    'table': {
        'width': 1.37,
        'depth': 0.7625,
        'height': -0.02,
        'restitution': 0.95,  # ← REDUCE from 0.98 (accounts for energy loss)
        'friction': 0.02,
    },
    
    'plate': {
        'x_limits': [-0.5, 0.5],
        'z_limits': [0.1, 0.9],
        'kp': 250.0,      # ← MUCH STRONGER (was 35)
        'kd': 40.0,       # ← HIGHER damping (was 10)
        'max_vel': 25.0,  # ← FASTER (was 6.0)
    },
    
    'prediction': {
    'noise_sigma': 0.003,
    'update_interval': 1,
    'min_observations': 3,
    'predict_when_y': -1.0,  # ← EARLIER! (was -0.8)
    },
    
    'debug': True,  # Enable debug to see what's happening
}

# ============================================================================
# EXTENDED KALMAN FILTER
# ============================================================================

class BallEKF:
    """Extended Kalman Filter for ball state estimation."""
    
    def __init__(self, config=CONFIG):
        self.dt = config['sim_dt']
        self.ball_cfg = config['ball']
        
        # State: [x, y, z, vx, vy, vz]
        self.x = np.zeros(6)
        self.P = np.eye(6) * 1e-3
        
        # Process noise
        self.Q = np.diag([1e-6, 1e-6, 1e-6, 1e-4, 1e-4, 1e-4])
        
        # Measurement noise
        noise_var = config['prediction']['noise_sigma']**2
        self.R = np.eye(3) * noise_var
    
    def _acceleration(self, vel, omega=None):
        """Compute acceleration from physics."""
        v = np.array(vel, dtype=float)
        v_norm = np.linalg.norm(v)
        
        if v_norm < 1e-9:
            return np.array([0.0, 0.0, -9.81])
        
        # Drag
        m = self.ball_cfg['mass']
        r = self.ball_cfg['radius']
        Cd = self.ball_cfg['Cd']
        rho = self.ball_cfg['rho']
        A = np.pi * r**2
        drag = -0.5 * rho * Cd * A * v_norm * v / m
        
        # Magnus
        if omega is not None and np.linalg.norm(omega) > 1e-6:
            mag_coeff = self.ball_cfg['mag_coeff']
            magnus = (mag_coeff * np.cross(omega, v)) / m
        else:
            magnus = np.zeros(3)
        
        g = np.array([0.0, 0.0, -9.81])
        return g + drag + magnus
    
    def predict(self, omega=None):
        """Predict step."""
        dt = self.dt
        p = self.x[0:3]
        v = self.x[3:6]
        a = self._acceleration(v, omega)
        
        # Euler integration for EKF
        self.x[0:3] = p + v * dt
        self.x[3:6] = v + a * dt
        
        # Linearized state transition
        F = np.eye(6)
        F[0:3, 3:6] = np.eye(3) * dt
        
        self.P = F @ self.P @ F.T + self.Q
    
    def update(self, meas_pos):
        """Update step with position measurement."""
        z = np.array(meas_pos, dtype=float)
        
        # Measurement model: H = [I_3x3, 0_3x3]
        H = np.zeros((3, 6))
        H[0:3, 0:3] = np.eye(3)
        
        # Innovation
        y = z - H @ self.x
        S = H @ self.P @ H.T + self.R
        
        # Kalman gain
        K = self.P @ H.T @ np.linalg.inv(S)
        
        # Update
        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ H) @ self.P
    
    def set_state(self, pos, vel):
        """Initialize state."""
        self.x[0:3] = np.array(pos, dtype=float)
        self.x[3:6] = np.array(vel, dtype=float)
    
    def get_state(self):
        """Get current state estimate."""
        return self.x.copy()
    
    def get_position(self):
        return self.x[0:3].copy()
    
    def get_velocity(self):
        return self.x[3:6].copy()

# ============================================================================
# SIMULATION
# ============================================================================

class TableTennisSimulation:
    def __init__(self, config=CONFIG):
        self.config = config
        
        model_path = config['model_path']
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        self._get_ids()
        self.results = []
        
        # Frame timing
        self.frame_time = 1.0 / config['render_fps']
        
        print(f"✅ Model loaded: {model_path}")
        print(f"   Sim timestep: {self.model.opt.timestep*1000:.2f} ms")
        print(f"   Render FPS: {config['render_fps']}")
    
    def _get_ids(self):
        """Get MuJoCo object IDs."""
        self.ball_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ball")
        self.ball_joint_adr = self.model.body_jntadr[self.ball_body_id]
        
        self.plate_x_joint = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "plate_slide_x")
        self.plate_z_joint = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "plate_slide_z")
        self.plate_x_act = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "plate_x_motor")
        self.plate_z_act = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "plate_z_motor")
        
        # DEBUG: Print IDs
        print(f"\n🔍 ACTUATOR IDS:")
        print(f"   plate_x_motor: {self.plate_x_act}")
        print(f"   plate_z_motor: {self.plate_z_act}")
        print(f"   Total actuators: {self.model.nu}")
        
        self.idx_x = self.model.jnt_qposadr[self.plate_x_joint]
        self.idx_z = self.model.jnt_qposadr[self.plate_z_joint]
        self.vel_x_idx = self.model.jnt_dofadr[self.plate_x_joint]
        self.vel_z_idx = self.model.jnt_dofadr[self.plate_z_joint]
    
    def launch_ball(self):
        """Launch ball with EXACT SAME parameters as robot XML."""
        mujoco.mj_resetData(self.model, self.data)
        launch = self.config['launch']
        
        # EXACT SAME as robot XML: "0.0 -1.35 0.652"
        pos = np.array([
            np.random.uniform(*launch['x_range']),  # Random X over table
            launch['y_start'],                      # -1.35 (opponent side)
            launch['z_start']                       # 0.652m (above table)
        ])
        
        # Velocity that ensures TABLE bounce first
        vx = np.random.uniform(*launch['vx_range'])
        vy = np.random.uniform(*launch['vy_range'])  # Toward robot
        vz = np.random.uniform(*launch['vz_range'])  # Downward to hit table
        
        vel = np.array([vx, vy, vz])
        
        # Small random spin
        spin = np.array([0, 0, np.random.uniform(*launch['spin_range'])])
        
        # Set ball position and velocity (EXACT same as robot XML)
        self.data.qpos[self.ball_joint_adr:self.ball_joint_adr+3] = pos
        self.data.qpos[self.ball_joint_adr+3:self.ball_joint_adr+7] = [1, 0, 0, 0]
        self.data.qvel[self.ball_joint_adr:self.ball_joint_adr+3] = vel
        self.data.qvel[self.ball_joint_adr+3:self.ball_joint_adr+6] = spin
        
        mujoco.mj_forward(self.model, self.data)
        
        speed = np.linalg.norm(vel)
        table_surface_z = self.config['table']['height']  # -0.02m
        
        print(f"\n🎾 Ball launched (matching robot XML):")
        print(f"   Position: [{pos[0]:+.3f}, {pos[1]:+.3f}, {pos[2]:+.3f}]")
        print(f"   Velocity: [{vel[0]:+.2f}, {vel[1]:+.2f}, {vel[2]:+.2f}] ({speed:.2f} m/s)")
        print(f"   Table surface: Z = {table_surface_z:.3f}m")
        print(f"   Ball starts {pos[2]-table_surface_z:.3f}m above table")
        
        return pos, vel, spin
        
    def get_ball_state(self):
        """Get current ball position and velocity."""
        pos = self.data.qpos[self.ball_joint_adr:self.ball_joint_adr+3].copy()
        vel = self.data.qvel[self.ball_joint_adr:self.ball_joint_adr+3].copy()
        return pos, vel
    
    def get_plate_state(self):
        """Get plate position and velocity in WORLD coordinates."""
        PLATE_BASE_X = 0.0
        PLATE_BASE_Z = 0.72
        
        # Read joint positions
        joint_x = self.data.qpos[self.idx_x]
        joint_z = self.data.qpos[self.idx_z]
        
        # Convert to world coordinates
        world_x = PLATE_BASE_X + joint_x
        world_z = PLATE_BASE_Z + joint_z
        
        vel_x = self.data.qvel[self.vel_x_idx]
        vel_z = self.data.qvel[self.vel_z_idx]
        
        return np.array([world_x, world_z]), np.array([vel_x, vel_z])

    
    def control_plate(self, target_x, target_z):
        """Direct position control - expects WORLD coordinates."""
        # Plate base position from XML: <body name="plate_x_base" pos="0 1.37 0.72">
        PLATE_BASE_X = 0.0
        PLATE_BASE_Z = 0.72
        
        # Convert world coordinates to joint coordinates
        joint_x = target_x - PLATE_BASE_X  # = target_x
        joint_z = target_z - PLATE_BASE_Z  # = target_z - 0.72
        
        # Clip to joint limits from XML
        # <joint name="plate_slide_x" range="-1 1"/>
        # <joint name="plate_slide_z" range="-0.2 0.6"/>
        joint_x = np.clip(joint_x, -1.0, 1.0)
        joint_z = np.clip(joint_z, -0.2, 0.6)
        
        self.data.ctrl[self.plate_x_act] = joint_x
        self.data.ctrl[self.plate_z_act] = joint_z


    def run_shot(self, shot_num, viewer=None):
        """EXTENDED simulation to ensure ball hits plate with PROPER contact detection."""
        init_pos, init_vel, spin = self.launch_ball()
        
        ekf = BallEKF(self.config)
        ekf.set_state(init_pos, init_vel)
        
        shot_data = {
            'init_pos': init_pos, 'init_vel': init_vel, 'spin': spin,
            'actual_traj': [], 'predicted_traj': None, 'predicted_intersect': None,
            'actual_intersect': None, 'plate_traj': [], 'prediction_step': None,
            'prediction_time': None, 'bounce_point': None,
            'ball_hit_plate': False, 'contact_point': None,
            'plate_contact_pos': None
        }
        
        target_x, target_z = 0.0, 0.5
        prediction_made = False
        observations = 0
        plane_crossed = False
        
        max_steps = 10000  # EXTENDED to ensure ball reaches plate
        pred_cfg = self.config['prediction']
        
        # Store previous ball position for velocity calculation
        prev_ball_pos = init_pos.copy()
        
        # REAL-TIME PACING: Initialize timing control
        sim_dt = self.config['sim_dt']
        last_step_time = time.time()
        
        for step in range(max_steps):
            # REAL-TIME PACING: Control simulation speed
            time.sleep(0.00)  # 10ms delay between steps = 100 FPS
            current_time =time.time()
            elapsed = current_time - last_step_time
            if elapsed < sim_dt:
                time.sleep(sim_dt - elapsed)  # Slow down to real-time
            last_step_time = time.time()
            
            ball_pos, ball_vel = self.get_ball_state()
            plate_pos, _ = self.get_plate_state()
            
            shot_data['actual_traj'].append(ball_pos.copy())
            shot_data['plate_traj'].append(plate_pos.copy())
            
            # IMPROVED BOUNCE DETECTION - CHECK TABLE SPECIFICALLY
            if shot_data['bounce_point'] is None:  # ← Only detect FIRST bounce
                table_z = self.config['table']['height'] + self.config['ball']['radius']
                table_y_min = -self.config['table']['depth']
                table_y_max = self.config['table']['depth']
                table_x_min = -self.config['table']['width']
                table_x_max = self.config['table']['width']
                
                # Check if ball is within table bounds and crossing table surface DOWNWARD
                within_table_x = table_x_min <= ball_pos[0] <= table_x_max
                within_table_y = table_y_min <= ball_pos[1] <= table_y_max
                
                if (len(shot_data['actual_traj']) >= 2 and 
                    within_table_x and within_table_y and
                    shot_data['actual_traj'][-2][2] > table_z >= ball_pos[2] and 
                    ball_vel[2] < -0.5):  # ← ADD: Require significant downward velocity
                    
                    shot_data['bounce_point'] = ball_pos.copy()
                    print(f"  🎾 TABLE BOUNCE detected!")
                    print(f"     Position: [{ball_pos[0]:+.3f}, {ball_pos[1]:+.3f}, {ball_pos[2]:+.3f}]")
                    print(f"     Velocity: vz={ball_vel[2]:.2f}")
            
            # EKF UPDATES
            if step % pred_cfg['update_interval'] == 0 and ball_pos[1] < 1.0:
                noise = np.random.normal(0, pred_cfg['noise_sigma'], 3)
                meas = ball_pos + noise
                ekf.predict(omega=spin)
                ekf.update(meas)
                observations += 1
            else:
                ekf.predict(omega=spin)
            
            # PREDICTION TRIGGER - EARLIER and MORE RELIABLE
            if (not prediction_made and 
                observations >= pred_cfg['min_observations'] and 
                ball_pos[1] >= pred_cfg['predict_when_y'] and
                ball_vel[1] > 0.1):  # Only if moving toward robot
                
                ekf_state = ekf.get_state()
                est_pos, est_vel = ekf_state[0:3], ekf_state[3:6]
                
                print(f"\n  📊 PREDICTION at step {step} (y={ball_pos[1]:.3f})")
                print(f"     Est pos: [{est_pos[0]:+.3f}, {est_pos[1]:+.3f}, {est_pos[2]:+.3f}]")
                print(f"     Est vel: [{est_vel[0]:+.2f}, {est_vel[1]:+.2f}, {est_vel[2]:+.2f}]")
                
                # CALL PREDICTOR with CURRENT physics parameters
                start_time = time.perf_counter()
                pred_traj, pred_times, intersect = predict_intersection_ballistic(
                    est_pos, est_vel, spin,
                    dt=self.config['sim_dt'],
                    plane_y=self.config['plane_y'],
                    m=self.config['ball']['mass'],
                    r=self.config['ball']['radius'], 
                    Cd=self.config['ball']['Cd'],
                    rho=self.config['ball']['rho'],
                    mag_coeff=self.config['ball']['mag_coeff'],
                    table_height=self.config['table']['height'],
                    table_width=self.config['table']['width'],
                    table_depth=self.config['table']['depth'],
                    table_restitution=self.config['table']['restitution'],
                    table_friction=self.config['table']['friction'],
                    debug=self.config['debug']
                )
                prediction_time = (time.perf_counter() - start_time) * 1000
                
                shot_data['predicted_traj'] = pred_traj
                shot_data['prediction_time'] = prediction_time
                
                if intersect is not None:
                    shot_data['predicted_intersect'] = intersect
                    shot_data['prediction_step'] = step
                    target_x, target_z = intersect[0], intersect[2]
                    
                    time_to_hit = pred_times[-1] if pred_times is not None else 0
                    print(f"  ✅ HIT POINT: X={target_x:+.3f}, Z={target_z:+.3f}")
                    print(f"     Time to impact: {time_to_hit:.3f}s")
                    print(f"     Computation: {prediction_time:.2f} ms")
                    prediction_made = True
                else:
                    print(f"  ❌ PREDICTION FAILED")
                        
            # CONTROL PLATE - continuous updates
            if prediction_made and shot_data['predicted_intersect'] is not None:
                # Use predicted intersection
                target_x = shot_data['predicted_intersect'][0]
                target_z = shot_data['predicted_intersect'][2]
            else:
                # Before prediction: move to center/ready position
                target_x, target_z = 0.0, 0.5

            self.control_plate(target_x, target_z)

            # DEBUG: Print plate movement every 50 steps
            if step % 50 == 0 and prediction_made:
                current_plate = plate_pos.copy()
                target = [target_x, target_z]
                distance = np.sqrt((current_plate[0] - target[0])**2 + (current_plate[1] - target[1])**2)
                print(f"  Step {step}: Plate at [{current_plate[0]:+.3f}, {current_plate[1]:+.3f}], "
                    f"Target [{target[0]:+.3f}, {target[1]:+.3f}], Error: {distance*100:.1f}cm")

            # Step simulation
            mujoco.mj_step(self.model, self.data)
            
            # Get updated positions after simulation step
            ball_pos, ball_vel = self.get_ball_state()
            plate_pos, _ = self.get_plate_state()
            
            # IMPROVED BALL-PLATE COLLISION DETECTION
            plate_size = 0.12
            ball_radius = self.config['ball']['radius']

            # Check distance in X-Z plane
            x_distance = abs(ball_pos[0] - plate_pos[0])
            z_distance = abs(ball_pos[2] - plate_pos[1])

            # Ball is near plate in Y-direction
            y_distance_to_plane = abs(ball_pos[1] - self.config['plane_y'])

            # Contact occurs when ball is at robot plane AND within plate bounds
            # TIGHTER tolerance to catch fast-moving balls
            if (y_distance_to_plane < 0.05 and  # ← REDUCED from 0.1 (tighter)
                x_distance < plate_size + ball_radius and  # ← ADDED full ball radius
                z_distance < plate_size + ball_radius and  # ← ADDED full ball radius
                not shot_data['ball_hit_plate']):
                
                shot_data['ball_hit_plate'] = True
                shot_data['contact_point'] = ball_pos.copy()
                shot_data['plate_contact_pos'] = plate_pos.copy()
                
                contact_error = np.sqrt(x_distance**2 + z_distance**2) * 100
                print(f"  🤖 💥 BALL HIT PLATE! ")
                print(f"     Ball position:  X={ball_pos[0]:+.3f}, Y={ball_pos[1]:+.3f}, Z={ball_pos[2]:+.3f}")
                print(f"     Plate position: X={plate_pos[0]:+.3f}, Z={plate_pos[1]:+.3f}")
                print(f"     Contact error: {contact_error:.1f} cm")
                print(f"     Step: {step}, Time: {step * self.config['sim_dt']:.3f}s")
            
            # Render if viewer active (with proper pacing)
            if viewer:
                viewer.sync()
                # Additional small delay for smoother visualization
                time.sleep(0.001)
            
            # CHECK PLANE CROSSING (for intersection point measurement)
            if len(shot_data['actual_traj']) >= 2 and not plane_crossed:
                p1 = shot_data['actual_traj'][-2]
                p2 = ball_pos
                plane_y = self.config['plane_y']
                
                if p1[1] < plane_y <= p2[1]:
                    frac = (plane_y - p1[1]) / (p2[1] - p1[1] + 1e-12)
                    actual_intersect = p1 + frac * (p2 - p1)
                    shot_data['actual_intersect'] = actual_intersect
                    plane_crossed = True
                    
                    print(f"\n  🎯 BALL CROSSED ROBOT PLANE:")
                    print(f"     Actual: X={actual_intersect[0]:+.3f}, Z={actual_intersect[2]:.3f}")
                    
                    if shot_data['predicted_intersect'] is not None:
                        pred = shot_data['predicted_intersect']
                        error_2d = np.sqrt((pred[0]-actual_intersect[0])**2 + 
                                        (pred[2]-actual_intersect[2])**2) * 100
                        print(f"     Predicted: X={pred[0]:+.3f}, Z={pred[2]:.3f}")
                        print(f"  📏 Prediction Error: {error_2d:.1f} cm")
            
            # SAFETY EXITS - EXTENDED to allow plate contact
            ball_past_plate = ball_pos[1] > self.config['plane_y'] + 0.3
            ball_fell = ball_pos[2] < -0.1
            ball_too_far = ball_pos[1] > 3.0
            hit_plate_and_past = shot_data['ball_hit_plate'] and ball_past_plate
            
            if ball_fell or ball_too_far or hit_plate_and_past or step == max_steps - 1:
                print(f"  ⏹️ Simulation ended:")
                print(f"     Ball position: y={ball_pos[1]:.3f}, z={ball_pos[2]:.3f}")
                print(f"     Hit plate: {shot_data['ball_hit_plate']}")
                print(f"     Steps: {step}/{max_steps}")
                break
        
        # Convert to arrays
        shot_data['actual_traj'] = np.array(shot_data['actual_traj'])
        shot_data['plate_traj'] = np.array(shot_data['plate_traj'])
        
        self.results.append(shot_data)
        return shot_data

    def run_simulation(self, num_shots=3, use_viewer=True):
        """Run complete simulation."""
        print(f"\n{'='*70}")
        print(f"TABLE TENNIS TRAJECTORY SYSTEM - {num_shots} SHOTS")
        print(f"{'='*70}")
        
        viewer = None
        if use_viewer:
            try:
                viewer = mujoco.viewer.launch_passive(self.model, self.data)
                viewer.cam.distance = 4.5
                viewer.cam.elevation = -20
                viewer.cam.azimuth = 120
                viewer.cam.lookat[:] = [0, 0.3, 0.7]
                print("✅ Viewer launched\n")
            except Exception as e:
                print(f"⚠️ Viewer error: {e}\n")
        
        try:
            for shot in range(num_shots):
                print(f"\n{'─'*70}")
                print(f"SHOT {shot+1}/{num_shots}")
                print(f"{'─'*70}")
                self.run_shot(shot+1, viewer)
                
                if shot < num_shots - 1:
                    time.sleep(2.0 if viewer else 0.3)
        
        finally:
            if viewer:
                viewer.close()
        
        print(f"\n{'='*70}")
        print("SIMULATION COMPLETE")
        print(f"{'='*70}\n")
        
        self.print_summary()
        
        return self.results
    
    def print_summary(self):
        """Print performance summary."""
        if not self.results:
            return
        
        pred_errors = []
        plate_errors = []
        pred_times = []
        success_count = 0
        
        for shot in self.results:
            if shot['actual_intersect'] is not None and shot['predicted_intersect'] is not None:
                actual = shot['actual_intersect']
                pred = shot['predicted_intersect']
                error = np.sqrt((pred[0]-actual[0])**2 + (pred[2]-actual[2])**2) * 100
                pred_errors.append(error)
                
                if error < 10:
                    success_count += 1
                
                if shot['prediction_time'] is not None:
                    pred_times.append(shot['prediction_time'])
                
                if len(shot['plate_traj']) > 0:
                    final_plate = shot['plate_traj'][-1]
                    plate_error = np.sqrt((final_plate[0]-actual[0])**2 + 
                                         (final_plate[1]-actual[2])**2) * 100
                    plate_errors.append(plate_error)
        
        if pred_errors:
            print("\n📈 PERFORMANCE SUMMARY")
            print("="*70)
            print(f"Prediction Accuracy:")
            print(f"  Mean error:      {np.mean(pred_errors):6.2f} cm")
            print(f"  Std deviation:   {np.std(pred_errors):6.2f} cm")
            print(f"  Best:            {np.min(pred_errors):6.2f} cm")
            print(f"  Worst:           {np.max(pred_errors):6.2f} cm")
            print(f"  Success rate:    {success_count}/{len(pred_errors)} ({100*success_count/len(pred_errors):.1f}%)")
            print(f"                   (<10cm threshold)")
            
            if pred_times:
                print(f"\nComputation Speed:")
                print(f"  Mean:            {np.mean(pred_times):6.3f} ms")
                print(f"  Max:             {np.max(pred_times):6.3f} ms")
                print(f"  Min:             {np.min(pred_times):6.3f} ms")
            
            if plate_errors:
                print(f"\nPlate Positioning:")
                print(f"  Mean error:      {np.mean(plate_errors):6.2f} cm")
            
            print("="*70)

# ============================================================================
# VISUALIZATION - COMPLETE FIXED VERSION
# ============================================================================

def create_visualization(results, config=CONFIG):
    """PROPER 3D visualization with CORRECT axes and table representation."""
    
    fig = plt.figure(figsize=(20, 15))
    fig.suptitle('Table Tennis Ball Trajectory System - CORRECTED VISUALIZATION', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    table = config['table']
    plane_y = config['plane_y']
    ball_r = config['ball']['radius']
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
    
    # ==================== 3D VIEW - CORRECTED ====================
    ax1 = fig.add_subplot(2, 3, 1, projection='3d')
    ax1.set_title('3D Trajectory View', fontsize=14, fontweight='bold', pad=20)
    ax1.set_xlabel('X (m)\nLeft/Right', fontsize=11, labelpad=15)
    ax1.set_ylabel('Y (m)\nOpponent → Robot', fontsize=11, labelpad=15) 
    ax1.set_zlabel('Z (m)\nHeight', fontsize=11, labelpad=15)
    
    # Draw PROPER TABLE (matching MuJoCo)
    table_width = 2.74   # Full width
    table_depth = 1.525  # Full depth
    table_height = table['height']
    
    # Table surface (green)
    xx, yy = np.meshgrid(np.linspace(-table_width/2, table_width/2, 10),
                         np.linspace(-table_depth/2, table_depth/2, 10))
    zz = np.full_like(xx, table_height)
    ax1.plot_surface(xx, yy, zz, alpha=0.6, color='forestgreen', shade=True)
    
    # Table edges (white)
    edges_x = [-table_width/2, table_width/2, table_width/2, -table_width/2, -table_width/2]
    edges_y = [-table_depth/2, -table_depth/2, table_depth/2, table_depth/2, -table_depth/2]
    edges_z = [table_height] * 5
    ax1.plot(edges_x, edges_y, edges_z, 'w-', linewidth=3, alpha=0.9)
    
    # Net (simplified)
    net_height = 0.1525
    net_x = [-table_width/2, table_width/2]
    net_z = [table_height, table_height + net_height]
    XX, ZZ = np.meshgrid(net_x, net_z)
    YY = np.zeros_like(XX)
    ax1.plot_surface(XX, YY, ZZ, alpha=0.4, color='white', edgecolor='gray')
    
    # Robot hitting plane (transparent red)
    plane_width, plane_height = 1.5, 1.2
    xx_plane, zz_plane = np.meshgrid([-plane_width/2, plane_width/2], 
                                    [0.0, plane_height])
    yy_plane = np.full_like(xx_plane, plane_y)
    ax1.plot_surface(xx_plane, yy_plane, zz_plane, alpha=0.2, 
                     color='red', shade=True)
    
    # ==================== SIDE VIEW - CORRECTED ====================
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.set_title('Side View (Y-Z Plane)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Y Position (m)\nDistance from Table', fontsize=11)
    ax2.set_ylabel('Z Position (m)\nHeight', fontsize=11)
    ax2.grid(True, alpha=0.3, linestyle='--')
    
    # Draw table area
    table_y_min, table_y_max = -table_depth/2, table_depth/2
    ax2.axvspan(table_y_min, table_y_max, alpha=0.2, color='green', label='Table Area')
    ax2.axhline(table_height, color='darkgreen', linewidth=3, alpha=0.7, label='Table Surface')
    
    # Draw robot plane
    ax2.axvline(plane_y, color='red', linestyle='--', linewidth=3, 
                alpha=0.7, label='Robot Plane')
    
    # Draw net line
    ax2.axvline(0, color='gray', linestyle=':', linewidth=2, alpha=0.5, label='Net')
    
    # ==================== TOP VIEW - CORRECTED ====================
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.set_title('Top View (X-Y Plane)', fontsize=14, fontweight='bold')
    ax3.set_xlabel('X Position (m)\nLeft/Right', fontsize=11)
    ax3.set_ylabel('Y Position (m)\nDistance', fontsize=11)
    ax3.grid(True, alpha=0.3, linestyle='--')
    
    # Draw table
    table_rect = plt.Rectangle((-table_width/2, -table_depth/2), 
                              table_width, table_depth, 
                              fill=True, alpha=0.3, color='green',
                              edgecolor='darkgreen', linewidth=2,
                              label='Table')
    ax3.add_patch(table_rect)
    ax3.axhline(0, color='gray', linestyle=':', alpha=0.7, label='Net')
    ax3.axhline(plane_y, color='red', linestyle='--', linewidth=2, 
                alpha=0.7, label='Robot Plane')
    
    # ==================== IMPACT POINTS - CORRECTED ====================
    ax4 = fig.add_subplot(2, 3, 4)
    ax4.set_title('Impact Points at Robot Plane', fontsize=14, fontweight='bold')
    ax4.set_xlabel('X Position (m)', fontsize=11)
    ax4.set_ylabel('Z Position (m)\nHeight', fontsize=11)
    ax4.grid(True, alpha=0.3, linestyle='--')
    
    # Draw plate area
    plate_size = 0.12
    plate_rect = plt.Rectangle((-plate_size/2, 0.3), plate_size, plate_size,
                              fill=True, alpha=0.3, color='blue',
                              label='Plate Area')
    ax4.add_patch(plate_rect)
    
    # ==================== ERRORS ====================
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.set_title('Prediction Accuracy', fontsize=14, fontweight='bold')
    ax5.set_xlabel('Shot Number', fontsize=11)
    ax5.set_ylabel('Error (cm)', fontsize=11)
    ax5.grid(True, alpha=0.3, linestyle='--')
    
    # ==================== TIMING ====================
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.set_title('Computation Time', fontsize=14, fontweight='bold')
    ax6.set_xlabel('Shot Number', fontsize=11)
    ax6.set_ylabel('Time (ms)', fontsize=11)
    ax6.grid(True, alpha=0.3, linestyle='--')
    
    # Plot trajectories for each shot
    pred_errors = []
    comp_times = []
    plate_contacts = []
    
    for i, shot in enumerate(results):
        color = colors[i]
        label = f'Shot {i+1}'
        
        # ACTUAL trajectory
        traj = shot['actual_traj']
        if len(traj) > 1:
            # 3D plot - ACTUAL trajectory
            ax1.plot(traj[:, 0], traj[:, 1], traj[:, 2], 
                    color=color, linewidth=3, alpha=0.9, label=label, zorder=5)
            
            # Start point
            ax1.scatter(traj[0, 0], traj[0, 1], traj[0, 2],
                       color=color, s=100, marker='o', edgecolors='black', 
                       linewidth=2, zorder=6)
            
            # Side view
            ax2.plot(traj[:, 1], traj[:, 2], color=color, linewidth=2.5, 
                    alpha=0.9, label=label)
            
            # Top view  
            ax3.plot(traj[:, 0], traj[:, 1], color=color, linewidth=2.5,
                    alpha=0.9, label=label)
            
            # Bounce point
            if shot['bounce_point'] is not None:
                bp = shot['bounce_point']
                ax1.scatter(bp[0], bp[1], bp[2], color='orange', s=150, 
                           marker='D', edgecolors='black', zorder=7,
                           label='Bounce' if i == 0 else "")
                ax2.scatter(bp[1], bp[2], color='orange', s=100, marker='D',
                           edgecolors='black')
                ax3.scatter(bp[0], bp[1], color='orange', s=100, marker='D',
                           edgecolors='black')
        
        # PREDICTED trajectory
        if shot['predicted_traj'] is not None and len(shot['predicted_traj']) > 1:
            pred_traj = shot['predicted_traj']
            ax1.plot(pred_traj[:, 0], pred_traj[:, 1], pred_traj[:, 2],
                    color=color, linewidth=2, alpha=0.6, linestyle='--',
                    label=f'Pred {i+1}')
            ax2.plot(pred_traj[:, 1], pred_traj[:, 2], color=color,
                    linewidth=1.5, alpha=0.6, linestyle='--')
            ax3.plot(pred_traj[:, 0], pred_traj[:, 1], color=color,
                    linewidth=1.5, alpha=0.6, linestyle='--')
        
        # IMPACT points
        if shot['actual_intersect'] is not None:
            actual = shot['actual_intersect']
            
            # 3D impact
            ax1.scatter(actual[0], actual[1], actual[2], color=color,
                       s=200, marker='*', edgecolors='black', linewidth=2, zorder=8)
            
            # Impact plot
            ax4.scatter(actual[0], actual[2], color=color, s=150,
                       marker='*', edgecolors='black', linewidth=2,
                       label=f'Actual {i+1}', zorder=5)
            
            if shot['predicted_intersect'] is not None:
                pred = shot['predicted_intersect']
                ax1.scatter(pred[0], pred[1], pred[2], color=color,
                           s=150, marker='X', edgecolors='red', linewidth=2, zorder=7)
                ax4.scatter(pred[0], pred[2], color=color, s=120,
                           marker='X', edgecolors='red', linewidth=1.5,
                           label=f'Predicted {i+1}', zorder=4)
                
                # Error line
                ax4.plot([actual[0], pred[0]], [actual[2], pred[2]],
                        color='gray', linestyle=':', linewidth=2, alpha=0.6)
                
                # Calculate error
                error = np.linalg.norm(pred - actual) * 100
                pred_errors.append(error)
        
        # PLATE contact
        if shot['ball_hit_plate'] and shot['plate_contact_pos'] is not None:
            plate_pos = shot['plate_contact_pos']
            ax4.scatter(plate_pos[0], plate_pos[1], color='cyan', s=100,
                       marker='s', edgecolors='blue', linewidth=2,
                       label='Plate Contact' if i == 0 else "", zorder=6)
            plate_contacts.append(True)
        
        # Computation time
        if shot['prediction_time'] is not None:
            comp_times.append(shot['prediction_time'])
    
    # Plot errors
    if pred_errors:
        bars = ax5.bar(range(1, len(pred_errors) + 1), pred_errors,
                      color='lightcoral', alpha=0.8, edgecolor='darkred', linewidth=1.5)
        ax5.axhline(10, color='green', linestyle='--', linewidth=2, label='10cm Target')
        ax5.axhline(5, color='lime', linestyle='--', linewidth=2, label='5cm Excellent')
        
        for bar in bars:
            height = bar.get_height()
            ax5.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{height:.1f}', ha='center', va='bottom', fontweight='bold')
        
        ax5.legend()
        ax5.set_ylim(0, max(pred_errors) * 1.2)
    
    # Plot computation times
    if comp_times:
        bars = ax6.bar(range(1, len(comp_times) + 1), comp_times,
                      color='lightblue', alpha=0.8, edgecolor='darkblue', linewidth=1.5)
        ax6.axhline(1.0, color='green', linestyle='--', linewidth=2, label='1ms Target')
        
        for bar in bars:
            height = bar.get_height()
            ax6.text(bar.get_x() + bar.get_width()/2., height + 0.05,
                    f'{height:.2f}', ha='center', va='bottom', fontweight='bold')
        
        ax6.legend()
        ax6.set_ylim(0, max(comp_times) * 1.2)
    
    # Set axis limits for proper viewing
    ax1.set_xlim(-1.5, 1.5)
    ax1.set_ylim(-1.5, 2.0)
    ax1.set_zlim(0.0, 1.5)
    ax1.view_init(elev=20, azim=45)
    ax1.legend(fontsize=9, loc='upper left')
    
    ax2.set_xlim(-1.5, 2.0)
    ax2.set_ylim(0.0, 1.5)
    ax2.legend(fontsize=10)
    
    ax3.set_xlim(-1.5, 1.5)
    ax3.set_ylim(-1.5, 2.0)
    ax3.legend(fontsize=10)
    ax3.set_aspect('equal')
    
    ax4.set_xlim(-0.6, 0.6)
    ax4.set_ylim(0.1, 1.0)
    ax4.legend(fontsize=9)
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.94, hspace=0.3, wspace=0.3)
    
    return fig

# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Table Tennis Ball Trajectory Estimation System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python tt_ball_trajectory.py --shots 3 --viewer
  python tt_ball_trajectory.py --shots 5 --no-viewer
  python tt_ball_trajectory.py --no-viz --shots 3 --debug
        """
    )
    
    parser.add_argument('--shots', type=int, default=3, 
                       help='Number of shots (default: 3)')
    parser.add_argument('--viewer', action='store_true', 
                       help='Launch MuJoCo viewer')
    parser.add_argument('--no-viewer', action='store_true',
                       help='Disable MuJoCo viewer')
    parser.add_argument('--no-viz', action='store_true', 
                       help='Skip matplotlib plots')
    parser.add_argument('--model', type=str, default=None, 
                       help='Path to MuJoCo XML')
    parser.add_argument('--debug', action='store_true',
                       help='Enable debug output')
    
    args = parser.parse_args()
    
    if args.model:
        CONFIG['model_path'] = args.model
    
    CONFIG['debug'] = args.debug
    
    print("\n" + "="*70)
    print("TABLE TENNIS BALL TRAJECTORY ESTIMATION SYSTEM")
    print("="*70)
    print(f"Model:          {CONFIG['model_path']}")
    print(f"Ball Speed:     {CONFIG['launch']['vy_range'][0]:.1f}-{CONFIG['launch']['vy_range'][1]:.1f} m/s")
    print(f"Predict at Y:   {CONFIG['prediction']['predict_when_y']} m (EARLY)")
    print(f"Robot Plane:    Y = {CONFIG['plane_y']} m")
    print(f"Table Height:   Z = {CONFIG['table']['height']} m")
    print(f"Ball Radius:    {CONFIG['ball']['radius']} m")
    print(f"Bounce Height:  Z = {CONFIG['table']['height'] + CONFIG['ball']['radius']:.3f} m")
    print(f"Table Bounce:   {CONFIG['table']['restitution']:.2f} (restitution)")
    print("="*70 + "\n")
    
    try:
        sim = TableTennisSimulation(CONFIG)
        use_viewer = args.viewer or (not args.no_viewer)
        results = sim.run_simulation(num_shots=args.shots, use_viewer=use_viewer)
        
        if not args.no_viz and len(results) > 0:
            print("\n📊 Generating visualization...\n")
            fig = create_visualization(results, CONFIG)
            plt.show()
        
        print("\n✅ Completed successfully!\n")
        return 0
        
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}\n")
        return 1
    except KeyboardInterrupt:
        print("\n\n⚠️ Interrupted by user\n")
        return 0
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    exit(main())