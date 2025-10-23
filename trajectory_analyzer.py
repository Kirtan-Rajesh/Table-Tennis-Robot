"""
Optimized Trajectory Analyzer - Fast & Accurate Ball Prediction
Uses MuJoCo's physics engine for perfect accuracy
"""
import numpy as np
import mujoco


class TrajectoryAnalyzer:
    def __init__(self, model_path=None):
        """Initialize trajectory analyzer."""
        self.model = None
        self.data = None
        self.ball_body_id = None
        
        # Robot's reachable hitting zone (calibrated)
        self.hitting_zone = {
            'x_min': -0.3,   # Left boundary
            'x_max': 0.5,    # Right boundary
            'y_min': 1.20,   # Near boundary
            'y_max': 1.50,   # Far boundary
            'z_min': 0.1,    # Low boundary
            'z_max': 1.0     # High boundary
        }
        
        # Table parameters
        self.table_edge_y = 1.37  # Robot's side of table
        self.table_center_z = -0.76
        
        print("✓ TrajectoryAnalyzer initialized")
        print(f"  Hitting zone: X[{self.hitting_zone['x_min']:.2f}, {self.hitting_zone['x_max']:.2f}], "
              f"Z[{self.hitting_zone['z_min']:.2f}, {self.hitting_zone['z_max']:.2f}]")
        
        if model_path is not None:
            self.load_model(model_path)
    
    def load_model(self, model_path):
        """Load MuJoCo model for physics simulation."""
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        
        self.ball_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "ball"
        )
        if self.ball_body_id == -1:
            raise ValueError("Ball body not found in model")
        
        print(f"✓ MuJoCo model loaded")
    
    def predict_trajectory_fast(self, pos, vel, max_steps=2000):
        """
        Fast trajectory prediction using MuJoCo physics.
        Optimized for speed with early termination.
        """
        if self.model is None:
            raise RuntimeError("Model not loaded")
        
        # Reset simulation
        mujoco.mj_resetData(self.model, self.data)
        
        # Set ball state
        ball_joint_adr = self.model.body_jntadr[self.ball_body_id]
        
        self.data.qpos[ball_joint_adr:ball_joint_adr+3] = pos
        self.data.qpos[ball_joint_adr+3:ball_joint_adr+7] = [1, 0, 0, 0]
        self.data.qvel[ball_joint_adr:ball_joint_adr+3] = vel
        self.data.qvel[ball_joint_adr+3:ball_joint_adr+6] = [0, 0, 0]
        
        mujoco.mj_forward(self.model, self.data)
        
        # Simulate trajectory
        trajectory = []
        target_y = self.table_edge_y
        
        for step in range(max_steps):
            current_pos = self.data.qpos[ball_joint_adr:ball_joint_adr+3].copy()
            trajectory.append(current_pos)
            
            # Early exit if we've passed the target plane
            if current_pos[1] > target_y + 0.5:
                break
            
            # Step simulation
            mujoco.mj_step(self.model, self.data)
            
            # Get current state for termination checks
            ball_pos = self.data.qpos[ball_joint_adr:ball_joint_adr+3]
            ball_vel = self.data.qvel[ball_joint_adr:ball_joint_adr+3]
            
            # Termination conditions
            if ball_pos[2] < -1.0:  # Below ground
                break
            if abs(ball_pos[1]) > 3.0:  # Too far
                break
            if np.linalg.norm(ball_vel) < 0.05 and ball_pos[2] < 0:
                break
        
        return np.array(trajectory) if trajectory else np.array([pos])
    
    def get_table_edge_point(self, pos, vel, verbose=False):
        """
        Get intersection point at table edge (Y=1.37m).
        Returns [x, y, z] coordinates where ball crosses the plane.
        
        This is the PRIMARY method for getting hit points.
        """
        # Predict trajectory
        trajectory = self.predict_trajectory_fast(pos, vel, max_steps=2000)
        
        if len(trajectory) < 2:
            return None
        
        # Find crossing of table edge plane
        plane_y = self.table_edge_y
        
        for i in range(len(trajectory) - 1):
            p1 = trajectory[i]
            p2 = trajectory[i + 1]
            
            # Check if crosses plane (moving forward)
            if p1[1] < plane_y <= p2[1]:
                # Linear interpolation
                t = (plane_y - p1[1]) / (p2[1] - p1[1] + 1e-10)
                x = p1[0] + t * (p2[0] - p1[0])
                z = p1[2] + t * (p2[2] - p1[2])
                
                intersection = np.array([x, plane_y, z])
                
                if verbose:
                    reachable = self.is_position_reachable(intersection)
                    status = "✓ REACHABLE" if reachable else "✗ OUT OF RANGE"
                    print(f"  Intersection: X={x:.3f}, Y={plane_y:.3f}, Z={z:.3f} | {status}")
                
                return intersection
        
        if verbose:
            print(f"  ✗ No intersection found with Y={plane_y}m plane")
        
        return None
    
    def is_position_reachable(self, pos):
        """Check if position is within robot's hitting zone."""
        x, y, z = pos
        return (
            self.hitting_zone['x_min'] <= x <= self.hitting_zone['x_max'] and
            self.hitting_zone['y_min'] <= y <= self.hitting_zone['y_max'] and
            self.hitting_zone['z_min'] <= z <= self.hitting_zone['z_max']
        )
    
    def get_reachability_info(self, pos):
        """Get detailed reachability information."""
        x, y, z = pos
        
        x_ok = self.hitting_zone['x_min'] <= x <= self.hitting_zone['x_max']
        y_ok = self.hitting_zone['y_min'] <= y <= self.hitting_zone['y_max']
        z_ok = self.hitting_zone['z_min'] <= z <= self.hitting_zone['z_max']
        
        # Calculate distances to bounds
        x_dist = 0.0
        if x < self.hitting_zone['x_min']:
            x_dist = self.hitting_zone['x_min'] - x
        elif x > self.hitting_zone['x_max']:
            x_dist = x - self.hitting_zone['x_max']
        
        y_dist = 0.0
        if y < self.hitting_zone['y_min']:
            y_dist = self.hitting_zone['y_min'] - y
        elif y > self.hitting_zone['y_max']:
            y_dist = y - self.hitting_zone['y_max']
        
        z_dist = 0.0
        if z < self.hitting_zone['z_min']:
            z_dist = self.hitting_zone['z_min'] - z
        elif z > self.hitting_zone['z_max']:
            z_dist = z - self.hitting_zone['z_max']
        
        return {
            'reachable': x_ok and y_ok and z_ok,
            'x_ok': x_ok,
            'y_ok': y_ok,
            'z_ok': z_ok,
            'x_distance': x_dist,
            'y_distance': y_dist,
            'z_distance': z_dist,
            'total_distance': np.sqrt(x_dist**2 + y_dist**2 + z_dist**2)
        }
    
    def find_table_edge_intersection(self, pos, vel, check_reachability=False, verbose=True):
        """
        Find intersection with table edge plane.
        Returns (intersection_point, time_to_hit) or (None, None).
        """
        trajectory = self.predict_trajectory_fast(pos, vel, max_steps=2000)
        
        if len(trajectory) < 2:
            return None, None
        
        plane_y = self.table_edge_y
        
        for i in range(len(trajectory) - 1):
            p1 = trajectory[i]
            p2 = trajectory[i + 1]
            
            if p1[1] < plane_y <= p2[1]:
                t = (plane_y - p1[1]) / (p2[1] - p1[1] + 1e-10)
                x = p1[0] + t * (p2[0] - p1[0])
                z = p1[2] + t * (p2[2] - p1[2])
                
                intersection = np.array([x, plane_y, z])
                time_to_hit = (i + t) * self.model.opt.timestep
                
                if not check_reachability:
                    return intersection, time_to_hit
                
                if self.is_position_reachable(intersection):
                    return intersection, time_to_hit
        
        return None, None
    
    def calibrate_workspace(self, ik_solver, x_samples=10, z_samples=10):
        """Calibrate robot's reachable workspace."""
        print("\n" + "="*60)
        print("CALIBRATING WORKSPACE")
        print("="*60)
        
        x_vals = np.linspace(-0.5, 0.7, x_samples)
        z_vals = np.linspace(0.0, 1.2, z_samples)
        
        reachable_points = []
        
        for x in x_vals:
            for z in z_vals:
                target_pos = [x, self.table_edge_y, z]
                if ik_solver.is_reachable(target_pos, tolerance=0.03):
                    reachable_points.append([x, z])
        
        if not reachable_points:
            print("⚠️  No reachable points found!")
            return False
        
        reachable_points = np.array(reachable_points)
        
        x_min, z_min = reachable_points.min(axis=0)
        x_max, z_max = reachable_points.max(axis=0)
        
        margin = 0.05
        self.hitting_zone['x_min'] = x_min + margin
        self.hitting_zone['x_max'] = x_max - margin
        self.hitting_zone['z_min'] = z_min + margin
        self.hitting_zone['z_max'] = z_max - margin
        
        print(f"\n✓ Calibration complete!")
        print(f"  Reachable points: {len(reachable_points)}")
        print(f"  X: [{self.hitting_zone['x_min']:.3f}, {self.hitting_zone['x_max']:.3f}]")
        print(f"  Z: [{self.hitting_zone['z_min']:.3f}, {self.hitting_zone['z_max']:.3f}]")
        print("="*60)
        
        return True