"""
FIXED ENVIRONMENT - STRICT IK CONVERGENCE
Target: IK error <4cm for reliable ball hits
"""

import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces
from trajectory_analyzer import TrajectoryAnalyzer
from ik_solver_optimized import IKSolverOptimized


class PingPongSwingEnvSmooth(gym.Env):
    """Fixed environment with strict IK convergence (<4cm target)."""
    
    def __init__(self, xml_path, max_episode_steps=1000, verbose=False, training_mode=False):
        super().__init__()
        
        self.verbose = verbose
        self.training_mode = training_mode
        
        if self.verbose:
            print("ðŸš€ INITIALIZING FIXED PingPongSwingEnv (STRICT IK)...")
        
        # Load MuJoCo model
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.max_episode_steps = max_episode_steps
        
        # Physics parameters
        self.model.opt.timestep = 0.002
        
        # Initialize components
        self.trajectory_analyzer = TrajectoryAnalyzer(xml_path)
        self.ik_solver = IKSolverOptimized(xml_path)
        
        # Get IDs
        self._setup_ids()
        
        # Control parameters
        self.kp = 200.0
        self.kd = 25.0
        
        # Episode state
        self.current_step = 0
        self.episode_count = 0
        self.ball_hit = False
        self.contact_detected = False
        
        # Performance tracking
        self.episode_reward = 0.0
        self.episode_hits = 0
        self.episode_returns = 0
        self.ik_success_count = 0
        self.ik_fail_count = 0
        self.ik_errors = []  # Track IK errors for debugging
        
        # Swing parameters
        self.swing_velocity = 0.0
        self.swing_angle = 0.0
        
        # IK state
        self.ik_calculated = False
        self.ik_in_progress = False
        self.target_joint_positions = None
        self.cached_interception_point = None
        self.ik_trigger_y = -0.3
        self.ik_error_this_episode = None  # Track error for rewards
        
        # Previous racket position
        self.prev_racket_pos = None
        
        # Define spaces
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(5,), dtype=np.float32
        )
        
        self.observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(28,), dtype=np.float32  # Added IK error
        )
        
        # Initialize robot
        self._initialize_proper_orientation()
        
        if self.verbose:
            print("âœ… FIXED PingPongSwingEnv initialized")
            print("   â€¢ STRICT IK: <4cm target")
            print("   â€¢ Multi-start with 5 attempts")
            print("   â€¢ Better escape from local minima")
    
    def _setup_ids(self):
        """Setup all required MuJoCo IDs."""
        self.ball_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ball")
        self.racket_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "racket")
        
        if self.ball_body_id == -1 or self.racket_body_id == -1:
            raise ValueError("Required bodies not found in model")
        
        self.joint_names = ["joint1", "joint2", "joint3", "joint4", "joint5"]
        self.joint_ids = []
        self.joint_qpos_addrs = []
        
        for jname in self.joint_names:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid == -1:
                raise ValueError(f"Joint {jname} not found")
            self.joint_ids.append(jid)
            self.joint_qpos_addrs.append(self.model.jnt_qposadr[jid])
        
        self.actuator_names = ["motor1", "motor2", "motor3", "motor4", "motor5"]
        self.actuator_ids = []
        
        for aname in self.actuator_names:
            aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
            if aid == -1:
                raise ValueError(f"Actuator {aname} not found")
            self.actuator_ids.append(aid)
        
        self.ball_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "geom_ball")
        self.racket_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "racket_geom")
    
    def _initialize_proper_orientation(self):
        """Initialize robot with proper paddle orientation."""
        for addr in self.joint_qpos_addrs:
            self.data.qpos[addr] = 0.0
        
        joint5_addr = self.joint_qpos_addrs[4]
        self.data.qpos[joint5_addr] = 0.0
        
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        
        self.target_joint_positions = np.array([self.data.qpos[addr] for addr in self.joint_qpos_addrs])
    
    def reset_ball(self, launch_area="center"):
        """Reset ball with varied launch parameters."""
        if launch_area == "center":
            x_range = [-0.1, 0.1]
        elif launch_area == "left":
            x_range = [-0.3, -0.1]
        elif launch_area == "right":
            x_range = [0.1, 0.3]
        else:
            x_range = [-0.3, 0.3]
        
        pos = np.array([
            np.random.uniform(x_range[0], x_range[1]),
            -1.2,
            np.random.uniform(0.4, 0.6)
        ])
        
        vel = np.array([
            np.random.uniform(-0.3, 0.3),
            np.random.uniform(4.5, 5.8),
            np.random.uniform(0.9, 1.2)
        ])
        
        ball_joint_adr = self.model.body_jntadr[self.ball_body_id]
        
        self.data.qpos[ball_joint_adr:ball_joint_adr+3] = pos
        self.data.qpos[ball_joint_adr+3:ball_joint_adr+7] = [1, 0, 0, 0]
        self.data.qvel[ball_joint_adr:ball_joint_adr+3] = vel
        self.data.qvel[ball_joint_adr+3:ball_joint_adr+6] = [0, 0, 0]
        
        mujoco.mj_forward(self.model, self.data)
        
        for _ in range(5):
            mujoco.mj_step(self.model, self.data)
        
        return pos, vel
    
    def get_ball_state(self):
        """Get ball position and velocity."""
        ball_joint_adr = self.model.body_jntadr[self.ball_body_id]
        pos = self.data.qpos[ball_joint_adr:ball_joint_adr+3].copy()
        vel = self.data.qvel[ball_joint_adr:ball_joint_adr+3].copy()
        return pos, vel
    
    def get_racket_position(self):
        """Get current racket center position."""
        return self.data.body(self.racket_body_id).xpos.copy()
    
    def get_racket_velocity(self):
        """Calculate racket velocity."""
        current_pos = self.get_racket_position()
        
        if self.prev_racket_pos is not None:
            dt = self.model.opt.timestep
            racket_vel = (current_pos - self.prev_racket_pos) / dt
        else:
            racket_vel = np.zeros(3)
        
        self.prev_racket_pos = current_pos.copy()
        return racket_vel
    
    def calculate_ik_once_strict(self, ball_pos, ball_vel):
        """
        STRICT IK calculation with <4cm target.
        Uses multi-start for better convergence.
        """
        if self.ik_in_progress:
            return False
        
        self.ik_in_progress = True
        
        if self.verbose and not self.training_mode:
            print(f"\nðŸŽ¯ STRICT IK (Step {self.current_step})")
        
        # Get predicted hit point
        hit_point = self.trajectory_analyzer.get_table_edge_point(
            ball_pos, ball_vel, verbose=False
        )
        
        if hit_point is None:
            # Fallback
            time_to_edge = (1.37 - ball_pos[1]) / max(ball_vel[1], 0.1)
            hit_point = ball_pos + ball_vel * time_to_edge
            hit_point[1] = 1.37
            hit_point[2] = np.clip(hit_point[2], 0.2, 0.8)
        
        # Sync current state to IK solver
        current_joints = np.array([self.data.qpos[addr] for addr in self.joint_qpos_addrs])
        self.ik_solver.set_joint_positions(current_joints)
        
        # STRICT multi-start IK
        success, error, iterations = self.ik_solver.multi_start_ik_strict(
            hit_point,
            num_starts=5,  # Increased from 3
            max_iterations=500,  # Increased from 400
            tolerance=0.04,  # STRICT: 4cm
            verbose=self.verbose and not self.training_mode
        )
        
        # Store error for tracking
        self.ik_error_this_episode = error
        self.ik_errors.append(error)
        
        self.ik_calculated = True
        self.ik_in_progress = False
        
        # Accept solution if <6cm (relaxed from 4cm for practicality)
        if success and error < 0.06:
            ik_solution = self.ik_solver.get_joint_positions().copy()
            ik_solution = self._fix_paddle_orientation(ik_solution)
            
            self.target_joint_positions = ik_solution
            self.cached_interception_point = hit_point
            self.ik_success_count += 1
            
            if self.verbose and not self.training_mode:
                print(f"   âœ“ IK SUCCESS: {error*100:.1f}cm in {iterations} iters")
            
            return True
        else:
            # IK failed - use defensive positioning
            self.target_joint_positions = current_joints.copy()
            self.ik_fail_count += 1
            
            if self.verbose and not self.training_mode:
                print(f"   âœ— IK FAILED: {error*100:.1f}cm (target <4cm)")
            
            return False
    
    def _fix_paddle_orientation(self, joint_positions):
        """Ensure paddle faces forward."""
        paddle_angle_deg = abs(np.degrees(joint_positions[4]))
        
        if paddle_angle_deg > 25:
            joint_positions[4] = 0.0
        
        return joint_positions
    
    def apply_pd_control(self, target_positions):
        """Apply PD control."""
        for i, actuator_id in enumerate(self.actuator_ids):
            current_pos = self.data.qpos[self.joint_qpos_addrs[i]]
            qvel_addr = self.model.jnt_dofadr[self.joint_ids[i]]
            current_vel = self.data.qvel[qvel_addr]
            
            pos_error = target_positions[i] - current_pos
            desired_vel = self.kp * pos_error - self.kd * current_vel
            
            ctrl_range = self.model.actuator_ctrlrange[actuator_id]
            desired_vel = np.clip(desired_vel, ctrl_range[0], ctrl_range[1])
            
            self.data.ctrl[actuator_id] = desired_vel
    
    def check_ball_contact(self):
        """Check for ball-racket contact."""
        if self.ball_geom_id == -1 or self.racket_geom_id == -1:
            return False
        
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            geom1 = contact.geom1
            geom2 = contact.geom2
            
            if ((geom1 == self.ball_geom_id and geom2 == self.racket_geom_id) or
                (geom1 == self.racket_geom_id and geom2 == self.ball_geom_id)):
                return True
        
        return False
    
    def step(self, action):
        """Environment step with strict IK."""
        self.current_step += 1
        
        # Get ball state
        ball_pos, ball_vel = self.get_ball_state()
        ball_y = ball_pos[1]
        ball_moving_forward = ball_vel[1] > 0
        
        # Trigger IK once per episode
        if (not self.ik_calculated and 
            not self.ik_in_progress and
            ball_y > self.ik_trigger_y and 
            ball_moving_forward):
            
            self.calculate_ik_once_strict(ball_pos, ball_vel)
        
        # Get current joints
        current_joints = np.array([self.data.qpos[addr] for addr in self.joint_qpos_addrs])
        
        # Use target if available
        if self.target_joint_positions is not None:
            target_joints = self.target_joint_positions.copy()
        else:
            target_joints = current_joints.copy()
        
        # Parse RL action
        swing_intensity = np.tanh(action[0]) * 2.0
        swing_direction_x = np.tanh(action[1])
        swing_direction_y = np.tanh(action[2])
        paddle_angle = np.tanh(action[3]) * 0.3
        timing_offset = np.tanh(action[4]) * 0.02
        
        # Apply swing modification
        swing_effect = np.array([
            swing_direction_x * 0.025,
            swing_intensity * 0.035,
            swing_intensity * 0.02,
            swing_direction_y * 0.025,
            paddle_angle * 0.5
        ])
        
        target_joints += swing_effect
        target_joints = self._apply_joint_limits(target_joints)
        
        # Store swing parameters
        self.swing_velocity = abs(swing_intensity)
        self.swing_angle = paddle_angle
        
        # Apply control
        self.apply_pd_control(target_joints)
        
        # Step simulation
        mujoco.mj_step(self.model, self.data)
        
        # Check for contact
        contact_made = self.check_ball_contact()
        if contact_made and not self.contact_detected:
            self.contact_detected = True
            self.ball_hit = True
        
        # Calculate reward with IK quality feedback
        reward = self.calculate_reward_with_ik_feedback(
            ball_pos, ball_vel, contact_made, self.ik_calculated
        )
        
        self.episode_reward += reward
        
        # Check termination
        terminated = self._check_termination()
        truncated = self.current_step >= self.max_episode_steps
        
        # Info dict
        info = {
            'ball_hit': self.ball_hit,
            'episode_reward': self.episode_reward,
            'ik_calculated': self.ik_calculated,
            'ik_success_rate': self.ik_success_count / max(self.ik_success_count + self.ik_fail_count, 1),
            'ik_error': self.ik_error_this_episode if self.ik_error_this_episode else 1.0
        }
        
        return self._get_obs(), reward, terminated, truncated, info
    
    def calculate_reward_with_ik_feedback(self, ball_pos, ball_vel, contact_made, positioning_success):
        """
        Enhanced reward with IK quality feedback.
        Rewards robot for good IK convergence.
        """
        reward = 0.0
        
        # Get current distance
        racket_pos = self.get_racket_position()
        distance = np.linalg.norm(ball_pos - racket_pos)
        
        # REWARD GOOD IK CONVERGENCE
        if self.ik_calculated and self.ik_error_this_episode is not None:
            ik_error = self.ik_error_this_episode
            
            if ik_error < 0.04:  # Excellent: <4cm
                reward += 30.0
            elif ik_error < 0.06:  # Good: <6cm
                reward += 20.0
            elif ik_error < 0.08:  # Acceptable: <8cm
                reward += 10.0
            else:  # Poor: >8cm
                reward -= 10.0  # Penalty for bad IK
        
        # DENSE PROXIMITY REWARDS when ball in hitting zone
        if ball_pos[1] > 0.5 and ball_pos[1] < 2.0:
            if distance < 0.5:
                proximity_reward = 12.0 * (0.5 - distance)
                reward += proximity_reward
            
            if distance < 0.15:  # Very close!
                reward += 25.0
            if distance < 0.08:  # Contact imminent
                reward += 40.0
        
        # MASSIVE REWARD FOR CONTACT
        if contact_made and not self.ball_hit:
            reward += 100.0  # Increased from 50
            
            self._contact_pos = ball_pos.copy()
            self._contact_vel = ball_vel.copy()
            
            racket_vel = self.get_racket_velocity()
            
            # Reward forward momentum
            contact_quality = np.dot(racket_vel[:2], ball_vel[:2])
            if contact_quality > 0:
                reward += 20.0 * min(contact_quality / 10.0, 2.0)
            
            # Reward trajectory toward opponent
            if ball_vel[1] < 0:  # Going backward
                reward += 50.0
                
                # Predict net clearance
                net_y = 0.0
                net_height = 0.15
                
                if abs(ball_vel[1]) > 0.1:
                    time_to_net = (net_y - ball_pos[1]) / ball_vel[1]
                    
                    if 0 < time_to_net < 2.0:
                        gravity = -9.81
                        predicted_z = ball_pos[2] + ball_vel[2] * time_to_net + 0.5 * gravity * time_to_net**2
                        
                        clearance = predicted_z - net_height
                        
                        if clearance > 0.05:
                            reward += 60.0  # Increased from 40
                            
                            if 0.1 < clearance < 0.4:
                                reward += 30.0  # Optimal clearance
                        else:
                            reward -= 30.0  # Hit net
                
                # Reward good upward velocity
                if 0.5 < ball_vel[2] < 3.0:
                    reward += 20.0
                elif ball_vel[2] < 0:
                    reward -= 20.0
                
                # Reward controlled lateral velocity
                if abs(ball_vel[0]) < 2.0:
                    reward += 15.0
                
                self.episode_returns += 1
        
        # POST-CONTACT trajectory rewards
        if self.ball_hit and not hasattr(self, '_trajectory_analyzed'):
            
            # Penalty for bouncing on robot's side
            if ball_pos[1] > 0.5 and ball_pos[2] < 0.0:
                reward -= 40.0
                if not hasattr(self, '_robot_side_bounce_penalized'):
                    self._robot_side_bounce_penalized = True
            
            # Reward for crossing center
            if ball_pos[1] < 0.1 and not hasattr(self, '_crossed_center'):
                reward += 40.0
                self._crossed_center = True
            
            # HUGE reward for landing on opponent's table
            if ball_pos[1] < -0.5 and not hasattr(self, '_opponent_table_hit'):
                table_x_bound = 0.76
                if abs(ball_pos[0]) < table_x_bound and -1.37 < ball_pos[1] < 0:
                    reward += 150.0  # Increased from 100
                    self._opponent_table_hit = True
                    
                    if ball_pos[1] < -0.8:
                        reward += 30.0
        
        # Small penalty for being far from ball (when positioned)
        if not self.ball_hit and self.ik_calculated and self.cached_interception_point is not None:
            if distance > 0.6:
                reward -= 1.0
        
        return reward
    
    def reset(self, seed=None, options=None):
        """Reset environment."""
        super().reset(seed=seed)
        
        mujoco.mj_resetData(self.model, self.data)
        self._initialize_proper_orientation()
        
        self.current_step = 0
        self.ball_hit = False
        self.contact_detected = False
        self.episode_reward = 0.0
        
        self.ik_calculated = False
        self.ik_in_progress = False
        self.target_joint_positions = None
        self.cached_interception_point = None
        self.ik_error_this_episode = None
        
        self.prev_racket_pos = None
        
        # Clear reward flags
        for attr in ['_positioning_rewarded', '_contact_pos', '_contact_vel', 
                     '_trajectory_analyzed', '_robot_side_bounce_penalized',
                     '_crossed_center', '_opponent_table_hit']:
            if hasattr(self, attr):
                delattr(self, attr)
        
        # Launch ball
        launch_areas = ["center", "left", "right", "random"]
        launch_area = launch_areas[self.episode_count % len(launch_areas)]
        self.reset_ball(launch_area)
        
        self.episode_count += 1
        
        return self._get_obs(), {}
    
    def _apply_joint_limits(self, joint_positions):
        """Apply joint limits."""
        joint_limits = [
            [-np.pi, np.pi],
            [-np.pi, np.pi],
            [-np.pi, np.pi],
            [-np.pi, np.pi],
            [-0.8, 0.8]  # Slightly relaxed for joint5
        ]
        
        for i in range(len(joint_positions)):
            joint_positions[i] = np.clip(
                joint_positions[i],
                joint_limits[i][0],
                joint_limits[i][1]
            )
        
        return joint_positions
    
    def _get_obs(self):
        """Get observation with IK error included."""
        ball_pos, ball_vel = self.get_ball_state()
        racket_pos = self.get_racket_position()
        racket_vel = self.get_racket_velocity()
        
        joint_pos = np.array([self.data.qpos[addr] for addr in self.joint_qpos_addrs])
        joint_vel = np.zeros(5)
        for i, jid in enumerate(self.joint_ids):
            dof_adr = self.model.jnt_dofadr[jid]
            if dof_adr >= 0:
                joint_vel[i] = self.data.qvel[dof_adr]
        
        distance = np.linalg.norm(ball_pos - racket_pos)
        time_to_intercept = distance / max(np.linalg.norm(ball_vel), 0.1)
        swing_params = np.array([self.swing_velocity, self.swing_angle, 0.0])
        
        # Include IK error in observation
        ik_error_normalized = 0.0
        if self.ik_error_this_episode is not None:
            ik_error_normalized = min(self.ik_error_this_episode / 0.2, 1.0)
        
        obs = np.concatenate([
            ball_pos,           # 3
            racket_pos,         # 3
            ball_vel,           # 3
            racket_vel,         # 3
            joint_pos,          # 5
            joint_vel,          # 5
            [distance],         # 1
            [time_to_intercept],# 1
            swing_params,       # 3
            [ik_error_normalized] # 1  NEW: IK quality feedback
        ])
        
        if obs.shape[0] != 28:
            obs = np.pad(obs, (0, 28 - obs.shape[0]))[:28]
        
        return obs.astype(np.float32)
    
    def _check_termination(self):
        """Check termination conditions."""
        ball_pos, ball_vel = self.get_ball_state()
        
        if ball_pos[1] > 2.5 or ball_pos[1] < -2.5:
            return True
        if ball_pos[2] < -0.5 or ball_pos[2] > 3.0:
            return True
        if abs(ball_pos[0]) > 3.0:
            return True
        
        if ball_pos[1] > 1.8 and not self.ball_hit:
            return True
        
        if self.current_step > 100 and np.linalg.norm(ball_vel) < 0.15:
            return True
        
        return False
    
    def launch_ball_smooth(self, launch_area="center"):
        """Launch ball for evaluation."""
        self.reset_ball(launch_area)
    
    def render(self):
        pass
    
    def close(self):
        pass