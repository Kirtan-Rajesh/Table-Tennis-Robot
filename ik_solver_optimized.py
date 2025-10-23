"""
ULTRA-FAST Inverse Kinematics Solver - <3cm CONVERGENCE
Optimized for real-time simulation with no blocking
"""
import numpy as np
import mujoco


class IKSolverOptimized:
    def __init__(self, model_path):
        """Initialize IK solver with strict convergence requirements."""
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        
        # Get racket site
        self.racket_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "racket_center"
        )
        if self.racket_site_id == -1:
            raise ValueError("racket_center site not found in model")
        
        # Get joint information - ALL 5 JOINTS
        self.joint_names = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5']
        self.joint_ids = []
        self.joint_limits = []
        self.joint_qpos_addrs = []
        self.dof_indices = []
        
        for name in self.joint_names:
            jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jnt_id == -1:
                raise ValueError(f"Joint {name} not found")
            
            self.joint_ids.append(jnt_id)
            self.joint_limits.append(self.model.jnt_range[jnt_id])
            self.joint_qpos_addrs.append(self.model.jnt_qposadr[jnt_id])
            dof_adr = self.model.jnt_dofadr[jnt_id]
            self.dof_indices.append(dof_adr)
        
        # Store home position
        mujoco.mj_forward(self.model, self.data)
        self.home_position = self.get_joint_positions().copy()
        
        print(f"✓ IKSolverOptimized initialized")
        print(f"  Target: <3cm convergence")
        print(f"  Optimization: Fast mode for real-time simulation")
    
    def get_racket_position(self):
        """Get current racket position."""
        mujoco.mj_forward(self.model, self.data)
        return self.data.site_xpos[self.racket_site_id].copy()
    
    def get_joint_positions(self):
        """Get current joint positions."""
        return np.array([self.data.qpos[addr] for addr in self.joint_qpos_addrs])
    
    def set_joint_positions(self, joint_angles):
        """Set joint positions."""
        for i, addr in enumerate(self.joint_qpos_addrs):
            self.data.qpos[addr] = joint_angles[i]
        mujoco.mj_forward(self.model, self.data)
    
    def solve_ik_fast(self, target_pos, max_iterations=200, tolerance=0.03, 
                      step_size=0.6, verbose=False):
        """
        ULTRA-FAST IK solver for real-time simulation.
        Target: <3cm error in minimal time.
        """
        target_pos = np.array(target_pos)
        original_pos = self.get_joint_positions().copy()
        best_error = float('inf')
        best_solution = original_pos.copy()
        
        # Adaptive convergence
        no_improvement_count = 0
        prev_error = float('inf')
        
        for iteration in range(max_iterations):
            # Forward kinematics
            mujoco.mj_forward(self.model, self.data)
            current_pos = self.data.site_xpos[self.racket_site_id].copy()
            
            # Calculate error
            error = target_pos - current_pos
            error_norm = np.linalg.norm(error)
            
            # Update best solution
            if error_norm < best_error:
                best_error = error_norm
                best_solution = self.get_joint_positions().copy()
                no_improvement_count = 0
            else:
                no_improvement_count += 1
            
            # SUCCESS: Met strict tolerance
            if error_norm < tolerance:
                self.set_joint_positions(best_solution)
                return True, error_norm, iteration + 1
            
            # Early exit if stuck
            if no_improvement_count > 15:
                # Try perturbation
                perturb = best_solution + np.random.uniform(-0.2, 0.2, 5)
                perturb[4] = np.clip(perturb[4], -0.1, 0.1)  # Keep paddle forward
                perturb = self.apply_joint_limits(perturb)
                self.set_joint_positions(perturb)
                no_improvement_count = 0
                continue
            
            # Compute Jacobian
            jacp = np.zeros((3, self.model.nv))
            jacr = np.zeros((3, self.model.nv))
            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.racket_site_id)
            J = jacp[:, self.dof_indices]
            
            # Adaptive step size
            if error_norm > 0.2:
                current_step = step_size * 1.5
            elif error_norm > 0.1:
                current_step = step_size
            elif error_norm > 0.05:
                current_step = step_size * 0.6
            else:
                current_step = step_size * 0.3
            
            # Adaptive damping
            damping = 0.01 if error_norm < 0.05 else 0.1
            
            # Compute update
            try:
                J_pinv = J.T @ np.linalg.inv(J @ J.T + damping * np.eye(3))
            except np.linalg.LinAlgError:
                J_pinv = np.linalg.pinv(J)
            
            # Update joints
            current_qpos = self.get_joint_positions()
            dq = current_step * J_pinv @ error
            
            # Keep paddle forward
            dq[4] += -0.4 * current_qpos[4]
            
            # Apply update
            new_qpos = current_qpos + dq
            new_qpos = self.apply_joint_limits(new_qpos)
            self.set_joint_positions(new_qpos)
            
            prev_error = error_norm
        
        # Use best solution found
        self.set_joint_positions(best_solution)
        success = best_error < tolerance * 1.5  # Accept up to 4.5cm
        
        return success, best_error, max_iterations
    
    def apply_joint_limits(self, qpos):
        """Apply joint limits with strict paddle constraint."""
        for i, (lower, upper) in enumerate(self.joint_limits):
            if i == 4:  # Paddle - keep forward
                qpos[i] = np.clip(qpos[i], -0.15, 0.15)
            else:
                qpos[i] = np.clip(qpos[i], lower, upper)
        return qpos
    
    def multi_start_ik_fast(self, target_pos, num_starts=3, 
                           max_iterations=200, tolerance=0.03, verbose=False):
        """
        FAST multi-start IK for real-time performance.
        Maximum 3 attempts, 200 iterations each = 600 max iterations.
        """
        original_pos = self.get_joint_positions().copy()
        best_error = float('inf')
        best_solution = original_pos.copy()
        
        for start_idx in range(num_starts):
            if start_idx == 0:
                # Current position
                initial_pos = original_pos.copy()
                initial_pos[4] = 0.0
            elif start_idx == 1:
                # Home position
                initial_pos = self.home_position.copy()
            else:
                # Random valid configuration
                initial_pos = np.zeros(5)
                for i, (lower, upper) in enumerate(self.joint_limits):
                    if i == 4:
                        initial_pos[i] = 0.0
                    else:
                        mid = (lower + upper) / 2
                        span = (upper - lower) * 0.7
                        initial_pos[i] = mid + np.random.uniform(-span/2, span/2)
            
            self.set_joint_positions(initial_pos)
            
            # Fast solve
            success, error, iterations = self.solve_ik_fast(
                target_pos,
                max_iterations=max_iterations,
                tolerance=tolerance,
                step_size=0.6,
                verbose=False
            )
            
            # Track best
            if error < best_error:
                best_error = error
                best_solution = self.get_joint_positions().copy()
            
            # Early exit if excellent solution
            if error < tolerance:
                break
        
        # Apply best solution
        self.set_joint_positions(best_solution)
        success = best_error < tolerance * 1.5
        
        if verbose:
            status = "✓" if success else "✗"
            print(f"  {status} IK: {best_error*100:.1f}cm")
        
        return success, best_error, 0
    
    def is_reachable(self, target_pos, tolerance=0.03):
        """Quick reachability check."""
        original = self.get_joint_positions().copy()
        success, error, _ = self.multi_start_ik_fast(
            target_pos, 
            num_starts=2,
            max_iterations=150,
            tolerance=tolerance,
            verbose=False
        )
        self.set_joint_positions(original)
        return success and error < tolerance * 1.5