# ball_ode_predictor.py - COMPLETE CORRECTED VERSION
import numpy as np

# In ball_ode_predictor.py - use correct table height
def predict_intersection_ballistic(pos, vel, spin=None,
                                   dt=0.002, max_steps=1000,
                                   plane_y=1.37,
                                   m=0.0027, r=0.02, Cd=0.05, rho=0.5,
                                   mag_coeff=0.0,
                                   table_height=0.76, table_width=1.37, table_depth=0.7625,  # TABLE HEIGHT = 0.76m
                                   table_restitution=0.75, table_friction=0.02,
                                   debug=False):
    """
    PREDICTOR WITH CORRECT TABLE HEIGHT (0.76m)
    """
    
    # Initialize state
    pos = np.array(pos, dtype=np.float64).copy()
    vel = np.array(vel, dtype=np.float64).copy()
    
    # Physics constants
    g = np.array([0.0, 0.0, -9.81])
    A = np.pi * r * r
    
    # Table bounds (using HALF dimensions)
    table_x_min = -table_width
    table_x_max = table_width
    table_y_min = -table_depth  
    table_y_max = table_depth
    bounce_z = table_height + r  # Ball CENTER at bounce
    
    if debug:
        print(f"🎯 PREDICTOR: Ball starts at z={pos[2]:.3f}, Table at z={table_height:.3f}")
        print(f"   Bounce height (ball center): z={bounce_z:.3f}")
        print(f"   Table bounds: X=[{table_x_min:.2f}, {table_x_max:.2f}], Y=[{table_y_min:.2f}, {table_y_max:.2f}]")
    
    # Early rejection
    if vel[1] <= 0.3 or pos[1] >= plane_y:
        if debug: print("✗ Ball not moving toward robot or past plane")
        return None, None, None
    
    # Check if starting position makes sense (should be above table)
    if pos[2] < table_height:
        if debug: print(f"✗ Ball starts below table (z={pos[2]:.3f} < {table_height:.3f})")
        return None, None, None
    
    trajectory = [pos.copy()]
    times = [0.0]
    t = 0.0
    bounced = False
    
    
    def acceleration(v, omega_vec=None):
        """Simplified acceleration - minimal drag for table tennis"""
        v_norm = np.linalg.norm(v)
        if v_norm < 1e-12:
            return g
        
        # SMALL drag force only (reduced for table tennis)
        drag_magnitude = 0.5 * rho * Cd * A * v_norm * v_norm
        drag_accel = -drag_magnitude * v / (v_norm * m)
        
        # Magnus effect (disabled by default)
        if omega_vec is not None and np.linalg.norm(omega_vec) > 1e-6:
            magnus_force = mag_coeff * np.cross(omega_vec, v)
            magnus_accel = magnus_force / m
        else:
            magnus_accel = np.zeros(3)
        
        return g + drag_accel + magnus_accel
    
    # FAST Euler integration (good enough for table tennis, faster than RK4)
    for step in range(max_steps):
        # Store previous state for interpolation
        pos_prev = pos.copy()
        vel_prev = vel.copy()
        
        # Euler integration (faster than RK4, sufficient for this application)
        accel = acceleration(vel, spin)
        vel = vel + accel * dt
        pos = pos + vel * dt
        t += dt
        
        # Store trajectory (sparse to save memory)
        if step % 5 == 0:
            trajectory.append(pos.copy())
            times.append(t)
        
        # ===== BOUNCE DETECTION =====
        if not bounced and pos_prev[2] > bounce_z and pos[2] <= bounce_z:
            # Ball crossing table surface downward
            # Check if bounce is within table bounds
            in_x = table_x_min <= pos[0] <= table_x_max
            in_y = table_y_min <= pos[1] <= table_y_max
            
            if in_x and in_y:
                # Interpolate to exact bounce point
                frac = (pos_prev[2] - bounce_z) / (pos_prev[2] - pos[2] + 1e-12)
                bounce_pos = pos_prev + frac * (pos - pos_prev)
                bounce_vel = vel_prev + frac * (vel - vel_prev)
                
                if debug:
                    print(f"  🎾 BOUNCE at t={t:.3f}s")
                    print(f"     pos: [{bounce_pos[0]:+.3f}, {bounce_pos[1]:+.3f}, {bounce_pos[2]:+.3f}]")
                    print(f"     vel_before: [{bounce_vel[0]:+.2f}, {bounce_vel[1]:+.2f}, {bounce_vel[2]:+.2f}]")
                
                # After bounce physics (around line 93)
                bounce_vel[2] = -bounce_vel[2] * table_restitution

                # ADD EMPIRICAL CORRECTION for systematic error
                # MuJoCo loses ~3% more energy than simple model
                bounce_vel[2] *= 0.97  # Reduce upward velocity slightly

                # Apply friction to horizontal components
                friction_factor = (1.0 - table_friction)
                bounce_vel[0] *= friction_factor
                bounce_vel[1] *= friction_factor
                
                if debug:
                    print(f"     vel_after:  [{bounce_vel[0]:+.2f}, {bounce_vel[1]:+.2f}, {bounce_vel[2]:+.2f}]")
                
                # Update state
                pos = bounce_pos
                pos[2] = bounce_z + 0.001  # Ensure above table
                vel = bounce_vel
                bounced = True
                
                # Store bounce point
                trajectory.append(pos.copy())
                times.append(t)
        
        # ===== ROBOT PLANE INTERSECTION =====
        if pos_prev[1] < plane_y <= pos[1]:
            # Ball crossing robot plane - interpolate to exact intersection
            frac = (plane_y - pos_prev[1]) / (pos[1] - pos_prev[1] + 1e-12)
            intersect_pos = pos_prev + frac * (pos - pos_prev)
            intersect_t = t - dt + frac * dt
            
            if debug:
                print(f"  ✅ INTERSECTION at t={intersect_t:.3f}s")
                print(f"     pos: [{intersect_pos[0]:+.3f}, {intersect_pos[1]:+.3f}, {intersect_pos[2]:+.3f}]")
            
            # Store final point
            trajectory.append(intersect_pos.copy())
            times.append(intersect_t)
            
            return np.array(trajectory), np.array(times), intersect_pos
        
        # ===== TERMINATION CONDITIONS =====
        # Ball fell below table
        if pos[2] < table_height - 0.2:
            if debug: 
                print(f"  ✗ Ball fell below table (z={pos[2]:.3f})")
            break
        
        # Ball moving away from robot after bounce
        if bounced and vel[1] < 0:
            if debug: 
                print(f"  ✗ Ball moving away after bounce (vy={vel[1]:.2f})")
            break
        
        # Ball went too far past robot
        if pos[1] > plane_y + 1.0:
            if debug:
                print(f"  ✗ Ball went past robot (y={pos[1]:.3f})")
            break
        
        # Timeout safety
        if t > 2.0:  # 2 second timeout
            if debug: 
                print(f"  ✗ Prediction timeout (t={t:.1f}s)")
            break
    
    if debug:
        print(f"  ❌ No intersection found")
        print(f"     Final pos: [{pos[0]:+.3f}, {pos[1]:+.3f}, {pos[2]:+.3f}]")
        print(f"     Final vel: [{vel[0]:+.2f}, {vel[1]:+.2f}, {vel[2]:+.2f}]")
        print(f"     Bounced: {bounced}")
    
    # Return trajectory even if no intersection (for debugging)
    if len(trajectory) > 1:
        return np.array(trajectory), np.array(times), None
    
    return None, None, None


# Example usage and testing
if __name__ == "__main__":
    # Test the predictor with a simple trajectory
    test_pos = [0.0, -1.0, 1.0]  # Start from opponent's side
    test_vel = [0.0, 5.0, 0.0]   # Forward velocity only
    
    print("Testing ball trajectory predictor...")
    trajectory, times, intersection = predict_intersection_ballistic(
        test_pos, test_vel, debug=True
    )
    
    if intersection is not None:
        print(f"\n🎯 SUCCESS: Ball will hit at {intersection}")
        print(f"   Trajectory points: {len(trajectory)}")
        print(f"   Total time: {times[-1]:.3f}s")
    else:
        print("\n❌ FAILED: No intersection found")