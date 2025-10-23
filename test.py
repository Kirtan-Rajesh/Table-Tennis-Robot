#!/usr/bin/env python3
"""
QUICK DEMONSTRATION SCRIPT
Simple test to verify IK and trajectory prediction are working
"""

import numpy as np
import mujoco
import mujoco.viewer
import time
from trajectory_analyzer import TrajectoryAnalyzer
from ik_solver_optimized import IKSolverOptimized

MODEL_PATH = "/home/kirtan/mujoco_env/pingpong_robot/models/pingpong_robot.xml"


def test_ik_accuracy():
    """Test IK solver accuracy independently."""
    print("\n" + "="*60)
    print("TESTING IK SOLVER ACCURACY")
    print("="*60)
    
    ik_solver = IKSolverOptimized(MODEL_PATH)
    
    # Test points within workspace
    test_points = [
        [0.0, 1.37, 0.4],   # Center
        [0.2, 1.37, 0.5],   # Right
        [-0.2, 1.37, 0.45], # Left
        [0.1, 1.37, 0.7],   # High
        [-0.1, 1.37, 0.3],  # Low
    ]
    
    print(f"\nTesting {len(test_points)} points...")
    
    successes = 0
    for i, target in enumerate(test_points):
        print(f"\n  Point {i+1}: X={target[0]:.2f}, Y={target[1]:.2f}, Z={target[2]:.2f}")
        
        start_time = time.time()
        success, error, _ = ik_solver.multi_start_ik_fast(
            target,
            num_starts=3,
            max_iterations=200,
            tolerance=0.03,
            verbose=False
        )
        elapsed = (time.time() - start_time) * 1000
        
        if success:
            successes += 1
            print(f"    ✓ SUCCESS: {error*100:.1f}cm error in {elapsed:.0f}ms")
        else:
            print(f"    ✗ FAILED: {error*100:.1f}cm error")
    
    print(f"\n{'='*60}")
    print(f"IK Test Results: {successes}/{len(test_points)} successful")
    print(f"{'='*60}")
    
    return successes == len(test_points)


def test_trajectory_prediction():
    """Test trajectory prediction accuracy."""
    print("\n" + "="*60)
    print("TESTING TRAJECTORY PREDICTION")
    print("="*60)
    
    analyzer = TrajectoryAnalyzer(MODEL_PATH)
    
    # Test ball launches
    test_launches = [
        {"name": "Center", "pos": [0.0, -1.3, 0.5], "vel": [0.0, 5.2, 1.0]},
        {"name": "Right", "pos": [0.3, -1.2, 0.55], "vel": [-0.2, 5.5, 1.05]},
        {"name": "Left", "pos": [-0.25, -1.4, 0.48], "vel": [0.3, 5.0, 0.95]},
    ]
    
    print(f"\nTesting {len(test_launches)} trajectories...")
    
    successes = 0
    for launch in test_launches:
        print(f"\n  {launch['name']}:")
        print(f"    Launch: pos={launch['pos']}, vel={launch['vel']}")
        
        hit_point = analyzer.get_table_edge_point(
            np.array(launch['pos']),
            np.array(launch['vel']),
            verbose=False
        )
        
        if hit_point is not None:
            reachable = analyzer.is_position_reachable(hit_point)
            status = "✓ REACHABLE" if reachable else "⚠️  OUT OF RANGE"
            print(f"    Hit point: X={hit_point[0]:.3f}, Z={hit_point[2]:.3f}")
            print(f"    Status: {status}")
            
            if reachable:
                successes += 1
        else:
            print(f"    ✗ No intersection found")
    
    print(f"\n{'='*60}")
    print(f"Prediction Test Results: {successes}/{len(test_launches)} reachable")
    print(f"{'='*60}")
    
    return successes > 0


def quick_visual_demo():
    """Quick visual demonstration with one ball launch."""
    print("\n" + "="*60)
    print("QUICK VISUAL DEMONSTRATION")
    print("="*60)
    
    # Load model
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    
    # Initialize components
    analyzer = TrajectoryAnalyzer(MODEL_PATH)
    ik_solver = IKSolverOptimized(MODEL_PATH)
    
    # Get IDs
    ball_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ball")
    joint_names = ["joint1", "joint2", "joint3", "joint4", "joint5"]
    joint_qpos_addrs = []
    
    for jname in joint_names:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        joint_qpos_addrs.append(model.jnt_qposadr[jid])
    
    # Initialize robot to home
    for addr in joint_qpos_addrs:
        data.qpos[addr] = 0.0
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    
    print("\n✓ Components initialized")
    
    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
        viewer.cam.distance = 4.5
        viewer.cam.elevation = -20
        viewer.cam.azimuth = 90
        viewer.cam.lookat[:] = [0, 0.5, 0.5]
        
        print("✓ Viewer launched")
        
        # Stabilize
        for _ in range(50):
            mujoco.mj_step(model, data)
            viewer.sync()
        
        # Launch ball
        ball_pos = np.array([0.1, -1.3, 0.5])
        ball_vel = np.array([-0.1, 5.2, 1.0])
        
        ball_joint_adr = model.body_jntadr[ball_body_id]
        data.qpos[ball_joint_adr:ball_joint_adr+3] = ball_pos
        data.qpos[ball_joint_adr+3:ball_joint_adr+7] = [1, 0, 0, 0]
        data.qvel[ball_joint_adr:ball_joint_adr+3] = ball_vel
        data.qvel[ball_joint_adr+3:ball_joint_adr+6] = [0, 0, 0]
        
        mujoco.mj_forward(model, data)
        
        print("\n🎾 Ball launched!")
        
        # Let ball start moving
        for _ in range(10):
            mujoco.mj_step(model, data)
            viewer.sync()
        
        # Predict and calculate IK
        print("\n⚡ Predicting trajectory and calculating IK...")
        
        ball_pos_current = data.qpos[ball_joint_adr:ball_joint_adr+3].copy()
        ball_vel_current = data.qvel[ball_joint_adr:ball_joint_adr+3].copy()
        
        hit_point = analyzer.get_table_edge_point(ball_pos_current, ball_vel_current, verbose=True)
        
        if hit_point is not None:
            # Sync IK solver
            current_joints = np.array([data.qpos[addr] for addr in joint_qpos_addrs])
            ik_solver.set_joint_positions(current_joints)
            
            # Calculate IK
            success, error, _ = ik_solver.multi_start_ik_fast(
                hit_point,
                num_starts=3,
                max_iterations=200,
                tolerance=0.03,
                verbose=True
            )
            
            if success:
                # Apply IK solution
                ik_solution = ik_solver.get_joint_positions()
                for i, addr in enumerate(joint_qpos_addrs):
                    data.qpos[addr] = ik_solution[i]
                
                for jname in joint_names:
                    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
                    qvel_addr = model.jnt_dofadr[jid]
                    data.qvel[qvel_addr] = 0.0
                
                mujoco.mj_forward(model, data)
                
                print("✓ Robot positioned!")
        
        # Continue simulation
        print("\n🎬 Watching ball trajectory...")
        
        step_count = 0
        while step_count < 1000 and viewer.is_running():
            mujoco.mj_step(model, data)
            viewer.sync()
            
            ball_pos = data.qpos[ball_joint_adr:ball_joint_adr+3]
            
            if ball_pos[1] > 2.0 or ball_pos[2] < -0.5:
                break
            
            step_count += 1
        
        print("\n✓ Demo complete!")
        print("   Close viewer to exit...")
        
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.01)


def main():
    print("\n" + "="*70)
    print("PING PONG ROBOT - QUICK VERIFICATION")
    print("="*70)
    print("\nThis script verifies that:")
    print("  1. IK solver achieves <3cm accuracy")
    print("  2. Trajectory prediction works correctly")
    print("  3. Visual demonstration runs smoothly")
    
    try:
        # Test 1: IK Accuracy
        ik_ok = test_ik_accuracy()
        
        # Test 2: Trajectory Prediction
        traj_ok = test_trajectory_prediction()
        
        # Test 3: Visual Demo
        if ik_ok and traj_ok:
            print("\n✓ All tests passed! Running visual demonstration...")
            input("\nPress ENTER to start visual demo...")
            quick_visual_demo()
        else:
            print("\n⚠️  Some tests failed. Check the errors above.")
        
        print("\n" + "="*70)
        print("VERIFICATION COMPLETE")
        print("="*70)
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()