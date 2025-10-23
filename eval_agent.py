"""
ULTRA-SMOOTH REAL-TIME EVALUATION
Zero blocking, maximum performance, silent IK
"""

import os
import numpy as np
import mujoco
import mujoco.viewer
import time
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import sys

sys.path.append(os.path.dirname(__file__))
from swing_training_env_smooth import PingPongSwingEnvSmooth

MODEL_PATH = "/home/kirtan/mujoco_env/pingpong_robot/models/pingpong_robot.xml"


class SmoothEvaluator:
    """Optimized evaluator with zero blocking."""
    
    def __init__(self, model_path, env_path, vec_normalize_path=None):
        print("ðŸš€ INITIALIZING ULTRA-SMOOTH EVALUATOR...")
        
        # Create environment (verbose=False for silent IK)
        self.env = DummyVecEnv([
            lambda: PingPongSwingEnvSmooth(
                env_path,
                max_episode_steps=2000,
                verbose=False,  # SILENT MODE
                training_mode=False
            )
        ])
        self.raw_env = self.env.envs[0]
        
        # Load trained model
        self.model = PPO.load(model_path)
        print(f"âœ… Loaded model: {os.path.basename(model_path)}")
        
        # Load normalization if available
        if vec_normalize_path and os.path.exists(vec_normalize_path):
            self.env = VecNormalize.load(vec_normalize_path, self.env)
            self.env.training = False
            self.env.norm_reward = False
            print(f"âœ… Loaded normalization: {os.path.basename(vec_normalize_path)}")
        
        # Performance tracking
        self.total_hits = 0
        self.total_returns = 0
        self.total_episodes = 0
        self.total_ik_calculations = 0
        
        print("âœ… Evaluator ready")
    
    def run_smooth_evaluation(self):
        """Run continuous smooth evaluation."""
        print(f"\nðŸŽ¯ STARTING ULTRA-SMOOTH EVALUATION")
        print("   â€¢ Silent IK calculations")
        print("   â€¢ Real-time physics guaranteed")
        print("   â€¢ Press 'ESC' to quit\n")
        
        episode_count = 0
        
        try:
            with mujoco.viewer.launch_passive(
                self.raw_env.model,
                self.raw_env.data,
                show_left_ui=False,
                show_right_ui=False
            ) as viewer:
                
                # Optimal camera setup
                viewer.cam.distance = 4.5
                viewer.cam.elevation = -20
                viewer.cam.azimuth = 90
                viewer.cam.lookat[:] = [0, 0.5, 0.5]
                
                print("âœ… Smooth simulation running (silent mode)...\n")
                
                # Main continuous loop
                while viewer.is_running():
                    episode_count += 1
                    self.total_episodes += 1
                    
                    # Reset with varied ball launch
                    launch_areas = ["center", "left", "right", "random"]
                    launch_area = launch_areas[episode_count % len(launch_areas)]
                    
                    self.env.reset()
                    self.raw_env.launch_ball_smooth(launch_area)
                    
                    # Track IK calculations for this episode
                    ik_start = self.raw_env.ik_success_count + self.raw_env.ik_fail_count
                    
                    # Main episode loop - SMOOTH & CONTINUOUS
                    obs = self.raw_env._get_obs()
                    episode_hits = 0
                    episode_returns = 0
                    
                    for step in range(1500):
                        if not viewer.is_running():
                            break
                        
                        # Get RL action
                        action, _ = self.model.predict(obs, deterministic=True)
                        
                        # Step environment (IK happens automatically if needed)
                        step_result = self.env.step(action)
                        if len(step_result) == 5:
                            obs, reward, terminated, truncated, info = step_result
                        else:
                            obs, reward, terminated, info = step_result
                            truncated = [False]
                        
                        # Track hits silently
                        if info[0].get('ball_hit', False) and step > 10:
                            if episode_hits == 0:  # First hit this episode
                                episode_hits += 1
                                self.total_hits += 1
                        
                        # Track returns
                        ball_pos, ball_vel = self.raw_env.get_ball_state()
                        if episode_hits > 0 and ball_vel[1] < -1.0 and episode_returns == 0:
                            episode_returns += 1
                            self.total_returns += 1
                        
                        # Smooth viewer sync - NO ARTIFICIAL DELAYS
                        viewer.sync()
                        
                        # Natural episode ending conditions
                        ball_past_robot = ball_pos[1] > 2.0
                        ball_out = (abs(ball_pos[0]) > 2.5 or 
                                   ball_pos[1] < -2.0 or 
                                   ball_pos[2] < -0.5)
                        ball_stopped = np.linalg.norm(ball_vel) < 0.2
                        
                        if (ball_past_robot or ball_out or ball_stopped) and step > 100:
                            break
                        
                        if terminated[0] or truncated[0]:
                            break
                    
                    # Track IK calculations
                    ik_end = self.raw_env.ik_success_count + self.raw_env.ik_fail_count
                    ik_calcs_this_episode = ik_end - ik_start
                    self.total_ik_calculations += ik_calcs_this_episode
                    
                    # Compact episode summary
                    status = []
                    if episode_hits > 0:
                        status.append(f"ðŸŽ¾ HIT")
                    if episode_returns > 0:
                        status.append(f"âœ… RETURN")
                    
                    if status:
                        status_str = " | ".join(status)
                        ik_info = f"IK:{ik_calcs_this_episode}"
                        print(f"Episode {episode_count:3d}: {status_str:20s} | {ik_info}")
                    
                    # Brief reset pause (minimal)
                    reset_steps = 0
                    while reset_steps < 40 and viewer.is_running():
                        viewer.sync()
                        reset_steps += 1
        
        except KeyboardInterrupt:
            print("\nðŸ›‘ Evaluation stopped by user")
        finally:
            self._print_final_stats()
    
    def _print_final_stats(self):
        """Print comprehensive final statistics."""
        print(f"\n{'='*70}")
        print(f"ULTRA-SMOOTH EVALUATION RESULTS")
        print(f"{'='*70}")
        print(f"Total Episodes:        {self.total_episodes}")
        print(f"Total Ball Hits:       {self.total_hits}")
        print(f"Total Returns:         {self.total_returns}")
        print(f"Total IK Calculations: {self.total_ik_calculations}")
        
        if self.total_episodes > 0:
            hit_rate = self.total_hits / self.total_episodes
            return_rate = self.total_returns / self.total_episodes
            return_accuracy = self.total_returns / max(self.total_hits, 1)
            ik_per_episode = self.total_ik_calculations / self.total_episodes
            
            print(f"\nðŸ“Š PERFORMANCE METRICS:")
            print(f"   Hit Rate:          {hit_rate:.2f} hits/episode ({hit_rate*100:.1f}%)")
            print(f"   Return Rate:       {return_rate:.2f} returns/episode ({return_rate*100:.1f}%)")
            print(f"   Return Accuracy:   {return_accuracy:.1%} of hits returned")
            print(f"   IK Efficiency:     {ik_per_episode:.2f} calculations/episode")
            
            # Performance rating
            if return_accuracy >= 0.8:
                rating = "ðŸ† WORLD CLASS"
            elif return_accuracy >= 0.6:
                rating = "ðŸŽ¯ PROFESSIONAL"
            elif return_accuracy >= 0.4:
                rating = "ðŸ‘ COMPETITIVE"
            elif return_accuracy >= 0.2:
                rating = "ðŸ‘¶ DEVELOPING"
            else:
                rating = "ðŸ”„ NEEDS PRACTICE"
            
            print(f"\nðŸŽ–ï¸  RATING: {rating}")
            
            # IK performance analysis
            if ik_per_episode <= 1.2:
                print(f"âš¡ IK PERFORMANCE: âœ… OPTIMAL (~1 calc/episode)")
            elif ik_per_episode <= 2.0:
                print(f"âš¡ IK PERFORMANCE: âœ… EXCELLENT (low overhead)")
            elif ik_per_episode <= 3.0:
                print(f"âš¡ IK PERFORMANCE: âœ… GOOD")
            else:
                print(f"âš¡ IK PERFORMANCE: âš ï¸  NEEDS OPTIMIZATION (>{ik_per_episode:.1f} calcs)")
        
        print(f"{'='*70}")


def find_latest_model():
    """Find the most recent trained model."""
    base_path = "rl_models"
    if not os.path.exists(base_path):
        raise FileNotFoundError("No trained models found. Train a model first with: python train_ppo.py")
    
    model_dirs = [d for d in os.listdir(base_path) 
                  if os.path.isdir(os.path.join(base_path, d))]
    
    if not model_dirs:
        raise FileNotFoundError("No model directories found in rl_models/")
    
    # Get latest directory by modification time
    latest_dir = max(model_dirs, 
                     key=lambda d: os.path.getmtime(os.path.join(base_path, d)))
    
    # Look for model files (prefer final over interrupted)
    model_dir_path = os.path.join(base_path, latest_dir)
    model_files = [f for f in os.listdir(model_dir_path) 
                   if f.endswith('.zip')]
    
    if not model_files:
        raise FileNotFoundError(f"No model file (.zip) found in {latest_dir}")
    
    # Prioritize final models over interrupted/emergency
    priority_order = ['final', 'smooth', 'checkpoint', 'interrupted', 'emergency']
    
    def model_priority(filename):
        for i, keyword in enumerate(priority_order):
            if keyword in filename.lower():
                return i
        return len(priority_order)
    
    best_model = min(model_files, key=model_priority)
    
    model_path = os.path.join(model_dir_path, best_model)
    vec_normalize_path = os.path.join(model_dir_path, "vec_normalize.pkl")
    
    print(f"ðŸ“ Using model: {latest_dir}/{best_model}")
    
    return model_path, vec_normalize_path


def main():
    print("\n" + "="*70)
    print("ULTRA-SMOOTH PING PONG EVALUATION")
    print("Silent IK â€¢ Zero Blocking â€¢ Real-time Physics")
    print("="*70)
    
    try:
        model_path, vec_normalize_path = find_latest_model()
        
        evaluator = SmoothEvaluator(
            model_path=model_path,
            env_path=MODEL_PATH,
            vec_normalize_path=vec_normalize_path
        )
        
        evaluator.run_smooth_evaluation()
    
    except FileNotFoundError as e:
        print(f"âŒ {e}")
        print("\nðŸ’¡ TIP: Train a model first:")
        print("   python train_ppo.py")
    except Exception as e:
        print(f"âŒ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()