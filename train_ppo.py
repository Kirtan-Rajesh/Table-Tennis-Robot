
"""
SMOOTH TRAINING FOR DIRECT TABLE HITS
Optimized environment with predictive IK and enhanced rewards
"""

import os
import sys
import time
import signal
from datetime import datetime
import numpy as np
import torch
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, VecMonitor
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, BaseCallback
from stable_baselines3.common.monitor import Monitor
from swing_training_env_smooth import PingPongSwingEnvSmooth

MODEL_PATH = "/home/kirtan/mujoco_env/pingpong_robot/models/pingpong_robot.xml"

class DirectHitTrainingCallback(BaseCallback):
    """Callback for tracking direct hits (ball landing on opponent's table)."""
    
    def __init__(self, check_freq=500, verbose=1):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.best_return_accuracy = 0.0
        self.best_direct_hit_rate = 0.0
        self.successful_returns_history = []
        
    def _on_step(self):
        if self.n_calls % self.check_freq == 0 and hasattr(self.training_env, 'envs'):
            env = self.training_env.envs[0]
            
            # Calculate metrics
            total_episodes = max(env.episode_count, 1)
            hit_rate = env.episode_hits / total_episodes
            return_accuracy = env.episode_returns / max(env.episode_hits, 1)
            
            # IK performance metrics
            total_ik = env.ik_success_count + env.ik_fail_count
            ik_success_rate = env.ik_success_count / max(total_ik, 1)
            ik_per_episode = total_ik / total_episodes
            
            self.successful_returns_history.append(env.episode_returns)
            
            # Update best scores
            if return_accuracy > self.best_return_accuracy:
                self.best_return_accuracy = return_accuracy
            
            # Display progress
            print(f"\n{'='*70}")
            print(f"ðŸŽ¯ DIRECT HIT TRAINING - Step {self.num_timesteps}")
            print(f"{'='*70}")
            print(f"ðŸ“Š Episodes: {env.episode_count}")
            print(f"ðŸŽ¾ Hits: {env.episode_hits} | Returns: {env.episode_returns}")
            print(f"ðŸŽ¯ Hit Rate: {hit_rate:.1%}")
            print(f"ðŸŽ¯ Return Accuracy: {return_accuracy:.1%} (Best: {self.best_return_accuracy:.1%})")
            print(f"âš¡ IK Success Rate: {ik_success_rate:.1%}")
            print(f"âš¡ IK Efficiency: {ik_per_episode:.1f} calcs/episode")
            
            # IK performance assessment
            if ik_per_episode <= 1.5:
                ik_status = "âœ… OPTIMAL"
            elif ik_per_episode <= 3.0:
                ik_status = "âœ… GOOD"
            else:
                ik_status = "âš ï¸ HIGH OVERHEAD"
            
            print(f"ðŸ”§ IK Performance: {ik_status}")
            
            # Target assessment
            if return_accuracy >= 0.8:
                status = "ðŸŽ¯ ELITE (80%+)"
            elif return_accuracy >= 0.6:
                status = "âœ… EXPERT (60%+)"
            elif return_accuracy >= 0.4:
                status = "âš ï¸ ADVANCED (40%+)"
            elif return_accuracy >= 0.2:
                status = "ðŸš§ DEVELOPING (20%+)"
            else:
                status = "ðŸ“ˆ LEARNING"
            
            print(f"ðŸ† PERFORMANCE: {status}")
            
            # Training recommendations
            if return_accuracy < 0.3 and env.episode_count > 100:
                print(f"ðŸ’¡ TIP: Robot is learning positioning. Returns will improve.")
            elif return_accuracy >= 0.6:
                print(f"ðŸŽ‰ EXCELLENT: Robot mastering direct table hits!")
            
            print(f"{'='*70}")
        
        return True

def train_smooth_direct_hits():
    """Training optimized for direct table hits (no bounce on robot's side)."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = os.path.join("rl_models", f"direct_hits_{timestamp}")
    os.makedirs(save_path, exist_ok=True)
    
    print("ðŸš€ DIRECT HIT TRAINING")
    print("   â€¢ Predictive IK (calculates once per approach)")
    print("   â€¢ No blocking physics simulation")
    print("   â€¢ Real-time performance optimized")
    print("   â€¢ Target: Ball lands on opponent's table directly")
    print("   â€¢ Goal: 70%+ return accuracy with direct hits")
    
    # Create environment with smooth IK
    env = DummyVecEnv([
        lambda: PingPongSwingEnvSmooth(
            MODEL_PATH, 
            verbose=False, 
            training_mode=True
        )
    ])
    
    # Enhanced normalization for stable training
    env = VecNormalize(
        env, 
        norm_obs=True, 
        norm_reward=True, 
        clip_obs=10., 
        clip_reward=10.,
        gamma=0.99
    )
    env = VecMonitor(env)
    
    # Callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=5000,
        save_path=os.path.join(save_path, "checkpoints"),
        name_prefix="direct_hit_model",
        save_replay_buffer=True,
        save_vecnormalize=True,
    )
    
    training_callback = DirectHitTrainingCallback(
        check_freq=500,
        verbose=1
    )
    
    callbacks = CallbackList([checkpoint_callback, training_callback])
    
    # OPTIMIZED PPO FOR DIRECT HIT TRAINING
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,  # Standard rate
        n_steps=2048,
        batch_size=128,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,  # Encourage exploration
        vf_coef=0.5,
        max_grad_norm=0.5,
        use_sde=False,
        tensorboard_log=os.path.join(save_path, "tensorboard"),
        policy_kwargs=dict(
            net_arch=dict(pi=[256, 192, 128], vf=[256, 192, 128]),
            activation_fn=torch.nn.ReLU,
            log_std_init=-0.5,
            ortho_init=True,
        ),
        verbose=1,
        device='cpu',
        seed=42,
    )
    
    # Signal handling for graceful interruption
    def signal_handler(sig, frame):
        print(f"\nðŸ›‘ Training interrupted at step {model.num_timesteps}")
        print("ðŸ’¾ Saving model and training state...")
        try:
            model.save(os.path.join(save_path, "interrupted_model.zip"))
            env.save(os.path.join(save_path, "vec_normalize.pkl"))
            print("âœ… Model saved successfully!")
        except Exception as e:
            print(f"âŒ Error saving model: {e}")
        finally:
            env.close()
            sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    
    # Training
    try:
        print("\nðŸŽ¯ Starting direct hit training...")
        print("   â€¢ Focus: Ball landing on opponent's table")
        print("   â€¢ Reward: Clearing net + landing in bounds")
        print("   â€¢ Penalty: Bouncing on robot's side")
        print("   â€¢ Training steps: 100K (adjust as needed)")
        
        total_steps = 100000  # Increased for better learning
        model.learn(
            total_timesteps=total_steps,
            callback=callbacks,
            progress_bar=True,
            tb_log_name="direct_hit_training"
        )
        
        # Save final model
        final_model_path = os.path.join(save_path, "final_direct_hit_model.zip")
        model.save(final_model_path)
        env.save(os.path.join(save_path, "vec_normalize.pkl"))
        
        # Final performance report
        print(f"\nðŸŽ‰ DIRECT HIT TRAINING COMPLETED!")
        print(f"   Models saved to: {save_path}")
        
        if hasattr(env, 'envs'):
            final_env = env.envs[0]
            total_episodes = final_env.episode_count
            hit_rate = final_env.episode_hits / max(total_episodes, 1)
            return_accuracy = final_env.episode_returns / max(final_env.episode_hits, 1)
            
            total_ik = final_env.ik_success_count + final_env.ik_fail_count
            ik_per_episode = total_ik / max(total_episodes, 1)
            
            print(f"\nðŸ“Š FINAL TRAINING REPORT:")
            print(f"   Total Episodes: {total_episodes}")
            print(f"   Successful Hits: {final_env.episode_hits}")
            print(f"   Successful Returns: {final_env.episode_returns}")
            print(f"   Final Hit Rate: {hit_rate:.1%}")
            print(f"   Final Return Accuracy: {return_accuracy:.1%}")
            print(f"   IK Efficiency: {ik_per_episode:.1f} calcs/episode")
            
            # Achievement levels
            if return_accuracy >= 0.7:
                achievement = "ðŸ† ELITE PERFORMANCE! (70%+ direct hits)"
            elif return_accuracy >= 0.5:
                achievement = "âœ… EXPERT LEVEL (50%+ direct hits)"
            elif return_accuracy >= 0.3:
                achievement = "âš ï¸ ADVANCED (30%+ direct hits)"
            else:
                achievement = "ðŸ“ˆ GOOD PROGRESS - Continue training"
            
            # IK efficiency
            if ik_per_episode <= 1.5:
                efficiency = "âš¡ OPTIMAL IK EFFICIENCY!"
            elif ik_per_episode <= 3.0:
                efficiency = "âœ… GOOD IK EFFICIENCY"
            else:
                efficiency = "âš ï¸ IK overhead could be improved"
            
            print(f"\nðŸŽ–ï¸  {achievement}")
            print(f"âš¡ {efficiency}")
            
            # Next steps
            print(f"\nðŸ’¡ NEXT STEPS:")
            print(f"   1. Evaluate: python eval_agent.py")
            print(f"   2. View tensorboard: tensorboard --logdir {save_path}/tensorboard")
            print(f"   3. Model path: {final_model_path}")
        
    except Exception as e:
        print(f"\nâŒ Training error: {e}")
        import traceback
        traceback.print_exc()
        
        # Emergency save
        try:
            model.save(os.path.join(save_path, "emergency_model.zip"))
            print("ðŸ’¾ Emergency model saved")
        except:
            pass
    finally:
        env.close()

def main():
    print("\n" + "="*80)
    print("DIRECT TABLE HIT TRAINING")
    print("PREDICTIVE IK â€¢ NO BLOCKING â€¢ REAL-TIME PHYSICS")
    print("GOAL: Ball lands on opponent's table without bouncing on robot's side")
    print("="*80)
    
    try:
        train_smooth_direct_hits()
    except Exception as e:
        print(f"âŒ ERROR: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()