import os
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack
from stable_baselines3.common.callbacks import EvalCallback
from src.env import MarioEnv
from stable_baselines3.common.monitor import Monitor

os.makedirs("checkpoints", exist_ok=True)
os.makedirs("logs", exist_ok=True)

def main():
    # 1. Train
    env = DummyVecEnv([lambda: Monitor(MarioEnv(headless=True))])
    env = VecFrameStack(env, n_stack=4, channels_order="first")

    # 2. Validation
    eval_env = DummyVecEnv([lambda: Monitor(MarioEnv(headless=True))])
    eval_env = VecFrameStack(eval_env, n_stack=4, channels_order="first")

    # 3. Configure the EvalCallback
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="./checkpoints/best_model",
        log_path="./logs/results",
        eval_freq=10000, # Evaluate every 10,000 steps
        deterministic=True, # Use deterministic actions for evaluation
        render=False
    )

    model_path = "checkpoints/best_model/best_model.zip"

    if os.path.exists(model_path):
        print(f"Resuming training from {model_path}...")
        # It is crucial to pass the environment (env) when loading to continue training
        model = PPO.load(model_path, env=env, device="cpu")
    else:
        print("Starting training from scratch...")
        model = PPO(
            "CnnPolicy",
            env,
            verbose=1,
            tensorboard_log="./logs/",
            learning_rate=1e-4,
            n_steps=2048,
            batch_size=64,
            device="cpu"
        )
        
    print("Starting training with periodic evaluation...")
    
    try:
        model.learn(total_timesteps=500000, callback=eval_callback, tb_log_name="PPO_Mario_Run")
        model.save("checkpoints/ppo_mario_final")
    except KeyboardInterrupt:
        print("\nTraining interrupted manually. Forcing save of current model...")
        # Save the current model state to avoid losing progress
        model.save("checkpoints/best_model/best_model")
    
    env.close()
    eval_env.close()

if __name__ == "__main__":
    main()