import time
import os
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack
from src.env import MarioEnv

def main():
    # 1. Initialize the environment with GUI enabled (headless=False)
    env = DummyVecEnv([lambda: MarioEnv(headless=False)])
    env = VecFrameStack(env, n_stack=4, channels_order="first")

    # 2. Load the best model saved during the evaluation phase
    candidates = [
        "checkpoints/best_model/best_model.zip",
        "checkpoints/ppo_mario_final.zip",
        "checkpoints/ppo_mario_final_2M.zip",
        "checkpoints/ppo_mario_final_500K.zip",
    ]
    model_path = next((path for path in candidates if os.path.exists(path)), None)
    if model_path is None:
        print("No checkpoint found. Run train.py first.")
        env.close()
        return

    try:
        model = PPO.load(model_path, env=env)
    except FileNotFoundError:
        print(f"Error: Model not found at {model_path}. Did the training phase finish?")
        return

    obs = env.reset()
    print("Starting visual evaluation... (Press Ctrl+C in the terminal to exit)")

    # 3. Infinite gameplay loop
    try:
        while True:
            # deterministic=True forces the agent to always take the best learned action
            action, _states = model.predict(obs, deterministic=True)
            obs, rewards, dones, info = env.step(action)
            
            # Add a slight delay to make the gameplay viewable to the human eye
            time.sleep(0.015)
            
            if dones[0]:
                print("Episode finished (Mario died). Resetting level...")
                obs = env.reset()
                
    except KeyboardInterrupt:
        print("\nEvaluation stopped by user.")
    finally:
        env.close()

if __name__ == "__main__":
    main()
