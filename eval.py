import time
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack
from src.env import MarioEnv

def main():
    # 1. Initialize the environment with GUI enabled (headless=False)
    env = DummyVecEnv([lambda: MarioEnv(headless=False)])
    env = VecFrameStack(env, n_stack=4, channels_order="first")

    # 2. Load the best model saved during the evaluation phase
    model_path = "checkpoints/best_model/best_model.zip"
    try:
        model = PPO.load(model_path)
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
            
            if dones:
                print("Episode finished (Mario died). Resetting level...")
                obs = env.reset()
                
    except KeyboardInterrupt:
        print("\nEvaluation stopped by user.")
    finally:
        env.close()

if __name__ == "__main__":
    main()