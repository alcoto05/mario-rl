import argparse
import os
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecFrameStack

from src.env import MarioEnv


def make_env(rom_path: str, state_path: str):
    """Create a monitored MarioEnv factory for SubprocVecEnv."""
    def _init():
        return Monitor(MarioEnv(rom_path=rom_path, state_path=state_path, headless=True))
    return _init


def parse_args():
    default_cpus = os.cpu_count() or 4
    parser = argparse.ArgumentParser(description="Train PPO agent on Super Mario Land.")
    parser.add_argument("--num-cpu", type=int, default=default_cpus, help="Number of parallel environments.")
    parser.add_argument("--total-timesteps", type=int, default=2_000_000, help="Total training timesteps.")
    parser.add_argument("--batch-size", type=int, default=256, help="PPO minibatch size (256+ recommended for GPU).")
    parser.add_argument("--n-steps", type=int, default=2048, help="Steps per environment per rollout.")
    parser.add_argument("--learning-rate", type=float, default=1e-4, help="PPO learning rate.")
    parser.add_argument("--ent-coef", type=float, default=0.01, help="Entropy coefficient.")
    parser.add_argument("--device", type=str, default="auto", help="PyTorch device: auto, cuda, or cpu.")
    parser.add_argument("--eval-freq", type=int, default=20_000, help="Evaluation frequency in total env steps.")
    parser.add_argument("--save-freq", type=int, default=50_000, help="Periodic checkpoint frequency in total env steps.")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints", help="Directory for checkpoints.")
    parser.add_argument("--log-dir", type=str, default="logs", help="Directory for TensorBoard and eval logs.")
    parser.add_argument("--rom-path", type=str, default="roms/mario.gb", help="Path to Game Boy ROM.")
    parser.add_argument("--state-path", type=str, default="roms/init.state", help="Path to initial save state.")
    parser.add_argument("--resume", nargs="?", const="checkpoints/best_model/best_model.zip", default=None,
                        help="Resume training from a checkpoint path (defaults to best_model.zip if flag is passed without value).")
    return parser.parse_args()


def main():
    args = parse_args()

    best_model_dir = os.path.join(args.checkpoint_dir, "best_model")
    periodic_dir = os.path.join(args.checkpoint_dir, "periodic")
    eval_log_dir = os.path.join(args.log_dir, "results")

    os.makedirs(best_model_dir, exist_ok=True)
    os.makedirs(periodic_dir, exist_ok=True)
    os.makedirs(eval_log_dir, exist_ok=True)

    num_cpu = max(1, args.num_cpu)
    resolved_device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device
    print(f"Using device={resolved_device}, num_cpu={num_cpu}, batch_size={args.batch_size}, n_steps={args.n_steps}")

    # Train and validation environments
    if num_cpu > 1:
        env = SubprocVecEnv([make_env(args.rom_path, args.state_path) for _ in range(num_cpu)])
    else:
        env = DummyVecEnv([make_env(args.rom_path, args.state_path)])
    env = VecFrameStack(env, n_stack=4, channels_order="first")

    eval_env = DummyVecEnv([make_env(args.rom_path, args.state_path)])
    eval_env = VecFrameStack(eval_env, n_stack=4, channels_order="first")

    # SB3 counts vector steps, each advancing num_cpu envs
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=best_model_dir,
        log_path=eval_log_dir,
        eval_freq=max(args.eval_freq // num_cpu, 1),
        deterministic=True,
        render=False,
    )
    checkpoint_callback = CheckpointCallback(
        save_freq=max(args.save_freq // num_cpu, 1),
        save_path=periodic_dir,
        name_prefix="ppo_mario",
        save_replay_buffer=False,
        save_vecnormalize=False,
    )
    callbacks = CallbackList([eval_callback, checkpoint_callback])

    if args.resume:
        if not os.path.exists(args.resume):
            raise FileNotFoundError(f"Checkpoint not found at: {args.resume}")
        print(f"Resuming training from {args.resume}...")
        model = PPO.load(args.resume, env=env, device=args.device, tensorboard_log=args.log_dir)
    else:
        print("Starting fresh training run...")
        model = PPO(
            "CnnPolicy",
            env,
            verbose=1,
            tensorboard_log=args.log_dir,
            learning_rate=args.learning_rate,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            ent_coef=args.ent_coef,
            device=args.device,
        )

    model.ent_coef = args.ent_coef

    try:
        model.learn(
            total_timesteps=args.total_timesteps,
            callback=callbacks,
            tb_log_name="PPO_Mario_Run",
            reset_num_timesteps=(args.resume is None),
        )
        final_path = os.path.join(args.checkpoint_dir, "ppo_mario_final")
        model.save(final_path)
        print(f"Training complete. Final model saved to {final_path}.zip")
    except KeyboardInterrupt:
        interrupted_path = os.path.join(args.checkpoint_dir, "ppo_mario_interrupted")
        print(f"\nTraining interrupted. Saving current model to {interrupted_path}.zip...")
        model.save(interrupted_path)
    finally:
        env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
