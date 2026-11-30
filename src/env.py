import numpy as np
import cv2
import gymnasium as gym
from gymnasium import spaces
from pyboy import PyBoy
from pyboy.utils import WindowEvent
from src.memory import MarioMemory

class MarioEnv(gym.Env):
    """Custom Gymnasium environment for Super Mario Land on Game Boy."""
    
    def __init__(self, rom_path="roms/mario.gb", state_path="roms/init.state", headless=True):
        super().__init__()
        
        # Initialize PyBoy ("null" = headless training)
        window_type = "null" if headless else "SDL2"
        self.pyboy = PyBoy(rom_path, window=window_type)
        self.state_path = state_path
        self.memory = MarioMemory(self.pyboy)
        
        # Define simplified action space to speed up learning
        # 0: Right, 1: Right + Jump, 2: Left, 3: Jump, 4: Do nothing
        self.actions = [
            [WindowEvent.PRESS_ARROW_RIGHT],
            [WindowEvent.PRESS_ARROW_RIGHT, WindowEvent.PRESS_BUTTON_A],
            [WindowEvent.PRESS_ARROW_LEFT],
            [WindowEvent.PRESS_BUTTON_A],
            [WindowEvent.PASS]
        ]
        self.release_map = {
            WindowEvent.PRESS_ARROW_RIGHT: WindowEvent.RELEASE_ARROW_RIGHT,
            WindowEvent.PRESS_ARROW_LEFT: WindowEvent.RELEASE_ARROW_LEFT,
            WindowEvent.PRESS_BUTTON_A: WindowEvent.RELEASE_BUTTON_A,
        }
        self.held_presses = set()
        
        self.action_space = spaces.Discrete(len(self.actions))
        
        # Observation space: 1 channel (grayscale), 84x84 pixels
        self.observation_space = spaces.Box(low=0, high=255, shape=(1, 84, 84), dtype=np.uint8)
        
        self.frame_skip = 4
        self.previous_x = 0

        self.current_step = 0
        self.max_steps = 2000

        self.time_since_progress = 0

    def _release_all(self):
        """Release any currently held buttons."""
        for event in self.held_presses:
            self.pyboy.send_input(self.release_map[event])
        self.held_presses.clear()

    def step(self, action):
        """Apply one macro action and return the Gymnasium transition."""
        desired = {e for e in self.actions[action] if e != WindowEvent.PASS}
        for event in self.held_presses - desired:
            self.pyboy.send_input(self.release_map[event])
        for event in desired - self.held_presses:
            self.pyboy.send_input(event)
        self.held_presses = desired

        for _ in range(self.frame_skip):
            self.pyboy.tick()

        current_x = self.memory.mario_x

        # Reward actual movement each step; the max-x reward let the agent
        # avoid penalties by revisiting a previously reached position.
        progress = current_x - self.previous_x
        reward = float(np.clip(progress, -5, 5)) * 0.1
        if progress > 0:
            self.time_since_progress = 0
        else:
            self.time_since_progress += 1

        self.previous_x = current_x

        terminated = self.memory.is_dead
        if self.time_since_progress >= 80:
            terminated = True
        if terminated:
            reward -= 10.0

        self.current_step += 1
        truncated = self.current_step >= self.max_steps
        return self._get_obs(), reward, terminated, truncated, {"x": current_x}

    def reset(self, seed=None, options=None):
        """Restores the initial state of the level."""
        super().reset(seed=seed)
        self._release_all()
        self.current_step = 0

        self.time_since_progress = 0
        # Load the initial state at level 1-1
        with open(self.state_path, "rb") as f:
            self.pyboy.load_state(f)
            
        self.previous_x = self.memory.mario_x
        return self._get_obs(), {}

    def _get_obs(self):
        """Captures the emulator screen, converts to grayscale, and resizes to 84x84."""
        # This helps to reduce the input size and complexity for the RL agent
        screen = self.pyboy.screen.ndarray  # Shape: (144, 160, 3)
        gray = cv2.cvtColor(screen, cv2.COLOR_RGB2GRAY)
        resized = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
        
        # Stable-Baselines3 expects channels first for images: (1, 84, 84)
        return np.expand_dims(resized, axis=0)
        
    def close(self):
        """Shuts down the emulator safely."""
        self.pyboy.stop()
