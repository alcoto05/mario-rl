from pyboy import PyBoy
from pyboy.utils import WindowEvent

# ROM
pyboy = PyBoy('roms/mario.gb')

# 1. Wait for the animation to finish
for _ in range(300):
    pyboy.tick()

# 2. Press START to enter the game
pyboy.send_input(WindowEvent.PRESS_BUTTON_START)
for _ in range(5):
    pyboy.tick()
pyboy.send_input(WindowEvent.RELEASE_BUTTON_START)

# 3. Wait for the level 1-1 to load (approx 200 frames)
for _ in range(200):
    pyboy.tick()

# 4. Save the exact state in the roms folder
with open('roms/init.state', 'wb') as f:
    pyboy.save_state(f)

print("State saved correctly in roms/init.state")
pyboy.stop()