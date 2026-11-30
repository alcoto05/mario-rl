from pyboy import PyBoy
import threading

pyboy = PyBoy("roms/mario.gb", window="SDL2")


def wait_for_save():
    input("Play until level 1-1 starts, then press ENTER here...")
    with open("roms/init.state", "wb") as f:
        pyboy.save_state(f)
    print("Saved roms/init.state. You can close the game window.")


threading.Thread(target=wait_for_save, daemon=True).start()

while pyboy.tick():
    pass

pyboy.stop()
