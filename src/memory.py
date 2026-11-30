class MarioMemory: # Class that provides access to Mario's memory values
    def __init__(self, pyboy):
        self.pyboy = pyboy

    @property
    def mario_x(self) -> int:
        """Horizontal position."""
        screen_scroll = self.pyboy.memory[0xC202]
        pos_on_screen = self.pyboy.memory[0xC0A0]
        return screen_scroll + pos_on_screen

    @property
    def mario_y(self) -> int:
        """Vertical position."""
        screen_scroll_y = self.pyboy.memory[0xC201]
        pos_on_screen_y = self.pyboy.memory[0xC0A1]
        return screen_scroll_y + pos_on_screen_y

    @property
    def lives(self) -> int:
        """Number of remaining lives."""
        return self.pyboy.memory[0xDA15]

    @property
    def is_dead(self) -> bool:
        """Determines if Mario is dead. This is based on the value at memory address 0xD0A9, which indicates a fatal event (like falling into a pit or taking lethal damage)."""

        return self.pyboy.memory[0xD0A9] == 0x06