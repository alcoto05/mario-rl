class MarioMemory: # Class that provides access to Mario's memory values
    def __init__(self, pyboy):
        self.pyboy = pyboy

    @property
    def mario_x(self) -> int:
        """Posición horizontal acumulada (scroll del nivel + posición en pantalla)."""
        screen_scroll = self.pyboy.memory[0xC202]
        pos_on_screen = self.pyboy.memory[0xC0A0]
        return screen_scroll + pos_on_screen

    @property
    def lives(self) -> int:
        """Número de vidas restantes."""
        return self.pyboy.memory[0xDA15]

    @property
    def is_dead(self) -> bool:
        """Detecta si Mario está en animación de perder una vida."""
        # 0x06 suele indicar la caída al vacío o impacto mortal en SML
        return self.pyboy.memory[0xD0A9] == 0x06