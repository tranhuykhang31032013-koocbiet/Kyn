class Điểm2D:
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __add__(self, khác):
        return Điểm2D(self.x + khác.x, self.y + khác.y)

    def __str__(self):
        return f"({self.x}, {self.y})"
