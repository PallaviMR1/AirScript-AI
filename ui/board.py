class WritingBoard:
    """
    Dummy writing board.
    Allows writing anywhere on the screen.
    """

    def __init__(self):
        pass

    def draw(self, frame):
        # Don't draw any rectangle
        return frame

    def contains(self, x, y):
        # Always allow writing
        return True