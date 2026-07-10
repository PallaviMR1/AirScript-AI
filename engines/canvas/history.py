"""
Undo / Redo History
"""


class HistoryManager:

    def __init__(self):

        self.undo_stack = []

        self.redo_stack = []

    # -----------------------------

    def push(self, stroke):

        if stroke is None:
            return

        self.undo_stack.append(stroke)

        self.redo_stack.clear()

    # -----------------------------

    def undo(self):

        if not self.undo_stack:
            return None

        stroke = self.undo_stack.pop()

        self.redo_stack.append(stroke)

        return stroke

    # -----------------------------

    def redo(self):

        if not self.redo_stack:
            return None

        stroke = self.redo_stack.pop()

        self.undo_stack.append(stroke)

        return stroke

    # -----------------------------

    def clear(self):

        self.undo_stack.clear()

        self.redo_stack.clear()