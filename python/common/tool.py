"""Shared helpers for the ConnectX pygame client and the agents.

Board convention (matches Kaggle ConnectX):
  * ``board`` is a flat list of length ``rows * columns``.
  * Cell ``(r, c)`` lives at index ``r * columns + c``; row 0 is the TOP row and
    row ``rows - 1`` is the BOTTOM row (pieces stack upward from the bottom).
  * Cell values: ``0`` empty, ``1`` = player mark 1, ``2`` = player mark 2.
  * Mark 1 always moves first.
"""

from __future__ import annotations


class Configuration:
    """Kaggle-style game configuration (attribute- and dict-accessible)."""

    def __init__(self, columns: int = 7, rows: int = 6, inarow: int = 4):
        self.columns = columns
        self.rows = rows
        self.inarow = inarow

    def __getitem__(self, key):
        return getattr(self, key)

    def get(self, key, default=None):
        return getattr(self, key, default)

    def __repr__(self):
        return (
            f"Configuration(columns={self.columns}, rows={self.rows}, "
            f"inarow={self.inarow})"
        )


class Observation:
    """Kaggle-style observation (attribute- and dict-accessible)."""

    def __init__(self, board, mark: int):
        self.board = board
        self.mark = mark

    def __getitem__(self, key):
        return getattr(self, key)

    def get(self, key, default=None):
        return getattr(self, key, default)

    def __repr__(self):
        return f"Observation(mark={self.mark}, board=<{len(self.board)} cells>)"


def legal_moves(board, columns: int):
    """Columns that still have room, in ascending order.

    A column is playable iff its TOP cell (row 0) is empty.
    """
    return [c for c in range(columns) if board[c] == 0]


def next_open_row(board, col: int, rows: int, columns: int):
    """Lowest empty row in ``col`` (scanning bottom-up), or ``None`` if full."""
    for r in range(rows - 1, -1, -1):
        if board[r * columns + col] == 0:
            return r
    return None


def drop_piece(board, col: int, mark: int, rows: int, columns: int):
    """Drop ``mark`` into ``col`` in place. Returns the filled row, or ``None``."""
    r = next_open_row(board, col, rows, columns)
    if r is None:
        return None
    board[r * columns + col] = mark
    return r


def is_full(board):
    """True if every cell is occupied."""
    return all(cell != 0 for cell in board)


# The four line directions, expressed as (row-delta, col-delta).
_DIRECTIONS = ((0, 1), (1, 0), (1, 1), (-1, 1))


def winning_cells(board, mark: int, rows: int, columns: int, inarow: int):
    """Return the cells of the first ``inarow`` line for ``mark``, else ``None``.

    The returned list holds ``(r, c)`` tuples in board (top-origin) coordinates.
    """

    def cell(r, c):
        return board[r * columns + c]

    for r in range(rows):
        for c in range(columns):
            if cell(r, c) != mark:
                continue
            for dr, dc in _DIRECTIONS:
                end_r = r + dr * (inarow - 1)
                end_c = c + dc * (inarow - 1)
                if not (0 <= end_r < rows and 0 <= end_c < columns):
                    continue
                coords = [(r + dr * i, c + dc * i) for i in range(inarow)]
                if all(cell(rr, cc) == mark for rr, cc in coords):
                    return coords
    return None


def check_win(board, mark: int, rows: int, columns: int, inarow: int) -> bool:
    """True if ``mark`` has ``inarow`` in a row anywhere on the board."""
    return winning_cells(board, mark, rows, columns, inarow) is not None
