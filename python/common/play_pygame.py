"""Pygame client for a variable-size ConnectX game.

Pick the board size (rows, columns) and how many in a row are needed to win,
then choose a game mode (any mix of Human / AI). The AI is ``main.act`` -- the
Rust-engine MCTS agent. Dimensions are constrained to what the engine accepts:
rows in [6, 10], columns in [6, 10], inarow in [3, 5] (and inarow <= min(rows,
columns)).

Run from this directory::

    python play_pygame.py
"""

import sys
import time

import pygame

import main
from tool import (
    Configuration,
    Observation,
    check_win,
    drop_piece,
    is_full,
    legal_moves,
    next_open_row,
    winning_cells,
)

# === Colours / UI ===
BG_COLOR = (15, 23, 42)
BOARD_COLOR = (30, 64, 175)
EMPTY_COLOR = (15, 23, 42)
RED_COLOR = (239, 68, 68)
YELLOW_COLOR = (245, 158, 11)
TEXT_COLOR = (248, 250, 252)
MUTED_COLOR = (148, 163, 184)
HOVER_COLOR = (51, 65, 85)
ACCENT_COLOR = (34, 197, 94)

# Engine limits.
ROWS_MIN, ROWS_MAX = 6, 10
COLS_MIN, COLS_MAX = 6, 10
CONNECT_MIN, CONNECT_MAX = 3, 5

# Board rendering budget (window auto-scales to fit within these).
MAX_BOARD_W = 1040
MAX_BOARD_H = 820
MENU_SIZE = (620, 720)

pygame.init()
pygame.display.set_caption("ConnectX - Choose Your Board")

TITLE_FONT = pygame.font.SysFont("Trebuchet MS", 52, bold=True)
MENU_FONT = pygame.font.SysFont("Trebuchet MS", 30)
LABEL_FONT = pygame.font.SysFont("Trebuchet MS", 28, bold=True)
VALUE_FONT = pygame.font.SysFont("Trebuchet MS", 34, bold=True)
MSG_FONT = pygame.font.SysFont("Trebuchet MS", 56, bold=True)
STATUS_FONT = pygame.font.SysFont("Trebuchet MS", 26, bold=True)
HINT_FONT = pygame.font.SysFont("Trebuchet MS", 20)


def clamp(value, lo, hi):
    return max(lo, min(hi, value))


def board_geometry(rows, cols):
    """Square size (px) and window dimensions for the given board."""
    square = min(110, MAX_BOARD_W // cols, MAX_BOARD_H // (rows + 1))
    width = cols * square
    height = (rows + 1) * square  # one extra row on top for preview/status
    return square, width, height


# --------------------------------------------------------------------------- #
# Setup menu
# --------------------------------------------------------------------------- #

def _draw_stepper(screen, label, value, y, mouse_pos):
    """Draw a ``- value +`` stepper row. Returns (minus_rect, plus_rect)."""
    cx = MENU_SIZE[0] // 2
    label_surf = LABEL_FONT.render(label, True, TEXT_COLOR)
    screen.blit(label_surf, (cx - 250, y + 8))

    minus_rect = pygame.Rect(cx + 40, y, 52, 52)
    plus_rect = pygame.Rect(cx + 200, y, 52, 52)
    for rect, glyph in ((minus_rect, "-"), (plus_rect, "+")):
        color = HOVER_COLOR if rect.collidepoint(mouse_pos) else BOARD_COLOR
        pygame.draw.rect(screen, color, rect, border_radius=10)
        pygame.draw.rect(screen, TEXT_COLOR, rect, 2, border_radius=10)
        glyph_surf = VALUE_FONT.render(glyph, True, TEXT_COLOR)
        screen.blit(glyph_surf, glyph_surf.get_rect(center=rect.center))

    value_surf = VALUE_FONT.render(str(value), True, ACCENT_COLOR)
    value_rect = value_surf.get_rect(center=(cx + 146, y + 26))
    screen.blit(value_surf, value_rect)
    return minus_rect, plus_rect


def _draw_mode_button(screen, text, y, mouse_pos):
    rect = pygame.Rect(MENU_SIZE[0] // 2 - 170, y, 340, 54)
    color = HOVER_COLOR if rect.collidepoint(mouse_pos) else BOARD_COLOR
    pygame.draw.rect(screen, color, rect, border_radius=10)
    pygame.draw.rect(screen, TEXT_COLOR, rect, 2, border_radius=10)
    surf = MENU_FONT.render(text, True, TEXT_COLOR)
    screen.blit(surf, surf.get_rect(center=rect.center))
    return rect


MODES = [
    ("Human vs AI", ("HUMAN", "AI")),
    ("AI vs Human", ("AI", "HUMAN")),
    ("Human vs Human", ("HUMAN", "HUMAN")),
    ("AI vs AI", ("AI", "AI")),
]


# Fixed base seed used when deterministic mode is toggled on in the menu.
MENU_SEED = 0


def _draw_toggle(screen, deterministic, y, mouse_pos):
    rect = pygame.Rect(MENU_SIZE[0] // 2 - 170, y, 340, 46)
    hover = rect.collidepoint(mouse_pos)
    on_color = ACCENT_COLOR if deterministic else HOVER_COLOR
    pygame.draw.rect(screen, on_color if deterministic else BOARD_COLOR, rect,
                     border_radius=10)
    pygame.draw.rect(screen, TEXT_COLOR if hover else MUTED_COLOR, rect, 2,
                     border_radius=10)
    state = "ON" if deterministic else "OFF"
    surf = MENU_FONT.render(f"Deterministic: {state}", True, TEXT_COLOR)
    screen.blit(surf, surf.get_rect(center=rect.center))
    return rect


def setup_menu():
    """Interactive setup. Returns (rows, cols, connect, p1_type, p2_type).

    Applies the agent's deterministic/stochastic mode as a side effect before
    returning, based on the in-menu toggle.
    """
    screen = pygame.display.set_mode(MENU_SIZE)
    pygame.display.set_caption("ConnectX - Choose Your Board")
    rows, cols, connect = 6, 7, 4
    deterministic = main.SEED is not None
    clock = pygame.time.Clock()

    while True:
        mouse_pos = pygame.mouse.get_pos()
        connect_max = min(CONNECT_MAX, rows, cols)
        connect = clamp(connect, CONNECT_MIN, connect_max)

        screen.fill(BG_COLOR)
        title = TITLE_FONT.render("CONNECT X", True, TEXT_COLOR)
        screen.blit(title, (MENU_SIZE[0] // 2 - title.get_width() // 2, 36))

        rows_minus, rows_plus = _draw_stepper(screen, "Rows", rows, 130, mouse_pos)
        cols_minus, cols_plus = _draw_stepper(screen, "Columns", cols, 200, mouse_pos)
        conn_minus, conn_plus = _draw_stepper(
            screen, "In a row", connect, 270, mouse_pos
        )

        hint = HINT_FONT.render(
            f"rows/cols {ROWS_MIN}-{ROWS_MAX}, in-a-row {CONNECT_MIN}-{connect_max}",
            True,
            MUTED_COLOR,
        )
        screen.blit(hint, (MENU_SIZE[0] // 2 - hint.get_width() // 2, 330))

        toggle_rect = _draw_toggle(screen, deterministic, 348, mouse_pos)

        pick = MENU_FONT.render("Choose a mode to start:", True, MUTED_COLOR)
        screen.blit(pick, (MENU_SIZE[0] // 2 - pick.get_width() // 2, 402))

        mode_rects = []
        for i, (text, players) in enumerate(MODES):
            rect = _draw_mode_button(screen, text, 446 + i * 62, mouse_pos)
            mode_rects.append((rect, players))

        pygame.display.flip()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                pos = event.pos
                if rows_minus.collidepoint(pos):
                    rows = clamp(rows - 1, ROWS_MIN, ROWS_MAX)
                elif rows_plus.collidepoint(pos):
                    rows = clamp(rows + 1, ROWS_MIN, ROWS_MAX)
                elif cols_minus.collidepoint(pos):
                    cols = clamp(cols - 1, COLS_MIN, COLS_MAX)
                elif cols_plus.collidepoint(pos):
                    cols = clamp(cols + 1, COLS_MIN, COLS_MAX)
                elif conn_minus.collidepoint(pos):
                    connect = clamp(connect - 1, CONNECT_MIN, connect_max)
                elif conn_plus.collidepoint(pos):
                    connect = clamp(connect + 1, CONNECT_MIN, connect_max)
                elif toggle_rect.collidepoint(pos):
                    deterministic = not deterministic
                else:
                    for rect, players in mode_rects:
                        if rect.collidepoint(pos):
                            if deterministic:
                                main.set_seed(MENU_SEED)
                            else:
                                main.clear_seed()
                            return rows, cols, connect, players[0], players[1]

        clock.tick(60)


# --------------------------------------------------------------------------- #
# Game rendering
# --------------------------------------------------------------------------- #

def piece_color(mark):
    return RED_COLOR if mark == 1 else YELLOW_COLOR


def draw_board(screen, board, rows, cols, square, win_cells=None):
    radius = square // 2 - 6
    win_set = set(win_cells or [])
    # Clear the playing field (leave the top status row to draw_top_bar).
    pygame.draw.rect(screen, BG_COLOR, (0, square, cols * square, rows * square))

    for r in range(rows):
        for c in range(cols):
            cell_rect = (
                c * square,
                (r + 1) * square,
                square,
                square,
            )
            pygame.draw.rect(screen, BOARD_COLOR, cell_rect, border_radius=12)

            mark = board[r * cols + c]
            color = EMPTY_COLOR if mark == 0 else piece_color(mark)
            center = (
                int(c * square + square / 2),
                int((r + 1) * square + square / 2),
            )
            pygame.draw.circle(screen, color, center, radius)
            if (r, c) in win_set:
                pygame.draw.circle(screen, ACCENT_COLOR, center, radius, 5)
            else:
                pygame.draw.circle(screen, (0, 0, 0), center, radius, 2)
    pygame.display.update()


def draw_top_bar(screen, cols, square, turn_mark, preview_x=None, status=None):
    radius = square // 2 - 6
    pygame.draw.rect(screen, BG_COLOR, (0, 0, cols * square, square))
    if preview_x is not None:
        pygame.draw.circle(
            screen, piece_color(turn_mark), (preview_x, square // 2), radius
        )
    if status:
        surf = STATUS_FONT.render(status, True, TEXT_COLOR)
        screen.blit(surf, (12, square // 2 - surf.get_height() // 2))
    pygame.display.update((0, 0, cols * square, square))


def wait_for_reset(screen, cols, square, winner):
    clock = pygame.time.Clock()
    btn = pygame.Rect(cols * square // 2 - 150, square // 2 + 30, 300, 56)
    while True:
        mouse_pos = pygame.mouse.get_pos()
        pygame.draw.rect(screen, BG_COLOR, (0, 0, cols * square, square + 90))
        if winner == 0:
            label = MSG_FONT.render("Draw!", True, TEXT_COLOR)
        else:
            label = MSG_FONT.render(
                f"Player {winner} wins!", True, piece_color(winner)
            )
        screen.blit(label, (cols * square // 2 - label.get_width() // 2, 8))

        color = HOVER_COLOR if btn.collidepoint(mouse_pos) else BOARD_COLOR
        pygame.draw.rect(screen, color, btn, border_radius=10)
        pygame.draw.rect(screen, TEXT_COLOR, btn, 2, border_radius=10)
        surf = MENU_FONT.render("Back to menu", True, TEXT_COLOR)
        screen.blit(surf, surf.get_rect(center=btn.center))
        pygame.display.update()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.MOUSEBUTTONDOWN and btn.collidepoint(event.pos):
                return
        clock.tick(60)


# --------------------------------------------------------------------------- #
# Game loop
# --------------------------------------------------------------------------- #

def play_game(rows, cols, connect, p1_type, p2_type):
    square, width, height = board_geometry(rows, cols)
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption(f"ConnectX  {rows}x{cols}  connect {connect}")

    config = Configuration(columns=cols, rows=rows, inarow=connect)
    board = [0] * (rows * cols)
    draw_board(screen, board, rows, cols, square)

    turn = 0  # 0 -> mark 1 (moves first), 1 -> mark 2
    game_over = False
    winner = 0
    win_cells = None
    hover_x = None
    clock = pygame.time.Clock()

    def apply_move(col, mark):
        nonlocal game_over, winner, win_cells
        drop_piece(board, col, mark, rows, cols)
        cells = winning_cells(board, mark, rows, cols, connect)
        if cells:
            game_over, winner, win_cells = True, mark, cells
        elif is_full(board):
            game_over, winner = True, 0

    while not game_over:
        current_type = p1_type if turn == 0 else p2_type
        mark = turn + 1
        moved = False

        if current_type == "HUMAN":
            draw_top_bar(
                screen, cols, square, mark, preview_x=hover_x,
                status=f"Player {mark} - your move",
            )
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()
                if event.type == pygame.MOUSEMOTION:
                    hover_x = event.pos[0]
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    col = event.pos[0] // square
                    if 0 <= col < cols and col in legal_moves(board, cols):
                        apply_move(col, mark)
                        moved = True
                        hover_x = None
                        break
        else:  # AI or engine turn
            draw_top_bar(
                screen, cols, square, mark, status=f"Player {mark} ({current_type}) thinking..."
            )
            pygame.event.pump()
            obs = Observation(board.copy(), mark)
            start = time.time()
            col = main.act(obs, config)
            elapsed = time.time() - start
            legal = legal_moves(board, cols)
            if col not in legal:
                print(f"AI returned illegal column {col}; using first legal move.")
                col = legal[0]
            print(f"P{mark} ({current_type}) -> col {col}  ({elapsed:.2f}s)")
            apply_move(col, mark)
            moved = True

        if moved:
            draw_board(screen, board, rows, cols, square, win_cells)
            turn ^= 1

        clock.tick(60)

    draw_board(screen, board, rows, cols, square, win_cells)
    wait_for_reset(screen, cols, square, winner)


def main_loop():
    while True:
        rows, cols, connect, p1, p2 = setup_menu()
        play_game(rows, cols, connect, p1, p2)


if __name__ == "__main__":
    main_loop()
