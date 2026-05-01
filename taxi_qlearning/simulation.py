"""
simulation.py - Pygame visual simulation for the Taxi-v3 Q-Learning agent.

Usage:
    python simulation.py demo    # Load qtable.npy and watch the trained agent
    python simulation.py train   # Train from scratch with live rendering

Controls:
    SPACE        - Pause / Resume
    DRAG SLIDER  - Smoothly control simulation speed
    R            - Restart current episode
    Q / Escape   - Quit
"""

import math
import os
import sys
import time

import gymnasium as gym
import numpy as np
import pygame

try:
    from agent import QLearningAgent
except ImportError:
    print("[ERROR] Cannot import QLearningAgent from agent.py.")
    sys.exit(1)


# ═══════════════════════════════════════════════════════════════════════════
#  LAYOUT & WINDOW CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════

GRID_COLS = 5
GRID_ROWS = 5
CELL_SIZE = 108  # px per cell
GRID_W = GRID_COLS * CELL_SIZE  # 540
GRID_H = GRID_ROWS * CELL_SIZE  # 540
PANEL_W = 330
WIN_W = GRID_W + PANEL_W  # 870
TITLE_H = 56
LEGEND_H = 160  # legend strip below the grid
WIN_H = GRID_H + TITLE_H + LEGEND_H  # 756
GRID_OFF_X = 0
GRID_OFF_Y = TITLE_H
LEGEND_OFF_Y = TITLE_H + GRID_H  # y where legend strip starts
FPS = 60

# ── Colour palette ────────────────────────────────────────────────────────
C_BG = (14, 14, 24)
C_TITLE_BG = (20, 20, 40)
C_CELL = (28, 28, 52)
C_CELL_BDR = (55, 55, 90)
C_WALL = (220, 60, 60)
C_PANEL_BG = (18, 18, 34)
C_DIVIDER = (55, 55, 90)
C_DARK_FILL = (24, 24, 46)

C_TAXI = (255, 215, 0)
C_TAXI_ROOF = (30, 30, 50)
C_PASSENGER = (0, 210, 255)
C_DEST_RING = (60, 230, 80)

C_WHITE = (235, 235, 255)
C_GRAY = (128, 128, 162)
C_DARK_GRAY = (58, 58, 88)
C_YELLOW = (255, 215, 0)
C_CYAN = (0, 210, 255)
C_GREEN = (60, 230, 80)
C_RED = (220, 70, 70)
C_ORANGE = (255, 150, 40)

# Location colours: R, G, Y, B
LOC_COLOURS = [(210, 55, 55), (55, 195, 75), (210, 190, 0), (55, 110, 210)]
LOC_LABELS = ["R", "G", "Y", "B"]
LOC_CELLS = [(0, 0), (0, 4), (4, 0), (4, 3)]  # (row, col)

# Walls: (row, col, 'R') means wall on the right edge of that cell
WALLS = [
    (0, 1, "R"),
    (1, 1, "R"),
    (3, 0, "R"),
    (3, 2, "R"),
    (4, 0, "R"),
    (4, 2, "R"),
]


# ═══════════════════════════════════════════════════════════════════════════
#  SPEED HELPERS  (exponential curve → smooth over full slider range)
# ═══════════════════════════════════════════════════════════════════════════

DELAY_MAX_MS = 600.0  # slowest  (slider left  = 0.0)
DELAY_MIN_MS = 2.0  # fastest  (slider right = 1.0)


def fraction_to_delay(fraction: float) -> float:
    """
    Map slider fraction [0, 1] → delay in milliseconds using a log scale.
    This ensures comfortable control across the full range:
        fraction 0.0  →  ~600 ms  (very slow, one step per 0.6 s)
        fraction 0.3  →  ~120 ms  (slow, easy to follow)
        fraction 0.5  →  ~35  ms  (medium)
        fraction 0.7  →  ~10  ms  (fast)
        fraction 1.0  →  ~2   ms  (near-instant)
    """
    fraction = max(0.0, min(1.0, fraction))
    log_hi = math.log(DELAY_MAX_MS)
    log_lo = math.log(DELAY_MIN_MS)
    return math.exp(log_hi + fraction * (log_lo - log_hi))


def delay_to_label(delay_ms: float) -> str:
    """Human-readable speed label for a given delay."""
    if delay_ms >= 400:
        return "Very Slow"
    if delay_ms >= 180:
        return "Slow"
    if delay_ms >= 70:
        return "Medium"
    if delay_ms >= 20:
        return "Fast"
    if delay_ms >= 6:
        return "Very Fast"
    return "Max Speed"


# ═══════════════════════════════════════════════════════════════════════════
#  SLIDER CLASS  (continuous, draggable)
# ═══════════════════════════════════════════════════════════════════════════


class Slider:
    """
    A horizontal, continuously-draggable slider.

    Attributes:
        fraction (float):  Current position in [0.0, 1.0].
                           0 = leftmost (slowest), 1 = rightmost (fastest).
    """

    TRACK_H = 8  # height of the track bar
    HANDLE_R = 11  # radius of the circular handle

    def __init__(self, x: int, y: int, width: int, init_fraction: float = 0.5):
        self.x = x
        self.y = y
        self.width = width
        self.fraction = max(0.0, min(1.0, init_fraction))
        self.dragging = False

    # ── Geometry ──────────────────────────────────────────────────────────

    @property
    def _track_rect(self) -> pygame.Rect:
        return pygame.Rect(self.x, self.y, self.width, self.TRACK_H)

    @property
    def handle_cx(self) -> int:
        return int(self.x + self.fraction * self.width)

    @property
    def handle_cy(self) -> int:
        return self.y + self.TRACK_H // 2

    def _hit_rect(self) -> pygame.Rect:
        """Generous hit-test area around the handle."""
        r = self.HANDLE_R + 8
        return pygame.Rect(self.handle_cx - r, self.handle_cy - r, r * 2, r * 2)

    # ── Event handling ────────────────────────────────────────────────────

    def handle_event(self, event) -> bool:
        """
        Process a pygame event. Returns True if the slider consumed it.
        Call this before any other event handling in the main loop.
        """
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self._hit_rect().collidepoint(
                event.pos
            ) or self._track_rect.collidepoint(event.pos):
                self.dragging = True
                self._update_from_mouse(event.pos[0])
                return True

        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            if self.dragging:
                self.dragging = False
                return True

        elif event.type == pygame.MOUSEMOTION:
            if self.dragging:
                self._update_from_mouse(event.pos[0])
                return True

        return False

    def _update_from_mouse(self, mouse_x: int):
        rel = mouse_x - self.x
        self.fraction = max(0.0, min(1.0, rel / self.width))

    # ── Drawing ───────────────────────────────────────────────────────────

    def draw(self, surface, font_small, font_val):
        tx, ty = self.x, self.y
        tw = self.width
        cx, cy = self.handle_cx, self.handle_cy

        # ── Track background (full bar)
        pygame.draw.rect(
            surface, C_DARK_GRAY, (tx, ty, tw, self.TRACK_H), border_radius=5
        )

        # ── Filled portion (left of handle = active)
        filled_w = max(0, cx - tx)
        if filled_w > 0:
            pygame.draw.rect(
                surface, C_CYAN, (tx, ty, filled_w, self.TRACK_H), border_radius=5
            )

        # ── Track border
        pygame.draw.rect(
            surface, C_DIVIDER, (tx, ty, tw, self.TRACK_H), 1, border_radius=5
        )

        # ── Tick marks at 0%, 25%, 50%, 75%, 100%
        for pct in (0.0, 0.25, 0.5, 0.75, 1.0):
            tick_x = int(tx + pct * tw)
            col = C_CYAN if pct <= self.fraction else C_DARK_GRAY
            pygame.draw.line(
                surface, col, (tick_x, ty - 4), (tick_x, ty + self.TRACK_H + 4), 1
            )

        # ── Handle shadow (slightly bigger dark circle behind)
        pygame.draw.circle(surface, C_DARK_GRAY, (cx, cy), self.HANDLE_R + 3)

        # ── Handle fill
        handle_col = C_YELLOW if self.dragging else C_CYAN
        pygame.draw.circle(surface, handle_col, (cx, cy), self.HANDLE_R)

        # ── Handle border
        border_col = C_WHITE if self.dragging else C_WHITE
        pygame.draw.circle(surface, border_col, (cx, cy), self.HANDLE_R, 2)

        # ── Speed label centred below the handle
        delay_ms = fraction_to_delay(self.fraction)
        spd_label = delay_to_label(delay_ms)
        ms_label = f"{int(delay_ms)} ms / step"

        lbl_surf = font_val.render(
            spd_label, True, C_YELLOW if self.dragging else C_WHITE
        )
        ms_surf = font_small.render(ms_label, True, C_GRAY)

        lbl_rect = lbl_surf.get_rect(centerx=cx, top=ty + self.TRACK_H + 10)
        ms_rect = ms_surf.get_rect(centerx=cx, top=lbl_rect.bottom + 2)

        surface.blit(lbl_surf, lbl_rect)
        surface.blit(ms_surf, ms_rect)

        # ── "SLOW" / "FAST" end labels
        slow_s = font_small.render("SLOW", True, C_DARK_GRAY)
        fast_s = font_small.render("FAST", True, C_DARK_GRAY)
        surface.blit(slow_s, (tx, ty + self.TRACK_H + 10))
        surface.blit(fast_s, (tx + tw - fast_s.get_width(), ty + self.TRACK_H + 10))


# ═══════════════════════════════════════════════════════════════════════════
#  GENERIC DRAWING HELPERS
# ═══════════════════════════════════════════════════════════════════════════


def cell_rect(row: int, col: int) -> pygame.Rect:
    x = GRID_OFF_X + col * CELL_SIZE
    y = GRID_OFF_Y + row * CELL_SIZE
    return pygame.Rect(x, y, CELL_SIZE, CELL_SIZE)


def cell_center(row: int, col: int):
    r = cell_rect(row, col)
    return r.centerx, r.centery


def make_font(size: int, bold: bool = False) -> pygame.font.Font:
    for name in ("Consolas", "Courier New", "Lucida Console", "monospace"):
        try:
            f = pygame.font.SysFont(name, size, bold=bold)
            if f:
                return f
        except Exception:
            pass
    return pygame.font.Font(None, size)


def draw_text(
    surface, text: str, font, colour, x: int, y: int, align: str = "left"
) -> int:
    """Render text and return the bottom-y of the rendered rect."""
    surf = font.render(str(text), True, colour)
    rect = surf.get_rect()
    if align == "center":
        rect.centerx, rect.top = x, y
    elif align == "right":
        rect.right, rect.top = x, y
    else:
        rect.left, rect.top = x, y
    surface.blit(surf, rect)
    return rect.bottom


def draw_h_line(surface, y: int, x1: int, x2: int) -> int:
    pygame.draw.line(surface, C_DIVIDER, (x1, y), (x2, y), 1)
    return y + 10


def draw_progress_bar(surface, x, y, w, h, fraction, fg, bg=C_DARK_FILL):
    fraction = max(0.0, min(1.0, float(fraction)))
    pygame.draw.rect(surface, bg, (x, y, w, h), border_radius=4)
    if fraction > 0:
        pygame.draw.rect(surface, fg, (x, y, int(w * fraction), h), border_radius=4)
    pygame.draw.rect(surface, C_DIVIDER, (x, y, w, h), 1, border_radius=4)


def rolling_avg(lst, window: int = 10) -> float:
    if not lst:
        return 0.0
    return float(np.mean(lst[-window:]))


# ═══════════════════════════════════════════════════════════════════════════
#  GRID DRAWING
# ═══════════════════════════════════════════════════════════════════════════


def draw_grid_background(surface):
    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            r = cell_rect(row, col)
            pygame.draw.rect(surface, C_CELL, r)
            pygame.draw.rect(surface, C_CELL_BDR, r, 1)


def draw_walls(surface):
    for row, col, side in WALLS:
        r = cell_rect(row, col)
        if side == "R":
            x = r.right
            y1 = r.top + 5
            y2 = r.bottom - 5
            pygame.draw.line(surface, C_WALL, (x, y1), (x, y2), 5)


def draw_location_markers(surface, fonts):
    for idx, (row, col) in enumerate(LOC_CELLS):
        cx, cy = cell_center(row, col)
        colour = LOC_COLOURS[idx]
        pygame.draw.circle(surface, colour, (cx, cy), 28)
        pygame.draw.circle(surface, C_WHITE, (cx, cy), 28, 2)
        draw_text(
            surface, LOC_LABELS[idx], fonts["loc"], C_WHITE, cx, cy - 11, align="center"
        )


def draw_destination(surface, dest_row: int, dest_col: int):
    cx, cy = cell_center(dest_row, dest_col)
    size = 36
    pts = [(cx, cy - size), (cx + size, cy), (cx, cy + size), (cx - size, cy)]
    pygame.draw.polygon(surface, C_DEST_RING, pts, 3)
    inner = [
        (cx, cy - size + 9),
        (cx + size - 9, cy),
        (cx, cy + size - 9),
        (cx - size + 9, cy),
    ]
    pygame.draw.polygon(surface, C_DEST_RING, inner, 1)


def draw_passenger(surface, p_row: int, p_col: int):
    cx, cy = cell_center(p_row, p_col)
    pygame.draw.circle(surface, C_PASSENGER, (cx, cy - 6), 14)
    pygame.draw.circle(surface, C_WHITE, (cx, cy - 6), 14, 2)


def draw_taxi(surface, taxi_row: int, taxi_col: int, has_passenger: bool, fonts):
    r = cell_rect(taxi_row, taxi_col)
    cx, cy = r.centerx, r.centery

    # Body
    body = pygame.Rect(cx - 30, cy - 18, 60, 36)
    pygame.draw.rect(surface, C_TAXI, body, border_radius=8)
    pygame.draw.rect(surface, (200, 160, 0), body, 2, border_radius=8)

    # Roof
    roof = pygame.Rect(cx - 18, cy - 30, 36, 16)
    pygame.draw.rect(surface, C_TAXI_ROOF, roof, border_radius=5)
    pygame.draw.rect(surface, C_YELLOW, roof, 2, border_radius=5)

    # Wheels
    for wx in (cx - 22, cx + 22):
        pygame.draw.circle(surface, (40, 40, 40), (wx, cy + 18), 8)
        pygame.draw.circle(surface, (90, 90, 90), (wx, cy + 18), 8, 2)

    # Headlight
    pygame.draw.circle(surface, (255, 255, 200), (cx + 30, cy - 4), 5)

    # Passenger indicator inside taxi
    if has_passenger:
        pygame.draw.circle(surface, C_PASSENGER, (cx, cy - 5), 9)
        pygame.draw.circle(surface, C_WHITE, (cx, cy - 5), 9, 1)


def draw_grid(
    surface, taxi_row: int, taxi_col: int, pass_loc: int, dest_idx: int, fonts
):
    draw_grid_background(surface)
    draw_walls(surface)
    draw_location_markers(surface, fonts)

    d_row, d_col = LOC_CELLS[dest_idx]
    draw_destination(surface, d_row, d_col)

    has_passenger = pass_loc == 4
    if not has_passenger:
        p_row, p_col = LOC_CELLS[pass_loc]
        draw_passenger(surface, p_row, p_col)

    draw_taxi(surface, taxi_row, taxi_col, has_passenger, fonts)


# ═══════════════════════════════════════════════════════════════════════════
#  LEGEND STRIP  (below the grid, always visible)
# ═══════════════════════════════════════════════════════════════════════════


def draw_legend_strip(surface, fonts):
    """
    Draw a permanent legend panel beneath the 5×5 grid.
    Icons are drawn first; labels are centered BELOW each icon so that
    nothing overlaps regardless of text length.

    Layout (all y values relative to LEGEND_OFF_Y):
        0 – 26  : title bar
       27 – 90  : row 1  (5 game-object icons)
       91 – 155 : row 2  (4 pickup/dropoff location circles)
    """
    lx = 0
    ly = LEGEND_OFF_Y
    lw = GRID_W
    lh = LEGEND_H

    key_font = fonts["key"]
    lbl_font = fonts["small"]

    # ── Background & borders ──────────────────────────────────────────────
    pygame.draw.rect(surface, (15, 15, 30), (lx, ly, lw, lh))
    pygame.draw.line(surface, C_DIVIDER, (lx, ly), (lx + lw, ly), 1)
    pygame.draw.line(surface, C_DIVIDER, (lx, ly + lh - 1), (lx + lw, ly + lh - 1), 1)

    # ── Title row ─────────────────────────────────────────────────────────
    draw_text(surface, "LEGEND", key_font, C_YELLOW, lx + 10, ly + 6)
    pygame.draw.line(surface, C_DIVIDER, (lx + 10, ly + 22), (lx + lw - 10, ly + 22), 1)

    # ── Shared geometry ───────────────────────────────────────────────────
    # 5 equally-spaced columns across GRID_W (108 px apart = one cell width)
    COL5 = [54, 162, 270, 378, 486]
    # 4 equally-spaced columns for location circles
    COL4 = [67, 202, 337, 472]

    # Vertical centres
    ICON1_CY = ly + 50  # icon centre-y  for row 1
    TEXT1_Y = ly + 68  # first text line below row-1 icon
    TEXT1B_Y = ly + 81  # second text line (sub-label)

    SEP_Y = ly + 97  # separator between the two rows
    ICON2_CY = ly + 122  # icon centre-y  for row 2
    TEXT2_Y = ly + 140  # text line below row-2 icon

    # Helper: draw a line of text horizontally centred at x
    def ct(text, font, colour, cx, ty):
        draw_text(surface, text, font, colour, cx, ty, align="center")

    # ── ROW 1 : game objects ──────────────────────────────────────────────

    # 1a — Taxi (no passenger)
    cx, cy = COL5[0], ICON1_CY
    pygame.draw.rect(
        surface, C_TAXI, pygame.Rect(cx - 17, cy - 9, 34, 18), border_radius=4
    )
    pygame.draw.rect(
        surface, C_TAXI_ROOF, pygame.Rect(cx - 10, cy - 17, 20, 9), border_radius=3
    )
    pygame.draw.rect(
        surface, C_YELLOW, pygame.Rect(cx - 10, cy - 17, 20, 9), 1, border_radius=3
    )
    ct("Taxi", lbl_font, C_YELLOW, cx, TEXT1_Y)
    ct("(Agent)", lbl_font, C_GRAY, cx, TEXT1B_Y)

    # 1b — Taxi carrying passenger (cyan dot inside body)
    cx, cy = COL5[1], ICON1_CY
    pygame.draw.rect(
        surface, C_TAXI, pygame.Rect(cx - 17, cy - 9, 34, 18), border_radius=4
    )
    pygame.draw.rect(
        surface, C_TAXI_ROOF, pygame.Rect(cx - 10, cy - 17, 20, 9), border_radius=3
    )
    pygame.draw.rect(
        surface, C_YELLOW, pygame.Rect(cx - 10, cy - 17, 20, 9), 1, border_radius=3
    )
    pygame.draw.circle(surface, C_PASSENGER, (cx, cy - 1), 6)
    ct("Taxi +", lbl_font, C_CYAN, cx, TEXT1_Y)
    ct("Passenger", lbl_font, C_CYAN, cx, TEXT1B_Y)

    # 1c — Passenger waiting (cyan circle)
    cx, cy = COL5[2], ICON1_CY
    pygame.draw.circle(surface, C_PASSENGER, (cx, cy), 12)
    pygame.draw.circle(surface, C_WHITE, (cx, cy), 12, 2)
    ct("Passenger", lbl_font, C_CYAN, cx, TEXT1_Y)
    ct("(waiting)", lbl_font, C_GRAY, cx, TEXT1B_Y)

    # 1d — Destination (green diamond outline)
    cx, cy = COL5[3], ICON1_CY
    sz = 15
    pts = [(cx, cy - sz), (cx + sz, cy), (cx, cy + sz), (cx - sz, cy)]
    pygame.draw.polygon(surface, C_DEST_RING, pts, 3)
    ct("Destination", lbl_font, C_GREEN, cx, TEXT1_Y)
    ct("(drop here)", lbl_font, C_GRAY, cx, TEXT1B_Y)

    # 1e — Wall (thick red vertical line)
    cx, cy = COL5[4], ICON1_CY
    pygame.draw.line(surface, C_WALL, (cx, cy - 15), (cx, cy + 15), 5)
    pygame.draw.line(surface, (255, 120, 120), (cx, cy - 15), (cx, cy + 15), 1)
    ct("Wall", lbl_font, C_RED, cx, TEXT1_Y)
    ct("(blocked)", lbl_font, C_GRAY, cx, TEXT1B_Y)

    # ── Separator + row-2 heading ─────────────────────────────────────────
    pygame.draw.line(surface, C_DIVIDER, (lx + 10, SEP_Y), (lx + lw - 10, SEP_Y), 1)
    draw_text(
        surface,
        "Pickup / Dropoff corners  (taxi can only load & unload here):",
        lbl_font,
        C_GRAY,
        lx + 10,
        SEP_Y + 4,
    )

    # ── ROW 2 : R / G / Y / B location circles ───────────────────────────
    loc_items = [
        ("R", "Red", LOC_COLOURS[0]),
        ("G", "Green", LOC_COLOURS[1]),
        ("Y", "Yellow", LOC_COLOURS[2]),
        ("B", "Blue", LOC_COLOURS[3]),
    ]
    for col_x, (letter, name, colour) in zip(COL4, loc_items):
        cy = ICON2_CY
        pygame.draw.circle(surface, colour, (col_x, cy), 16)
        pygame.draw.circle(surface, C_WHITE, (col_x, cy), 16, 2)
        ct(letter, fonts["loc"], C_WHITE, col_x, cy - 11)
        ct(name, lbl_font, C_WHITE, col_x, TEXT2_Y)


# ═══════════════════════════════════════════════════════════════════════════
#  TITLE BAR
# ═══════════════════════════════════════════════════════════════════════════


def draw_title_bar(surface, mode: str, paused: bool, fonts):
    pygame.draw.rect(surface, C_TITLE_BG, (0, 0, WIN_W, TITLE_H))
    pygame.draw.line(surface, C_DIVIDER, (0, TITLE_H - 1), (WIN_W, TITLE_H - 1), 1)

    draw_text(
        surface,
        "TAXI-v3  |  Q-LEARNING SIMULATION",
        fonts["title"],
        C_YELLOW,
        WIN_W // 2,
        8,
        align="center",
    )

    mode_str = f"MODE: {mode.upper()}"
    pause_str = "  PAUSED" if paused else ""

    draw_text(surface, mode_str, fonts["small"], C_GRAY, 10, 34)
    draw_text(surface, pause_str, fonts["small"], C_ORANGE, 160, 34)


# ═══════════════════════════════════════════════════════════════════════════
#  STATS PANEL
# ═══════════════════════════════════════════════════════════════════════════


def draw_panel(surface, fonts, info: dict, slider: "Slider"):
    px = GRID_W + 10
    pw = PANEL_W - 14
    rx = WIN_W - 8

    # Panel background & left border
    pygame.draw.rect(surface, C_PANEL_BG, (GRID_W, 0, PANEL_W, WIN_H + LEGEND_H))
    pygame.draw.line(surface, C_DIVIDER, (GRID_W, 0), (GRID_W, WIN_H), 1)

    # ── helpers scoped to this panel ─────────────────────────────────────
    def divider(y: int) -> int:
        pygame.draw.line(surface, C_DIVIDER, (px, y), (px + pw - 4, y), 1)
        return y + 10

    def lv(label: str, val, y: int, vc=C_WHITE) -> int:
        draw_text(surface, label, fonts["small"], C_GRAY, px, y)
        draw_text(surface, str(val), fonts["val"], vc, rx, y, align="right")
        return y + 22

    y = TITLE_H + 10

    # ── Title block ───────────────────────────────────────────────────────
    y = (
        draw_text(surface, "Q-LEARNING AGENT", fonts["panel_title"], C_YELLOW, px, y)
        + 4
    )
    y = (
        draw_text(
            surface, "Taxi Navigation  (Gymnasium v3)", fonts["small"], C_GRAY, px, y
        )
        + 8
    )
    y = divider(y)

    # ── Stats ─────────────────────────────────────────────────────────────
    ep = info.get("episode", 0)
    step = info.get("step", 0)
    rew = info.get("episode_reward", 0.0)
    best = info.get("best_reward", 0.0)
    avg = info.get("avg10", 0.0)
    eps = info.get("epsilon", 1.0)
    hist = info.get("history", [])
    status = info.get("status", "Navigating")

    y = lv("EPISODE :", ep, y)
    y = lv("STEP    :", step, y)
    y = lv("EP REW  :", f"{rew:+.0f}", y, C_GREEN if rew >= 0 else C_RED)
    y = lv("BEST    :", f"{best:+.0f}", y, C_CYAN)
    y = lv("AVG(10) :", f"{avg:+.1f}", y, C_ORANGE)
    y = divider(y)

    # ── Status badge ──────────────────────────────────────────────────────
    badge_col = {
        "Navigating": C_CYAN,
        "Picked up!": C_YELLOW,
        "Dropped off!": C_GREEN,
        "Crashed!": C_RED,
    }.get(status, C_GRAY)

    badge_rect = pygame.Rect(px, y, pw - 4, 26)
    badge_bg = tuple(max(0, c - 18) for c in badge_col)
    pygame.draw.rect(surface, badge_bg, badge_rect, border_radius=6)
    pygame.draw.rect(surface, badge_col, badge_rect, 1, border_radius=6)
    draw_text(
        surface,
        status,
        fonts["val"],
        badge_col,
        px + (pw - 4) // 2,
        y + 5,
        align="center",
    )
    y += 34
    y = divider(y)

    # ── Epsilon bar ───────────────────────────────────────────────────────
    y = draw_text(surface, "EPSILON:", fonts["small"], C_GRAY, px, y) + 4
    draw_progress_bar(surface, px, y, pw - 4, 12, eps, C_ORANGE)
    draw_text(surface, f"{eps:.3f}", fonts["small"], C_ORANGE, rx, y - 1, align="right")
    y += 20
    y = divider(y)

    # ── SPEED SLIDER ──────────────────────────────────────────────────────
    y = draw_text(surface, "SIMULATION SPEED", fonts["small"], C_GRAY, px, y) + 12

    # Sync the slider's x/y to current panel position (first frame calibration)
    slider.x = px
    slider.y = y
    slider.width = pw - 4

    slider.draw(surface, fonts["small"], fonts["val"])

    # After slider: account for label height below track
    y = slider.y + Slider.TRACK_H + 48
    y = divider(y)

    # ── Reward history mini-chart ─────────────────────────────────────────
    y = (
        draw_text(
            surface, "REWARD HISTORY (last 20 eps):", fonts["small"], C_GRAY, px, y
        )
        + 4
    )

    ch = 64
    cw = pw - 4
    chart = pygame.Rect(px, y, cw, ch)
    pygame.draw.rect(surface, C_DARK_FILL, chart, border_radius=4)
    pygame.draw.rect(surface, C_DIVIDER, chart, 1, border_radius=4)

    if len(hist) >= 2:
        tail = hist[-20:]
        hi_val = max(abs(v) for v in tail) or 1.0
        bar_w = max(1, (cw - 4) // len(tail))
        base_y = y + ch // 2
        pygame.draw.line(
            surface, C_DARK_GRAY, (px + 2, base_y), (px + cw - 2, base_y), 1
        )
        for i, val in enumerate(tail):
            bh = max(2, int((abs(val) / hi_val) * ((ch - 6) / 2)))
            bx = px + 2 + i * bar_w
            col = C_GREEN if val >= 0 else C_RED
            if val >= 0:
                r = pygame.Rect(bx, base_y - bh, max(bar_w - 1, 1), bh)
            else:
                r = pygame.Rect(bx, base_y, max(bar_w - 1, 1), bh)
            pygame.draw.rect(surface, col, r, border_radius=2)

    y += ch + 8
    y = divider(y)

    # ── Controls ─────────────────────────────────────────────────────────
    y = draw_text(surface, "CONTROLS", fonts["small"], C_GRAY, px, y) + 6
    for key, desc in [
        ("SPACE", "Pause / Resume"),
        ("DRAG", "Adjust Speed"),
        ("R", "Restart Episode"),
        ("Q / ESC", "Quit"),
    ]:
        draw_text(surface, key, fonts["key"], C_YELLOW, px, y)
        draw_text(surface, desc, fonts["small"], C_GRAY, px + 72, y)
        y += 20


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════


def main():
    # ── Mode from CLI ──────────────────────────────────────────────────────
    mode = "demo"
    if len(sys.argv) > 1 and sys.argv[1].lower() in ("train", "demo"):
        mode = sys.argv[1].lower()

    # ── Pygame ────────────────────────────────────────────────────────────
    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("Taxi-v3  |  Q-Learning Simulation")
    clock = pygame.time.Clock()

    fonts = {
        "title": make_font(20, bold=True),
        "panel_title": make_font(16, bold=True),
        "val": make_font(14, bold=True),
        "small": make_font(12),
        "key": make_font(12, bold=True),
        "loc": make_font(22, bold=True),
    }

    # ── Slider  (initial fraction = 0.35 → ~120 ms = comfortable "slow" speed) ──
    # x / y / width will be re-calibrated on first draw_panel call.
    slider = Slider(x=GRID_W + 10, y=400, width=PANEL_W - 24, init_fraction=0.35)

    # ── Environment ───────────────────────────────────────────────────────
    env = gym.make("Taxi-v3")
    state_size = env.observation_space.n  # 500
    action_size = env.action_space.n  # 6

    # ── Agent ─────────────────────────────────────────────────────────────
    if mode == "demo":
        qtable_path = os.path.join(os.path.dirname(__file__), "qtable.npy")
        if not os.path.exists(qtable_path):
            print(f"[ERROR] '{qtable_path}' not found. Run 'python main.py' first.")
            pygame.quit()
            sys.exit(1)
        agent = QLearningAgent(
            state_size, action_size, epsilon=0.0, epsilon_min=0.0, epsilon_decay=1.0
        )
        agent.q_table = np.load(qtable_path)
        print(f"[Demo]  Q-table loaded  ({qtable_path})")
    else:
        agent = QLearningAgent(
            state_size,
            action_size,
            learning_rate=0.1,
            discount_factor=0.99,
            epsilon=1.0,
            epsilon_decay=0.995,
            epsilon_min=0.01,
        )
        print("[Train] Training from scratch with live rendering.")

    # ── Episode state ─────────────────────────────────────────────────────
    obs, _ = env.reset()
    state = int(obs)
    taxi_r, taxi_c, pass_loc, dest_idx = env.unwrapped.decode(state)

    episode = 1
    step_count = 0
    episode_reward = 0.0
    best_reward = float("-inf")
    reward_history = []
    status = "Navigating"
    paused = False
    do_restart = False
    last_step_time = time.time()

    # ═══════════════════════════════════════════════════════════════════════
    #  MAIN LOOP
    # ═══════════════════════════════════════════════════════════════════════
    running = True
    while running:
        # ── Events ────────────────────────────────────────────────────────
        for event in pygame.event.get():
            # Slider gets first pick of mouse events
            if slider.handle_event(event):
                continue

            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                k = event.key
                if k in (pygame.K_q, pygame.K_ESCAPE):
                    running = False
                elif k == pygame.K_SPACE:
                    paused = not paused
                elif k == pygame.K_r:
                    do_restart = True

        # ── Restart ───────────────────────────────────────────────────────
        if do_restart:
            obs, _ = env.reset()
            state = int(obs)
            taxi_r, taxi_c, pass_loc, dest_idx = env.unwrapped.decode(state)
            episode_reward = 0.0
            step_count = 0
            status = "Navigating"
            do_restart = False
            last_step_time = time.time()

        # ── Simulation step (rate-limited by slider) ──────────────────────
        delay_s = fraction_to_delay(slider.fraction) / 1000.0
        now = time.time()

        if not paused and (now - last_step_time) >= delay_s:
            last_step_time = now

            action = agent.choose_action(state)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            reward = float(reward)
            next_state = int(obs)

            if mode == "train":
                agent.learn(state, action, reward, next_state, done)

            episode_reward += reward
            step_count += 1
            state = next_state
            taxi_r, taxi_c, pass_loc, dest_idx = env.unwrapped.decode(state)

            # Status label
            if reward == 20:
                status = "Dropped off!"
            elif reward == -10:
                status = "Crashed!"
            elif reward > 0:
                status = "Picked up!"
            else:
                status = "Navigating"

            if done:
                best_reward = max(best_reward, episode_reward)
                reward_history.append(episode_reward)

                if mode == "train":
                    agent.decay_epsilon()

                episode += 1
                episode_reward = 0.0
                step_count = 0
                obs, _ = env.reset()
                state = int(obs)
                taxi_r, taxi_c, pass_loc, dest_idx = env.unwrapped.decode(state)
                status = "Navigating"

        # ── Draw ──────────────────────────────────────────────────────────
        screen.fill(C_BG)

        draw_title_bar(screen, mode, paused, fonts)
        draw_grid(screen, int(taxi_r), int(taxi_c), int(pass_loc), int(dest_idx), fonts)
        draw_legend_strip(screen, fonts)

        panel_info = {
            "episode": episode,
            "step": step_count,
            "episode_reward": episode_reward,
            "best_reward": best_reward if best_reward != float("-inf") else 0.0,
            "avg10": rolling_avg(reward_history, 10),
            "epsilon": agent.epsilon,
            "mode": mode,
            "status": status,
            "history": reward_history,
        }
        draw_panel(screen, fonts, panel_info, slider)

        pygame.display.flip()
        clock.tick(FPS)

    # ── Cleanup ───────────────────────────────────────────────────────────
    env.close()
    pygame.quit()
    print(
        f"\n[Simulation ended]  "
        f"Episodes: {episode}  |  "
        f"Best reward: {best_reward:.0f}  |  "
        f"Avg-10: {rolling_avg(reward_history):.1f}"
    )
    sys.exit(0)


if __name__ == "__main__":
    main()
