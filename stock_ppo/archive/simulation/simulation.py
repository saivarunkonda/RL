"""
simulation.py - Human vs AI Investment Simulator (Pygame)

Modes:
    python simulation.py demo    # Watch the trained AI trade on test data
    python simulation.py play    # YOU trade vs the AI — interactive mode

Layout (1280 x 780):
┌─────────────────────────────────────────────────────────────────────────────┐
│  TITLE BAR  — date, mode, portfolio values                    (h=52)        │
├──────────────────────────┬──────────────────────────┬───────────────────────┤
│  PRICE CHART             │  EQUITY CURVE            │  CONTROL PANEL        │
│  (selected asset, 60d)   │  Human / AI / Market     │  Human sliders        │
│  (w=420, h=220)          │  (w=420, h=220)          │  AI weights display   │
│                          │                          │  Stats                │
├──────────────────────────┴──────────────────────────┤  Next Day button      │
│  ALLOCATION BARS                                    │  (w=400)              │
│  Human (green) vs AI (blue) side by side            │                       │
│  one bar per asset (h=240)                          │                       │
├─────────────────────────────────────────────────────┤                       │
│  ASSET TABS  (select which asset to chart)  (h=46)  │                       │
└─────────────────────────────────────────────────────┴───────────────────────┘
"""

import math
import os
import sys
import time

import numpy as np
import pygame

# ── Project root on path ─────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config import (
    ACT_DIM,
    AI_COLOR,
    ALL_TICKERS,
    ASSET_COLORS,
    ASSET_LABELS,
    HUMAN_COLOR,
    INITIAL_BALANCE,
    MARKET_COLOR,
    MODEL_PATH,
    N_ASSETS,
    N_FEAT,
    OBS_DIM,
    TICKERS_CRYPTO,
    TICKERS_STOCKS,
    UI_BG,
    UI_BORDER,
    UI_CYAN,
    UI_DARK_GRAY,
    UI_DIVIDER,
    UI_GRAY,
    UI_GREEN,
    UI_ORANGE,
    UI_PANEL_BG,
    UI_RED,
    UI_WHITE,
    UI_YELLOW,
)

# ═══════════════════════════════════════════════════════════════════════════
#  WINDOW LAYOUT
# ═══════════════════════════════════════════════════════════════════════════

WIN_W = 1280
WIN_H = 780
FPS = 60

TITLE_H = 52
CHART_W = 420
CHART_H = 220
ALLOC_H = 200
TAB_H = 46
PANEL_W = WIN_W - CHART_W * 2  # 440
PANEL_X = CHART_W * 2  # 840

CHART1_X = 0
CHART1_Y = TITLE_H
CHART2_X = CHART_W
CHART2_Y = TITLE_H
ALLOC_X = 0
ALLOC_Y = TITLE_H + CHART_H
TAB_X = 0
TAB_Y = ALLOC_Y + ALLOC_H

# ── Colours ──────────────────────────────────────────────────────────────────
C_BG = UI_BG
C_PANEL = UI_PANEL_BG
C_BORDER = UI_BORDER
C_DIV = UI_DIVIDER
C_WHITE = UI_WHITE
C_GRAY = UI_GRAY
C_DK_GRAY = UI_DARK_GRAY
C_YELLOW = UI_YELLOW
C_CYAN = UI_CYAN
C_GREEN = UI_GREEN
C_RED = UI_RED
C_ORANGE = UI_ORANGE
C_HUMAN = HUMAN_COLOR
C_AI = AI_COLOR
C_MARKET = MARKET_COLOR

# Stock / crypto section colours
C_STOCK_HDR = (30, 60, 100)
C_CRYPTO_HDR = (60, 30, 80)


# ═══════════════════════════════════════════════════════════════════════════
#  FONT HELPERS
# ═══════════════════════════════════════════════════════════════════════════

_font_cache: dict = {}


def font(size: int, bold: bool = False) -> pygame.font.Font:
    key = (size, bold)
    if key not in _font_cache:
        for name in ("Consolas", "Courier New", "Lucida Console", "monospace"):
            try:
                f = pygame.font.SysFont(name, size, bold=bold)
                if f:
                    _font_cache[key] = f
                    break
            except Exception:
                pass
        else:
            _font_cache[key] = pygame.font.Font(None, size)
    return _font_cache[key]


def txt(surf, text, size, colour, x, y, align="left", bold=False):
    """Render text, return bottom-y."""
    f = font(size, bold)
    s = f.render(str(text), True, colour)
    r = s.get_rect()
    if align == "center":
        r.centerx, r.top = x, y
    elif align == "right":
        r.right, r.top = x, y
    else:
        r.left, r.top = x, y
    surf.blit(s, r)
    return r.bottom


def hline(surf, y, x1, x2, c=None):
    pygame.draw.line(surf, c or C_DIV, (x1, y), (x2, y), 1)


def vline(surf, x, y1, y2, c=None):
    pygame.draw.line(surf, c or C_DIV, (x, y1), (x, y2), 1)


# ═══════════════════════════════════════════════════════════════════════════
#  SLIDER  (human allocation control)
# ═══════════════════════════════════════════════════════════════════════════


class Slider:
    TRACK_H = 7
    HANDLE_R = 9

    def __init__(self, x, y, width, label, colour, init=0.0):
        self.x = x
        self.y = y
        self.w = width
        self.label = label
        self.colour = colour
        self.value = float(np.clip(init, 0.0, 1.0))
        self.dragging = False

    @property
    def _cx(self):
        return int(self.x + self.value * self.w)

    @property
    def _cy(self):
        return self.y + self.TRACK_H // 2

    def _hit(self, pos):
        r = self.HANDLE_R + 6
        return abs(pos[0] - self._cx) <= r and abs(pos[1] - self._cy) <= r

    def handle_event(self, event) -> bool:
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self._hit(event.pos):
                self.dragging = True
                return True
            # Click anywhere on track
            tx, ty = self.x, self.y
            if tx <= event.pos[0] <= tx + self.w and abs(event.pos[1] - self._cy) <= 14:
                self.dragging = True
                self._update(event.pos[0])
                return True
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            if self.dragging:
                self.dragging = False
                return True
        elif event.type == pygame.MOUSEMOTION and self.dragging:
            self._update(event.pos[0])
            return True
        return False

    def _update(self, mx):
        rel = mx - self.x
        self.value = float(np.clip(rel / self.w, 0.0, 1.0))

    def draw(self, surf, pct_total):
        cx, cy = self._cx, self._cy
        # Track bg
        pygame.draw.rect(
            surf, C_DK_GRAY, (self.x, self.y, self.w, self.TRACK_H), border_radius=4
        )
        # Filled
        if cx > self.x:
            pygame.draw.rect(
                surf,
                self.colour,
                (self.x, self.y, cx - self.x, self.TRACK_H),
                border_radius=4,
            )
        pygame.draw.rect(
            surf, C_BORDER, (self.x, self.y, self.w, self.TRACK_H), 1, border_radius=4
        )
        # Handle
        pygame.draw.circle(surf, C_DK_GRAY, (cx, cy), self.HANDLE_R + 2)
        pygame.draw.circle(
            surf, C_YELLOW if self.dragging else self.colour, (cx, cy), self.HANDLE_R
        )
        pygame.draw.circle(surf, C_WHITE, (cx, cy), self.HANDLE_R, 2)

        # Label left
        txt(surf, self.label, 11, C_GRAY, self.x - 2, self.y - 14)
        # Value right
        pct_str = f"{self.value * 100:.0f}%"
        col = C_YELLOW if self.dragging else C_WHITE
        txt(surf, pct_str, 11, col, self.x + self.w, self.y - 14, align="right")


# ═══════════════════════════════════════════════════════════════════════════
#  CHART DRAWING
# ═══════════════════════════════════════════════════════════════════════════


def draw_price_chart(surf, rect, price_history, ticker, selected):
    """Draw a candlestick-style line chart for the selected asset."""
    x, y, w, h = rect

    # Background
    pygame.draw.rect(surf, C_PANEL, (x, y, w, h))
    hline(surf, y, x, x + w)
    vline(surf, x + w - 1, y, y + h)

    if len(price_history) < 2:
        txt(
            surf,
            "Loading data...",
            12,
            C_GRAY,
            x + w // 2,
            y + h // 2 - 8,
            align="center",
        )
        return

    prices = (
        price_history[:, ALL_TICKERS.index(ticker)]
        if price_history.ndim == 2
        else price_history
    )
    prices = np.array(prices, dtype=np.float64)
    prices = prices[~np.isnan(prices)]
    if len(prices) < 2:
        return

    p_min = prices.min()
    p_max = prices.max()
    p_rng = p_max - p_min
    if p_rng < 1e-6:
        p_rng = 1.0

    pad = 28
    chart_x = x + pad
    chart_w = w - pad - 8
    chart_y = y + 20
    chart_h = h - 36

    # Grid lines (3 horizontal)
    for i in range(4):
        gy = chart_y + int(i * chart_h / 3)
        price_at = p_max - i * p_rng / 3
        pygame.draw.line(surf, C_DK_GRAY, (chart_x, gy), (chart_x + chart_w, gy), 1)
        txt(surf, f"{price_at:,.0f}", 9, C_DK_GRAY, chart_x - 2, gy - 5, align="right")

    # Price line
    n = len(prices)
    colour = tuple(ASSET_COLORS.get(ticker, C_WHITE))

    pts = []
    for i, p in enumerate(prices):
        px = int(chart_x + i / max(n - 1, 1) * chart_w)
        py = int(chart_y + (1.0 - (p - p_min) / p_rng) * chart_h)
        pts.append((px, py))

    if len(pts) >= 2:
        # Fill under the line
        fill_pts = (
            [(chart_x, chart_y + chart_h)]
            + pts
            + [(chart_x + chart_w, chart_y + chart_h)]
        )
        fill_surf = pygame.Surface((w, h), pygame.SRCALPHA)
        fill_colour = (*colour, 35)
        pygame.draw.polygon(
            fill_surf, fill_colour, [(p[0] - x, p[1] - y) for p in fill_pts]
        )
        surf.blit(fill_surf, (x, y))
        pygame.draw.lines(surf, colour, False, pts, 2)

    # Title
    label = ASSET_LABELS.get(ticker, ticker)
    asset_class = "CRYPTO" if ticker in TICKERS_CRYPTO else "STOCK"
    hdr_col = (150, 100, 255) if ticker in TICKERS_CRYPTO else (100, 180, 255)
    txt(surf, f"{label}  [{asset_class}]", 12, hdr_col, x + 6, y + 4, bold=True)

    # Current price
    if len(prices):
        pct = (prices[-1] - prices[0]) / (prices[0] + 1e-10) * 100
        pct_col = C_GREEN if pct >= 0 else C_RED
        sign = "+" if pct >= 0 else ""
        txt(
            surf,
            f"${prices[-1]:,.2f}  {sign}{pct:.1f}%",
            11,
            pct_col,
            x + w - 6,
            y + 4,
            align="right",
        )


def draw_equity_curve(surf, rect, human_hist, ai_hist, market_hist):
    """Equity curve: Human (green) vs AI (blue) vs Market benchmark (gray)."""
    x, y, w, h = rect

    pygame.draw.rect(surf, C_PANEL, (x, y, w, h))
    hline(surf, y, x, x + w)
    vline(surf, x, y, y + h)

    txt(surf, "EQUITY CURVE", 12, C_YELLOW, x + 6, y + 4, bold=True)

    pad = 36
    cx, cy_top = x + pad, y + 22
    cw, ch = w - pad - 6, h - 32

    # Combine all histories to find range
    all_vals = []
    for hist in [human_hist, ai_hist, market_hist]:
        if hist:
            all_vals.extend(hist)
    if len(all_vals) < 2:
        txt(
            surf,
            "Waiting for data...",
            11,
            C_GRAY,
            x + w // 2,
            y + h // 2,
            align="center",
        )
        return

    v_min = min(all_vals) * 0.995
    v_max = max(all_vals) * 1.005
    v_rng = max(v_max - v_min, 1.0)

    # Grid
    for i in range(4):
        gy = cy_top + int(i * ch / 3)
        val_at = INITIAL_BALANCE + (v_max - INITIAL_BALANCE) - i * v_rng / 3
        pygame.draw.line(surf, C_DK_GRAY, (cx, gy), (cx + cw, gy), 1)
        txt(surf, f"${val_at / 1000:.0f}k", 9, C_DK_GRAY, cx - 2, gy - 5, align="right")

    # Baseline (initial balance)
    base_y = cy_top + int((1.0 - (INITIAL_BALANCE - v_min) / v_rng) * ch)
    pygame.draw.line(surf, C_GRAY, (cx, base_y), (cx + cw, base_y), 1)

    def _draw_line(hist, colour, width=2):
        if len(hist) < 2:
            return
        n = len(hist)
        pts = []
        for i, v in enumerate(hist):
            px = int(cx + i / max(n - 1, 1) * cw)
            py = int(cy_top + (1.0 - (v - v_min) / v_rng) * ch)
            pts.append((px, py))
        pygame.draw.lines(surf, colour, False, pts, width)

    _draw_line(market_hist, C_MARKET, 1)
    _draw_line(ai_hist, C_AI, 2)
    _draw_line(human_hist, C_HUMAN, 2)

    # Legend
    items = [("You", C_HUMAN), ("AI", C_AI), ("Mkt", C_MARKET)]
    lx = x + w - 6
    for label, col in reversed(items):
        txt(surf, label, 10, col, lx, y + 4, align="right")
        lx -= font(10).size(label)[0] + 24


def draw_allocation_bars(surf, rect, human_weights, ai_weights):
    """Side-by-side allocation bars: Human (green) vs AI (blue) for each asset."""
    x, y, w, h = rect

    pygame.draw.rect(surf, (12, 14, 26), (x, y, w, h))
    hline(surf, y, x, x + w)

    title_x = x + 8
    txt(surf, "PORTFOLIO ALLOCATION", 12, C_YELLOW, title_x, y + 5, bold=True)
    txt(surf, "Green = You   Blue = AI", 10, C_GRAY, x + w - 8, y + 5, align="right")

    # Section headers: Stocks | Crypto
    n_s = len(TICKERS_STOCKS)
    n_c = len(TICKERS_CRYPTO)

    col_w = (w - 10) // N_ASSETS
    bar_area_y = y + 24
    bar_area_h = h - 40
    max_bar_h = bar_area_h - 24  # leave room for label

    for i, ticker in enumerate(ALL_TICKERS):
        bx = x + 5 + i * col_w
        colour = tuple(ASSET_COLORS.get(ticker, C_WHITE))

        # Section header line
        if i == 0:
            pygame.draw.rect(
                surf,
                (*C_STOCK_HDR, 120),
                (bx, bar_area_y, col_w * n_s - 2, 14),
                border_radius=2,
            )
            txt(
                surf,
                "STOCKS",
                9,
                (100, 180, 255),
                bx + col_w * n_s // 2,
                bar_area_y + 1,
                align="center",
            )
        if i == n_s:
            pygame.draw.rect(
                surf,
                (*C_CRYPTO_HDR, 120),
                (bx, bar_area_y, col_w * n_c - 2, 14),
                border_radius=2,
            )
            txt(
                surf,
                "CRYPTO",
                9,
                (180, 120, 255),
                bx + col_w * n_c // 2,
                bar_area_y + 1,
                align="center",
            )

        bar_top = bar_area_y + 16
        bar_bottom = bar_top + max_bar_h
        bar_w = max(1, col_w // 2 - 3)

        hw = float(human_weights[i]) if i < len(human_weights) else 0.0
        aw = float(ai_weights[i]) if i < len(ai_weights) else 0.0

        hw = np.clip(hw, 0.0, 1.0)
        aw = np.clip(aw, 0.0, 1.0)

        # Human bar (left of pair)
        human_h = int(hw * max_bar_h)
        if human_h > 0:
            pygame.draw.rect(
                surf,
                C_HUMAN,
                (bx + 1, bar_bottom - human_h, bar_w, human_h),
                border_radius=2,
            )

        # AI bar (right of pair)
        ai_h = int(aw * max_bar_h)
        if ai_h > 0:
            pygame.draw.rect(
                surf,
                C_AI,
                (bx + bar_w + 2, bar_bottom - ai_h, bar_w, ai_h),
                border_radius=2,
            )

        # Empty outlines
        pygame.draw.rect(
            surf, C_DK_GRAY, (bx + 1, bar_top, bar_w, max_bar_h), 1, border_radius=2
        )
        pygame.draw.rect(
            surf,
            C_DK_GRAY,
            (bx + bar_w + 2, bar_top, bar_w, max_bar_h),
            1,
            border_radius=2,
        )

        # Ticker label below bars
        short = ticker.replace("-USD", "")
        label_y = bar_bottom + 2
        txt(surf, short, 9, colour, bx + col_w // 2, label_y, align="center")

        # Percentage labels
        if hw > 0.02:
            txt(
                surf,
                f"{hw:.0%}",
                9,
                C_HUMAN,
                bx + bar_w // 2,
                bar_bottom - human_h - 11,
                align="center",
            )
        if aw > 0.02:
            txt(
                surf,
                f"{aw:.0%}",
                9,
                C_AI,
                bx + bar_w + 2 + bar_w // 2,
                bar_bottom - ai_h - 11,
                align="center",
            )


# ═══════════════════════════════════════════════════════════════════════════
#  TITLE BAR
# ═══════════════════════════════════════════════════════════════════════════


def draw_title_bar(surf, date, mode, human_val, ai_val, paused, step, total_steps):
    pygame.draw.rect(surf, (14, 16, 32), (0, 0, WIN_W, TITLE_H))
    hline(surf, TITLE_H - 1, 0, WIN_W)

    txt(
        surf,
        "STOCK & CRYPTO INVESTMENT SIMULATOR",
        17,
        C_YELLOW,
        WIN_W // 2,
        8,
        align="center",
        bold=True,
    )

    # Date + progress
    progress = step / max(total_steps, 1)
    txt(
        surf,
        f"Date: {date}  |  Day {step}/{total_steps}  ({progress:.0%})",
        11,
        C_GRAY,
        10,
        32,
    )

    # Mode badge
    mode_col = C_CYAN if mode == "demo" else C_GREEN
    txt(surf, f"MODE: {mode.upper()}", 11, mode_col, WIN_W // 2, 32, align="center")

    # Portfolio values
    h_pct = (human_val - INITIAL_BALANCE) / INITIAL_BALANCE * 100
    a_pct = (ai_val - INITIAL_BALANCE) / INITIAL_BALANCE * 100
    h_col = C_GREEN if h_pct >= 0 else C_RED
    a_col = C_GREEN if a_pct >= 0 else C_RED

    rx = WIN_W - 8
    txt(surf, f"AI: ${ai_val:,.0f}  ({a_pct:+.1f}%)", 11, a_col, rx, 32, align="right")
    txt(
        surf,
        f"You: ${human_val:,.0f}  ({h_pct:+.1f}%)",
        11,
        h_col,
        rx,
        18,
        align="right",
    )

    if paused:
        txt(surf, "PAUSED", 11, C_ORANGE, WIN_W // 2 + 80, 32)


# ═══════════════════════════════════════════════════════════════════════════
#  CONTROL PANEL (right side)
# ═══════════════════════════════════════════════════════════════════════════


class ControlPanel:
    def __init__(self, x, y, w, h, mode):
        self.x = x
        self.y = y
        self.w = w
        self.h = h
        self.mode = mode

        # Build sliders for human allocation (play mode only)
        self.sliders: list[Slider] = []
        slider_w = w - 80
        slider_x = x + 70
        slider_y_start = y + 180

        for i, ticker in enumerate(ALL_TICKERS):
            colour = tuple(ASSET_COLORS.get(ticker, C_WHITE))
            short = ticker.replace("-USD", "")
            init = 0.05  # start with 5% each
            sl = Slider(
                x=slider_x,
                y=slider_y_start + i * 36,
                width=slider_w,
                label=short,
                colour=colour,
                init=init,
            )
            self.sliders.append(sl)

        # Next Day button
        self.btn_rect = pygame.Rect(x + 20, y + h - 110, w - 40, 44)
        self.btn_hovered = False

        # Auto-play toggle
        self.auto_rect = pygame.Rect(x + 20, y + h - 58, w - 40, 34)
        self.auto_play = False

        # Speed slider for auto-play
        self.speed = 0.5  # 0=slow, 1=fast
        self.speed_slider = Slider(
            x=x + 70,
            y=y + h - 20,
            width=slider_w,
            label="Speed",
            colour=C_GRAY,
            init=0.5,
        )

    def handle_event(self, event) -> str | None:
        """Returns 'next_day', 'toggle_auto', or None."""
        if self.mode == "play":
            for sl in self.sliders:
                if sl.handle_event(event):
                    return None
            self.speed_slider.handle_event(event)

        if event.type == pygame.MOUSEMOTION:
            self.btn_hovered = self.btn_rect.collidepoint(event.pos)

        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.btn_rect.collidepoint(event.pos):
                return "next_day"
            if self.auto_rect.collidepoint(event.pos):
                self.auto_play = not self.auto_play
                return "toggle_auto"

        return None

    def get_human_action(self) -> np.ndarray:
        """Convert slider values to a normalised action array in [-1, 1]."""
        if self.mode == "demo":
            return np.zeros(ACT_DIM, dtype=np.float32)

        raw = np.array([sl.value for sl in self.sliders], dtype=np.float32)
        # Convert allocation targets to action signals
        # Positive = buy pressure, negative = sell pressure
        total = raw.sum()
        if total > 1.0:
            raw = raw / total  # normalise so sum <= 1

        # Map [0, 1] allocation fraction → action in [-1, 1]
        # Simple: action = 2 * alloc - 1 clamped
        action = (raw * 2.0 - 0.5).clip(-1.0, 1.0)
        return action.astype(np.float32)

    def get_auto_delay_ms(self) -> float:
        """Delay between auto-play steps in ms."""
        speed = self.speed_slider.value
        # Exponential: 0 → 1000ms, 0.5 → ~100ms, 1.0 → 5ms
        return float(np.exp(np.log(1000) * (1 - speed) + np.log(5) * speed))

    def draw(self, surf, human_weights, ai_weights, human_metrics, ai_metrics):
        px, py, pw, ph = self.x, self.y, self.w, self.h

        pygame.draw.rect(surf, C_PANEL, (px, py, pw, ph))
        vline(surf, px, py, py + ph)

        y = py + 8

        # ── Title ─────────────────────────────────────────────────────────
        y = (
            txt(
                surf,
                "CONTROL PANEL",
                14,
                C_YELLOW,
                px + pw // 2,
                y,
                align="center",
                bold=True,
            )
            + 4
        )
        hline(surf, y, px + 8, px + pw - 8)
        y += 8

        # ── Performance comparison ────────────────────────────────────────
        def _metric_row(label, h_val, a_val, fmt=".2f", y=0):
            txt(surf, label, 10, C_GRAY, px + 8, y)
            hv = format(h_val, fmt) if isinstance(h_val, float) else str(h_val)
            av = format(a_val, fmt) if isinstance(a_val, float) else str(a_val)
            hc = C_HUMAN
            ac = C_AI
            txt(surf, hv, 10, hc, px + pw // 2 - 4, y, align="right")
            txt(surf, av, 10, ac, px + pw - 8, y, align="right")
            return y + 16

        txt(surf, "Metric", 10, C_DK_GRAY, px + 8, y, bold=True)
        txt(surf, "You", 10, C_HUMAN, px + pw // 2 - 4, y, align="right", bold=True)
        txt(surf, "AI", 10, C_AI, px + pw - 8, y, align="right", bold=True)
        y += 16
        hline(surf, y, px + 8, px + pw - 8)
        y += 4

        hr = human_metrics
        ar = ai_metrics

        y = _metric_row(
            "Total Return",
            hr.get("total_return", 0.0),
            ar.get("total_return", 0.0),
            ".2%",
            y,
        )
        y = _metric_row(
            "Sharpe Ratio",
            hr.get("sharpe_ratio", 0.0),
            ar.get("sharpe_ratio", 0.0),
            ".3f",
            y,
        )
        y = _metric_row(
            "Max Drawdown",
            hr.get("max_drawdown", 0.0),
            ar.get("max_drawdown", 0.0),
            ".2%",
            y,
        )
        y = _metric_row(
            "Win Rate", hr.get("win_rate", 0.0), ar.get("win_rate", 0.0), ".1%", y
        )
        y = _metric_row(
            "Volatility", hr.get("volatility", 0.0), ar.get("volatility", 0.0), ".2%", y
        )

        hline(surf, y + 2, px + 8, px + pw - 8)
        y += 10

        # ── Who's winning badge ────────────────────────────────────────────
        h_ret = hr.get("total_return", 0.0)
        a_ret = ar.get("total_return", 0.0)
        if h_ret > a_ret:
            badge_text = "YOU ARE WINNING!"
            badge_col = C_HUMAN
        elif a_ret > h_ret:
            badge_text = "AI IS WINNING!"
            badge_col = C_AI
        else:
            badge_text = "TIED"
            badge_col = C_GRAY
        badge_rect = pygame.Rect(px + 12, y, pw - 24, 22)
        pygame.draw.rect(
            surf, tuple(max(0, c - 20) for c in badge_col), badge_rect, border_radius=5
        )
        pygame.draw.rect(surf, badge_col, badge_rect, 1, border_radius=5)
        txt(
            surf,
            badge_text,
            11,
            badge_col,
            px + pw // 2,
            y + 4,
            align="center",
            bold=True,
        )
        y += 30

        # ── Sliders (play mode) ───────────────────────────────────────────
        if self.mode == "play":
            hline(surf, y, px + 8, px + pw - 8)
            y += 6
            txt(surf, "YOUR ALLOCATION (drag to set):", 10, C_GRAY, px + 8, y)
            y += 14

            # Stocks header
            txt(surf, "── STOCKS ──────────────────", 9, (100, 180, 255), px + 8, y)
            y += 12
            for i in range(len(TICKERS_STOCKS)):
                self.sliders[i].y = y
                self.sliders[i].x = px + 70
                self.sliders[i].w = pw - 80
                self.sliders[i].draw(surf, 0)
                y += 30

            # Crypto header
            txt(surf, "── CRYPTO ───────────────────", 9, (180, 120, 255), px + 8, y)
            y += 12
            for i in range(len(TICKERS_STOCKS), N_ASSETS):
                self.sliders[i].y = y
                self.sliders[i].x = px + 70
                self.sliders[i].w = pw - 80
                self.sliders[i].draw(surf, 0)
                y += 30

            # Total allocation
            total_alloc = sum(sl.value for sl in self.sliders)
            tot_col = C_RED if total_alloc > 1.0 else C_GREEN
            txt(
                surf,
                f"Total: {total_alloc:.0%}  (Cash: {max(0, 1 - total_alloc):.0%})",
                10,
                tot_col,
                px + 8,
                y,
            )
            y += 18

        else:
            # Demo mode: show AI weights as bars
            hline(surf, y, px + 8, px + pw - 8)
            y += 6
            txt(surf, "AI ALLOCATION:", 10, C_CYAN, px + 8, y, bold=True)
            y += 16
            for i, ticker in enumerate(ALL_TICKERS):
                short = ticker.replace("-USD", "")
                colour = tuple(ASSET_COLORS.get(ticker, C_WHITE))
                w_val = float(ai_weights[i]) if i < len(ai_weights) else 0.0
                bar_w = int(w_val * (pw - 70))
                bar_rect = (px + 60, y, max(bar_w, 0), 13)
                if bar_w > 0:
                    pygame.draw.rect(surf, colour, bar_rect, border_radius=2)
                pygame.draw.rect(
                    surf, C_DK_GRAY, (px + 60, y, pw - 70, 13), 1, border_radius=2
                )
                txt(surf, short, 9, colour, px + 8, y)
                txt(surf, f"{w_val:.0%}", 9, colour, px + pw - 8, y, align="right")
                y += 17
                if i == len(TICKERS_STOCKS) - 1:
                    y += 4

        # ── Buttons ───────────────────────────────────────────────────────
        # Next Day button
        btn_col = (60, 180, 60) if self.btn_hovered else (40, 120, 40)
        pygame.draw.rect(surf, btn_col, self.btn_rect, border_radius=8)
        pygame.draw.rect(surf, C_GREEN, self.btn_rect, 2, border_radius=8)
        txt(
            surf,
            "NEXT DAY  ▶",
            14,
            C_WHITE,
            self.btn_rect.centerx,
            self.btn_rect.centery - 9,
            align="center",
            bold=True,
        )

        # Auto-play toggle
        auto_col = (60, 60, 160) if self.auto_play else (40, 40, 90)
        pygame.draw.rect(surf, auto_col, self.auto_rect, border_radius=6)
        auto_border = C_AI if self.auto_play else C_DK_GRAY
        pygame.draw.rect(surf, auto_border, self.auto_rect, 1, border_radius=6)
        auto_label = "AUTO ⏩ ON" if self.auto_play else "AUTO ⏩ OFF"
        txt(
            surf,
            auto_label,
            12,
            C_WHITE,
            self.auto_rect.centerx,
            self.auto_rect.centery - 7,
            align="center",
        )

        # Speed slider
        self.speed_slider.x = px + 70
        self.speed_slider.y = self.auto_rect.bottom + 10
        self.speed_slider.w = pw - 80
        txt(surf, "Speed:", 10, C_GRAY, px + 8, self.speed_slider.y - 12)
        self.speed_slider.draw(surf, 0)

        # Controls help
        help_y = self.speed_slider.y + 24
        txt(
            surf,
            "SPACE=Pause  R=Reset  Q=Quit",
            9,
            C_DK_GRAY,
            px + pw // 2,
            help_y,
            align="center",
        )


# ═══════════════════════════════════════════════════════════════════════════
#  ASSET TABS
# ═══════════════════════════════════════════════════════════════════════════


def draw_asset_tabs(surf, rect, selected_idx):
    x, y, w, h = rect
    pygame.draw.rect(surf, (10, 12, 24), (x, y, w, h))
    hline(surf, y, x, x + w)

    tab_w = w // N_ASSETS
    for i, ticker in enumerate(ALL_TICKERS):
        tx = x + i * tab_w
        colour = tuple(ASSET_COLORS.get(ticker, C_WHITE))
        short = ticker.replace("-USD", "")

        is_crypto = ticker in TICKERS_CRYPTO
        is_sel = i == selected_idx

        bg = (*colour, 60) if is_sel else (0, 0, 0, 0)
        tab_rect = pygame.Rect(tx + 1, y + 2, tab_w - 2, h - 4)

        if is_sel:
            pygame.draw.rect(
                surf,
                tuple(max(0, c - 30) for c in colour) + (80,),
                tab_rect,
                border_radius=4,
            )
            pygame.draw.rect(surf, colour, tab_rect, 1, border_radius=4)

        label_col = colour if is_sel else C_DK_GRAY
        txt(
            surf,
            short,
            11,
            label_col,
            tx + tab_w // 2,
            y + 6,
            align="center",
            bold=is_sel,
        )

        if is_crypto:
            txt(
                surf,
                "C",
                8,
                (180, 120, 255) if is_sel else C_DK_GRAY,
                tx + tab_w // 2,
                y + 20,
                align="center",
            )
        else:
            txt(
                surf,
                "S",
                8,
                (100, 180, 255) if is_sel else C_DK_GRAY,
                tx + tab_w // 2,
                y + 20,
                align="center",
            )

    return [pygame.Rect(x + i * tab_w, y, tab_w, h) for i in range(N_ASSETS)]


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN SIMULATION
# ═══════════════════════════════════════════════════════════════════════════


def main():
    mode = "demo"
    if len(sys.argv) > 1 and sys.argv[1].lower() in ("demo", "play"):
        mode = sys.argv[1].lower()

    # ── pygame init ──────────────────────────────────────────────────────
    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("Stock & Crypto Investment Simulator  |  PPO + LSTM")
    clock = pygame.time.Clock()

    # ── Load data ────────────────────────────────────────────────────────
    print("[Simulation] Loading datasets …")
    try:
        from data.preprocessor import load_datasets

        train_arr, test_arr, train_prices, test_prices, train_dates, test_dates = (
            load_datasets()
        )
    except FileNotFoundError:
        print("[Simulation] Data not found. Run: python main.py data")
        from data.preprocessor import prepare_datasets

        train_arr, test_arr, train_prices, test_prices, train_dates, test_dates = (
            prepare_datasets()
        )

    print(
        f"[Simulation] Test set: {len(test_dates)} days  ({test_dates[0]} → {test_dates[-1]})"
    )

    # ── Environments (human and AI run on identical test data) ────────────
    from env.trading_env import TradingEnv

    human_env = TradingEnv(test_arr, test_prices, test_dates, mode="test")
    ai_env = TradingEnv(test_arr, test_prices, test_dates, mode="test")

    human_obs, human_info = human_env.reset(seed=42)
    ai_obs, ai_info = ai_env.reset(seed=42)

    # ── AI agent ─────────────────────────────────────────────────────────
    from agent.ppo_agent import PPOAgent

    agent = PPOAgent()
    loaded = agent.load(MODEL_PATH)
    if not loaded:
        print("[Simulation] WARNING: No trained model found. AI will act randomly.")
        print(f"             Run 'python main.py train' to train the agent.")

    # ── Control panel ─────────────────────────────────────────────────────
    panel = ControlPanel(
        x=PANEL_X,
        y=TITLE_H,
        w=PANEL_W,
        h=WIN_H - TITLE_H,
        mode=mode,
    )

    # ── State ────────────────────────────────────────────────────────────
    selected_asset = 0  # index in ALL_TICKERS for price chart
    paused = False
    done = False

    price_history_window = 60  # days shown in price chart

    human_value_history = [INITIAL_BALANCE]
    ai_value_history = [INITIAL_BALANCE]
    market_value_history = [INITIAL_BALANCE]  # buy-and-hold equal weight

    human_weights = np.ones(N_ASSETS, dtype=np.float32) / (N_ASSETS + 1)
    ai_weights = np.ones(N_ASSETS, dtype=np.float32) / (N_ASSETS + 1)

    step = 0
    total_steps = len(test_dates) - 20  # approximate episode length

    # For market benchmark: equal-weight buy-and-hold
    initial_prices = human_env.raw_prices[human_env.current_step].copy()
    market_shares = INITIAL_BALANCE / (N_ASSETS * initial_prices + 1e-10)

    # Metrics (updated each step)
    from utils.metrics import compute_all

    human_metrics: dict = {}
    ai_metrics: dict = {}

    # Auto-play timing
    last_auto_step = time.time()

    # Tab rects for click detection
    tab_rects = []

    print(f"[Simulation] Running in '{mode}' mode. Close window to quit.")

    # ══════════════════════════════════════════════════════════════════════
    running = True
    while running:
        # ── Events ───────────────────────────────────────────────────────
        advance = False

        for event in pygame.event.get():
            result = panel.handle_event(event)
            if result == "next_day":
                advance = True
            elif result == "toggle_auto":
                pass  # handled via panel.auto_play

            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                k = event.key
                if k in (pygame.K_q, pygame.K_ESCAPE):
                    running = False
                elif k == pygame.K_SPACE:
                    paused = not paused
                elif k == pygame.K_r:
                    # Reset
                    human_obs, human_info = human_env.reset(seed=42)
                    ai_obs, ai_info = ai_env.reset(seed=42)
                    human_value_history = [INITIAL_BALANCE]
                    ai_value_history = [INITIAL_BALANCE]
                    market_value_history = [INITIAL_BALANCE]
                    step = 0
                    done = False
                    initial_prices = human_env.raw_prices[human_env.current_step].copy()
                    market_shares = INITIAL_BALANCE / (
                        N_ASSETS * initial_prices + 1e-10
                    )
                elif k == pygame.K_RIGHT:
                    advance = True
                elif pygame.K_0 <= k <= pygame.K_9:
                    idx = k - pygame.K_0
                    if idx < N_ASSETS:
                        selected_asset = idx

            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                for i, tr in enumerate(tab_rects):
                    if tr.collidepoint(event.pos):
                        selected_asset = i
                        break

        # ── Auto-play ────────────────────────────────────────────────────
        if panel.auto_play and not paused and not done:
            delay = panel.get_auto_delay_ms() / 1000.0
            if time.time() - last_auto_step >= delay:
                advance = True
                last_auto_step = time.time()

        # ── Step environments ─────────────────────────────────────────────
        if advance and not paused and not done:
            # Human action
            if mode == "play":
                human_action = panel.get_human_action()
            else:
                # In demo mode, human = AI as well (just watch AI)
                human_action, _, _ = agent.get_action(human_obs, deterministic=True)

            # AI action
            ai_action, _, _ = agent.get_action(ai_obs, deterministic=True)

            # Step
            human_obs, _, h_term, h_trunc, human_info = human_env.step(human_action)
            ai_obs, _, a_term, a_trunc, ai_info = ai_env.step(ai_action)

            done = (h_term or h_trunc) and (a_term or a_trunc)

            h_val = human_info.get("portfolio_value", INITIAL_BALANCE)
            a_val = ai_info.get("portfolio_value", INITIAL_BALANCE)
            human_value_history.append(h_val)
            ai_value_history.append(a_val)

            # Market benchmark (equal-weight buy-and-hold)
            cur_prices = human_env.raw_prices[human_env.current_step - 1]
            market_val = float(np.dot(market_shares, cur_prices))
            market_value_history.append(market_val)

            human_weights = human_info.get("weights", human_weights)[:N_ASSETS]
            ai_weights = ai_info.get("weights", ai_weights)[:N_ASSETS]

            step += 1

            # Update metrics every 5 steps (expensive)
            if step % 5 == 0 and len(human_value_history) > 2:
                human_metrics = compute_all(np.array(human_value_history))
                ai_metrics = compute_all(np.array(ai_value_history))

            last_auto_step = time.time()

        # ── Draw ─────────────────────────────────────────────────────────
        screen.fill(C_BG)

        # Title bar
        cur_date = human_info.get("date", test_dates[0] if test_dates else "?")
        h_val_now = human_value_history[-1]
        a_val_now = ai_value_history[-1]
        draw_title_bar(
            screen, cur_date, mode, h_val_now, a_val_now, paused, step, total_steps
        )

        # Price chart (left top)
        ph = human_env.get_price_history(price_history_window)
        draw_price_chart(
            screen,
            (CHART1_X, CHART1_Y, CHART_W, CHART_H),
            ph,
            ALL_TICKERS[selected_asset],
            ALL_TICKERS[selected_asset],
        )

        # Equity curve (right top)
        draw_equity_curve(
            screen,
            (CHART2_X, CHART2_Y, CHART_W, CHART_H),
            human_value_history,
            ai_value_history,
            market_value_history,
        )

        # Allocation bars
        draw_allocation_bars(
            screen,
            (ALLOC_X, ALLOC_Y, CHART_W * 2, ALLOC_H),
            human_weights,
            ai_weights,
        )

        # Asset tabs
        tab_rects = draw_asset_tabs(
            screen,
            (TAB_X, TAB_Y, CHART_W * 2, TAB_H),
            selected_asset,
        )

        # Control panel
        panel.draw(screen, human_weights, ai_weights, human_metrics, ai_metrics)

        # Done overlay
        if done:
            ov = pygame.Surface((WIN_W, WIN_H), pygame.SRCALPHA)
            ov.fill((0, 0, 0, 140))
            screen.blit(ov, (0, 0))

            txt(
                screen,
                "EPISODE COMPLETE",
                28,
                C_YELLOW,
                WIN_W // 2,
                WIN_H // 2 - 60,
                align="center",
                bold=True,
            )

            h_ret = (h_val_now - INITIAL_BALANCE) / INITIAL_BALANCE * 100
            a_ret = (a_val_now - INITIAL_BALANCE) / INITIAL_BALANCE * 100

            h_col = C_GREEN if h_ret >= 0 else C_RED
            a_col = C_GREEN if a_ret >= 0 else C_RED

            txt(
                screen,
                f"Your return : {h_ret:+.2f}%  (${h_val_now:,.0f})",
                18,
                h_col,
                WIN_W // 2,
                WIN_H // 2 - 20,
                align="center",
            )
            txt(
                screen,
                f"AI return   : {a_ret:+.2f}%  (${a_val_now:,.0f})",
                18,
                a_col,
                WIN_W // 2,
                WIN_H // 2 + 10,
                align="center",
            )

            winner = (
                "YOU WIN!"
                if h_ret > a_ret
                else ("AI WINS!" if a_ret > h_ret else "TIE!")
            )
            w_col = C_HUMAN if h_ret > a_ret else (C_AI if a_ret > h_ret else C_GRAY)
            txt(
                screen,
                winner,
                32,
                w_col,
                WIN_W // 2,
                WIN_H // 2 + 50,
                align="center",
                bold=True,
            )
            txt(
                screen,
                "Press R to play again  |  Q to quit",
                13,
                C_GRAY,
                WIN_W // 2,
                WIN_H // 2 + 96,
                align="center",
            )

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()
    print(f"\n[Simulation] Session ended.")
    print(f"  Your final value : ${human_value_history[-1]:,.2f}")
    print(f"  AI final value   : ${ai_value_history[-1]:,.2f}")
    sys.exit(0)


if __name__ == "__main__":
    main()
