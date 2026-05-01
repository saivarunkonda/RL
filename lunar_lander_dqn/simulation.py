"""
simulation.py - Pygame visual simulation for the Lunar Lander DQN agent.

Renders the gymnasium LunarLander-v3 environment using rgb_array mode and
displays it alongside a live stats dashboard (with a draggable speed slider)
in a single pygame window.

Usage:
    python simulation.py demo    # Load the best checkpoint and watch the agent
    python simulation.py train   # Train from scratch with live rendering

Controls:
    SPACE           - Pause / Resume
    DRAG SLIDER     - Control simulation speed
    R               - Restart Episode
    Q / Escape      - Quit
"""

import os
import sys
import time

import numpy as np
import pygame
import torch

try:
    import gymnasium as gym
except ImportError:
    print("[ERROR] 'gymnasium' not installed. Run: pip install 'gymnasium[box2d]'")
    sys.exit(1)

try:
    from agent import DQNAgent
    from model import DQNetwork
except ImportError as e:
    print(f"[ERROR] Could not import agent/model: {e}")
    sys.exit(1)


# ═══════════════════════════════════════════════════════════════════════════
#  LAYOUT CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════

SIM_W = 600  # lander render panel width
SIM_H = 600  # lander render panel height
PANEL_W = 390  # stats dashboard width
WIN_W = SIM_W + PANEL_W
WIN_H = SIM_H
FPS = 60

STATE_SIZE = 8
ACTION_SIZE = 4
MODEL_PATH = os.path.join(os.path.dirname(__file__), "lunar_lander_dqn.pth")
BEST_MODEL_PATH = os.path.join(
    os.path.dirname(__file__), "lunar_lander_dqn_best.pth"
)

# Speed levels: milliseconds to wait between simulation steps (slowest → fastest)
SPEED_LEVELS = [400, 200, 100, 50, 20, 8, 2]
DEFAULT_SPEED_IDX = 3

# ── Colour palette ────────────────────────────────────────────────────────
C_BG = (12, 12, 22)
C_PANEL_BG = (16, 16, 30)
C_BORDER = (42, 42, 78)
C_DIVIDER = (48, 48, 85)
C_WHITE = (228, 228, 255)
C_GRAY = (118, 118, 158)
C_DARK_GRAY = (55, 55, 88)
C_YELLOW = (255, 210, 0)
C_CYAN = (0, 210, 255)
C_GREEN = (48, 220, 90)
C_RED = (220, 62, 62)
C_ORANGE = (255, 148, 38)
C_BLUE = (58, 118, 255)
C_PURPLE = (158, 78, 255)

# Status → colour
STATUS_COLOURS = {
    "Flying": C_CYAN,
    "On Pad": C_YELLOW,
    "Landed!": C_GREEN,
    "Crashed!": C_RED,
    "Episode Over": C_ORANGE,
    "Paused": C_GRAY,
}


# ═══════════════════════════════════════════════════════════════════════════
#  SLIDER  (draggable speed control)
# ═══════════════════════════════════════════════════════════════════════════


class Slider:
    """
    A horizontal draggable slider that maps to an integer index
    in [0 .. num_steps-1].

    Args:
        x, y       : top-left origin of the slider track
        width      : pixel width of the track
        height     : pixel height of the track
        num_steps  : total number of discrete positions
        init_idx   : starting index
    """

    TRACK_H = 8
    HANDLE_R = 10  # handle circle radius
    LABEL_PAD = 6  # gap above track for label text

    def __init__(self, x, y, width, num_steps, init_idx=0):
        self.x = x
        self.y = y
        self.width = width
        self.num_steps = num_steps
        self.idx = max(0, min(init_idx, num_steps - 1))
        self.dragging = False

        # Full bounding rect (used for hit-testing)
        self._track_rect = pygame.Rect(x, y, width, self.TRACK_H)

    # ── Computed geometry ─────────────────────────────────────────────────

    @property
    def _step_px(self):
        """Pixels between each discrete stop."""
        return self.width / max(self.num_steps - 1, 1)

    @property
    def handle_cx(self):
        """Centre-x of the handle in screen coordinates."""
        return int(self.x + self.idx * self._step_px)

    @property
    def handle_cy(self):
        """Centre-y of the handle in screen coordinates."""
        return self.y + self.TRACK_H // 2

    def _handle_rect(self):
        r = self.HANDLE_R
        return pygame.Rect(
            self.handle_cx - r,
            self.handle_cy - r,
            r * 2,
            r * 2,
        )

    def _hit_rect(self):
        """Generous hit area around the handle."""
        r = self.HANDLE_R + 6
        return pygame.Rect(
            self.handle_cx - r,
            self.handle_cy - r,
            r * 2,
            r * 2,
        )

    # ── Event handling ────────────────────────────────────────────────────

    def handle_event(self, event):
        """
        Call this from the main event loop.
        Returns True if the slider consumed the event.
        """
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self._hit_rect().collidepoint(event.pos):
                self.dragging = True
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

    def _update_from_mouse(self, mouse_x):
        """Snap the index to whichever discrete stop is closest to mouse_x."""
        rel = mouse_x - self.x
        rel = max(0, min(rel, self.width))
        raw = rel / self._step_px
        self.idx = max(0, min(round(raw), self.num_steps - 1))

    # ── Drawing ───────────────────────────────────────────────────────────

    def draw(self, surf, font_small, speed_labels=None):
        """
        Render the slider onto *surf*.

        Args:
            surf         : pygame Surface
            font_small   : pygame Font for tick labels
            speed_labels : optional list[str] of length num_steps
        """
        cx = self.handle_cx
        cy = self.handle_cy
        tx = self.x
        ty = self.y

        # ── Filled track (left of handle = active, right = inactive)
        pygame.draw.rect(
            surf, C_DARK_GRAY, (tx, ty, self.width, self.TRACK_H), border_radius=4
        )
        pygame.draw.rect(surf, C_CYAN, (tx, ty, cx - tx, self.TRACK_H), border_radius=4)
        pygame.draw.rect(
            surf, C_BORDER, (tx, ty, self.width, self.TRACK_H), 1, border_radius=4
        )

        # ── Tick marks for each step
        for i in range(self.num_steps):
            tick_x = int(tx + i * self._step_px)
            colour = C_CYAN if i <= self.idx else C_DARK_GRAY
            pygame.draw.line(
                surf, colour, (tick_x, ty - 3), (tick_x, ty + self.TRACK_H + 3), 1
            )

        # ── Handle (glowing circle)
        is_drag = self.dragging
        glow_col = C_YELLOW if is_drag else C_WHITE
        core_col = C_CYAN if is_drag else C_CYAN

        # outer glow ring
        pygame.draw.circle(
            surf, (*glow_col, 80) if False else glow_col, (cx, cy), self.HANDLE_R + 3, 2
        )
        # filled core
        pygame.draw.circle(surf, core_col, (cx, cy), self.HANDLE_R)
        pygame.draw.circle(surf, C_WHITE, (cx, cy), self.HANDLE_R, 2)

        # ── Speed label below the slider
        if speed_labels and 0 <= self.idx < len(speed_labels):
            label = speed_labels[self.idx]
            lbl_surf = font_small.render(label, True, C_YELLOW)
            lbl_rect = lbl_surf.get_rect(centerx=cx, top=ty + self.TRACK_H + 8)
            surf.blit(lbl_surf, lbl_rect)


# ═══════════════════════════════════════════════════════════════════════════
#  FONT HELPER
# ═══════════════════════════════════════════════════════════════════════════


def make_font(size, bold=False):
    for name in ("Consolas", "Courier New", "Lucida Console", "monospace"):
        try:
            f = pygame.font.SysFont(name, size, bold=bold)
            if f:
                return f
        except Exception:
            continue
    return pygame.font.Font(None, size)


# ═══════════════════════════════════════════════════════════════════════════
#  GENERIC DRAWING HELPERS
# ═══════════════════════════════════════════════════════════════════════════


def blit_text(surf, text, font, colour, x, y, align="left"):
    """Render text. Returns the bottom-y of the rendered rect."""
    rendered = font.render(str(text), True, colour)
    rect = rendered.get_rect()
    if align == "center":
        rect.centerx, rect.top = x, y
    elif align == "right":
        rect.right, rect.top = x, y
    else:
        rect.left, rect.top = x, y
    surf.blit(rendered, rect)
    return rect.bottom


def draw_divider(surf, y, x1, x2, colour=None):
    colour = colour or C_DIVIDER
    pygame.draw.line(surf, colour, (x1, y), (x2, y), 1)
    return y + 9


def draw_label_value(surf, label, value, fonts, x, rx, y, lc=None, vc=None):
    """Label left-aligned, value right-aligned on the same row."""
    lc = lc or C_GRAY
    vc = vc or C_WHITE
    blit_text(surf, label, fonts["small"], lc, x, y)
    blit_text(surf, str(value), fonts["val"], vc, rx, y, align="right")
    return y + 22


def draw_progress_bar(surf, x, y, w, h, fraction, fg, bg=(28, 28, 52)):
    fraction = max(0.0, min(1.0, float(fraction)))
    pygame.draw.rect(surf, bg, (x, y, w, h), border_radius=4)
    if fraction > 0:
        pygame.draw.rect(surf, fg, (x, y, int(w * fraction), h), border_radius=4)
    pygame.draw.rect(surf, C_BORDER, (x, y, w, h), 1, border_radius=4)


# ═══════════════════════════════════════════════════════════════════════════
#  REWARD HISTORY MINI-CHART
# ═══════════════════════════════════════════════════════════════════════════


def draw_reward_chart(surf, history, x, y, w, h):
    """Bar chart of the last 20 episode rewards (green = positive, red = negative)."""
    pygame.draw.rect(surf, (18, 18, 38), (x, y, w, h), border_radius=5)
    pygame.draw.rect(surf, C_BORDER, (x, y, w, h), 1, border_radius=5)

    tail = history[-20:] if history else []
    if len(tail) < 2:
        msg = make_font(11)
        blit_text(
            surf,
            "No history yet...",
            msg,
            C_DARK_GRAY,
            x + w // 2,
            y + h // 2 - 6,
            align="center",
        )
        return

    hi = max(abs(v) for v in tail) or 1.0
    bar_w = max(1, (w - 4) // len(tail))
    baseline = y + h // 2

    pygame.draw.line(surf, C_DARK_GRAY, (x + 2, baseline), (x + w - 2, baseline), 1)

    for i, val in enumerate(tail):
        bh = int((abs(val) / hi) * ((h - 6) / 2))
        bh = max(bh, 2)
        bx = x + 2 + i * bar_w
        colour = C_GREEN if val >= 0 else C_RED
        rect = (
            pygame.Rect(bx, baseline - bh, max(bar_w - 1, 1), bh)
            if val >= 0
            else pygame.Rect(bx, baseline, max(bar_w - 1, 1), bh)
        )
        pygame.draw.rect(surf, colour, rect, border_radius=2)


# ═══════════════════════════════════════════════════════════════════════════
#  STATS PANEL
# ═══════════════════════════════════════════════════════════════════════════


def draw_panel(surf, fonts, info, slider):
    """Render the right-hand stats dashboard including the speed slider."""
    px = SIM_W + 12
    rx = WIN_W - 10
    pw = PANEL_W - 14

    # Background & border
    pygame.draw.rect(surf, C_PANEL_BG, (SIM_W, 0, PANEL_W, WIN_H))
    pygame.draw.line(surf, C_BORDER, (SIM_W, 0), (SIM_W, WIN_H), 2)

    y = 14

    # ── Title ──────────────────────────────────────────────────────────
    y = (
        blit_text(
            surf,
            "LUNAR LANDER",
            fonts["title"],
            C_YELLOW,
            px + pw // 2,
            y,
            align="center",
        )
        + 2
    )
    y = (
        blit_text(
            surf,
            "Deep Q-Network  (DQN)",
            fonts["small"],
            C_GRAY,
            px + pw // 2,
            y,
            align="center",
        )
        + 8
    )
    pygame.draw.line(surf, C_CYAN, (px, y), (px + pw, y), 1)
    y += 10

    # ── Mode & pause ───────────────────────────────────────────────────
    mode = info.get("mode", "demo").upper()
    paused = info.get("paused", False)
    mc = C_CYAN if mode == "DEMO" else C_ORANGE
    y = draw_label_value(surf, "MODE :", mode, fonts, px, rx, y, vc=mc)
    if paused:
        y = blit_text(surf, "  ⏸  PAUSED", fonts["val"], C_ORANGE, px, y) + 4
    y += 2

    y = draw_divider(surf, y, px, px + pw)

    # ── Episode / step / reward ─────────────────────────────────────────
    episode = info.get("episode", 0)
    step = info.get("step", 0)
    ep_rew = info.get("episode_reward", 0.0)
    best = info.get("best_reward", 0.0)
    avg10 = info.get("avg10", 0.0)
    epsilon = info.get("epsilon", 1.0)

    y = draw_label_value(surf, "EPISODE :", episode, fonts, px, rx, y)
    y = draw_label_value(surf, "STEP    :", step, fonts, px, rx, y)
    y = draw_label_value(
        surf,
        "EP REW  :",
        f"{ep_rew:+.1f}",
        fonts,
        px,
        rx,
        y,
        vc=C_GREEN if ep_rew >= 0 else C_RED,
    )
    y = draw_label_value(surf, "BEST    :", f"{best:+.1f}", fonts, px, rx, y, vc=C_CYAN)
    y = draw_label_value(
        surf, "AVG(10) :", f"{avg10:+.1f}", fonts, px, rx, y, vc=C_ORANGE
    )

    y = draw_divider(surf, y, px, px + pw)

    # ── Status badge ────────────────────────────────────────────────────
    status = info.get("status", "Flying")
    status_col = STATUS_COLOURS.get(status, C_GRAY)
    badge = pygame.Rect(px, y, pw, 26)
    s_bg = tuple(max(0, c - 20) for c in status_col)
    pygame.draw.rect(surf, s_bg, badge, border_radius=6)
    pygame.draw.rect(surf, status_col, badge, 1, border_radius=6)
    blit_text(
        surf, status, fonts["val"], status_col, px + pw // 2, y + 5, align="center"
    )
    y += 34

    y = draw_divider(surf, y, px, px + pw)

    # ── Epsilon bar (training progress indicator) ───────────────────────
    y = blit_text(surf, "EPSILON:", fonts["small"], C_GRAY, px, y) + 4
    draw_progress_bar(surf, px, y, pw, 12, epsilon, C_ORANGE)
    blit_text(
        surf, f"{epsilon:.4f}", fonts["small"], C_ORANGE, rx, y - 1, align="right"
    )
    y += 20

    y = draw_divider(surf, y, px, px + pw)

    # ── SPEED SLIDER ────────────────────────────────────────────────────
    y = blit_text(surf, "SIMULATION SPEED", fonts["small"], C_GRAY, px, y) + 10

    speed_labels = ["x0.1", "x0.3", "x0.5", "x1", "x2", "x5", "MAX"]

    # Update slider position if changed externally (keyboard)
    # (slider.idx is the single source of truth — it is mutated in-place)
    slider.draw(surf, fonts["small"], speed_labels=speed_labels)

    delay_ms = SPEED_LEVELS[slider.idx]
    blit_text(
        surf,
        f"delay: {delay_ms} ms",
        fonts["small"],
        C_DARK_GRAY,
        px + pw // 2,
        slider.y + Slider.TRACK_H + 24,
        align="center",
    )

    y = slider.y + Slider.TRACK_H + 44
    y = draw_divider(surf, y, px, px + pw)

    # ── Reward history chart ─────────────────────────────────────────────
    y = (
        blit_text(surf, "REWARD HISTORY  (last 20 eps):", fonts["small"], C_GRAY, px, y)
        + 4
    )
    chart_h = 62
    draw_reward_chart(surf, info.get("history", []), px, y, pw, chart_h)
    y += chart_h + 8

    y = draw_divider(surf, y, px, px + pw)

    # ── Controls ────────────────────────────────────────────────────────
    y = blit_text(surf, "CONTROLS", fonts["small"], C_GRAY, px, y) + 5
    controls = [
        ("SPACE", "Pause / Resume"),
        ("DRAG", "Adjust Speed"),
        ("R", "Restart Episode"),
        ("Q / ESC", "Quit"),
    ]
    for key, desc in controls:
        blit_text(surf, key, fonts["key"], C_YELLOW, px, y)
        blit_text(surf, desc, fonts["small"], C_GRAY, px + 72, y)
        y += 19

    # ── "SOLVED" badge at very bottom ────────────────────────────────────
    if avg10 >= 200:
        sol = pygame.Rect(px, WIN_H - 34, pw, 26)
        pygame.draw.rect(surf, (18, 72, 28), sol, border_radius=6)
        pygame.draw.rect(surf, C_GREEN, sol, 2, border_radius=6)
        blit_text(
            surf,
            "SOLVED!  Avg >= 200",
            fonts["val"],
            C_GREEN,
            px + pw // 2,
            WIN_H - 29,
            align="center",
        )


# ═══════════════════════════════════════════════════════════════════════════
#  LANDER FRAME BLIT
# ═══════════════════════════════════════════════════════════════════════════


def blit_lander_frame(surf, frame):
    """Convert numpy rgb_array → pygame Surface, scale, blit to left panel."""
    if frame is None:
        pygame.draw.rect(surf, (8, 8, 18), (0, 0, SIM_W, SIM_H))
        return
    frame_surf = pygame.surfarray.make_surface(frame.swapaxes(0, 1))
    scaled = pygame.transform.smoothscale(frame_surf, (SIM_W, SIM_H))
    surf.blit(scaled, (0, 0))


# ═══════════════════════════════════════════════════════════════════════════
#  STATUS HELPER
# ═══════════════════════════════════════════════════════════════════════════


def get_status(obs, done, last_reward):
    if done:
        if last_reward >= 95:
            return "Landed!"
        if last_reward <= -95:
            return "Crashed!"
        return "Episode Over"
    if len(obs) >= 8 and (obs[6] > 0.5 or obs[7] > 0.5):
        return "On Pad"
    return "Flying"


def rolling_avg(lst, n=10):
    if not lst:
        return 0.0
    return float(np.mean(lst[-n:]))


# ═══════════════════════════════════════════════════════════════════════════
#  ERROR SCREEN
# ═══════════════════════════════════════════════════════════════════════════


def show_error_and_wait(screen, lines):
    """Display an error message and wait for any key/close."""
    screen.fill(C_BG)
    font_big = make_font(17, bold=True)
    font_sm = make_font(13)
    y = WIN_H // 2 - len(lines) * 14
    for i, (text, colour) in enumerate(lines):
        f = font_big if i == 0 else font_sm
        blit_text(screen, text, f, colour, WIN_W // 2, y, align="center")
        y += 30
    pygame.display.flip()
    waiting = True
    while waiting:
        for ev in pygame.event.get():
            if ev.type in (pygame.QUIT, pygame.KEYDOWN):
                waiting = False


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════


def main():
    # ── Mode ──────────────────────────────────────────────────────────────
    mode = "demo"
    if len(sys.argv) > 1 and sys.argv[1].lower() in ("demo", "train"):
        mode = sys.argv[1].lower()

    # ── Pygame init ───────────────────────────────────────────────────────
    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("Lunar Lander DQN  |  Simulation")
    clock = pygame.time.Clock()

    fonts = {
        "title": make_font(18, bold=True),
        "val": make_font(14, bold=True),
        "small": make_font(12),
        "key": make_font(12, bold=True),
    }

    # ── Speed slider (placed inside panel) ────────────────────────────────
    slider_x = SIM_W + 18
    slider_y = 0  # will be set properly after first panel layout pass
    # We'll fix the y once we know the layout; approximate from panel content:
    # title(~40) + subtitle(~18) + divider + mode(22) + divider + 5*22 rows
    # + divider + status(34) + divider + epsilon(26) + divider + label(18) = ~290
    slider_y = 320
    slider = Slider(
        x=slider_x,
        y=slider_y,
        width=PANEL_W - 30,
        num_steps=len(SPEED_LEVELS),
        init_idx=DEFAULT_SPEED_IDX,
    )

    # ── Environment ───────────────────────────────────────────────────────
    env = gym.make("LunarLander-v3", render_mode="rgb_array")

    # ── Agent ─────────────────────────────────────────────────────────────
    if mode == "demo":
        agent = DQNAgent(
            state_size=STATE_SIZE,
            action_size=ACTION_SIZE,
            epsilon=0.0,
            epsilon_min=0.0,
            epsilon_decay=1.0,
        )
        if not os.path.exists(MODEL_PATH):
            show_error_and_wait(
                screen,
                [
                    ("Model file not found!", C_RED),
                    (MODEL_PATH, C_GRAY),
                    ("Run  python main.py  to train first.", C_ORANGE),
                ],
            )
            env.close()
            pygame.quit()
            sys.exit(0)

        load_path = BEST_MODEL_PATH if os.path.exists(BEST_MODEL_PATH) else MODEL_PATH
        agent.load(load_path)
        agent.epsilon = 0.0
        agent.epsilon_min = 0.0
        agent.online_net.eval()
        print(f"[Demo]  Model loaded from '{load_path}'")

    else:
        agent = DQNAgent(
            state_size=STATE_SIZE,
            action_size=ACTION_SIZE,
            lr=1e-3,
            gamma=0.99,
            epsilon=1.0,
            epsilon_decay=0.995,
            epsilon_min=0.01,
            buffer_capacity=10_000,
            batch_size=64,
            target_update_steps=10,
        )
        print("[Train] Training from scratch with live rendering.")

    # ── Simulation state ──────────────────────────────────────────────────
    obs, _ = env.reset()
    state = obs
    frame = env.render()

    episode = 1
    step_count = 0
    episode_reward = 0.0
    best_reward = float("-inf")
    reward_history = []
    status = "Flying"
    last_reward = 0.0
    done = False

    paused = False
    do_restart = False
    train_ep_cnt = 0  # for target-net sync in train mode

    last_step_time = time.time()

    # ═══════════════════════════════════════════════════════════════════════
    #  GAME LOOP
    # ═══════════════════════════════════════════════════════════════════════
    running = True
    while running:
        # ── Events ──────────────────────────────────────────────────────
        for event in pygame.event.get():
            # Let the slider consume mouse events first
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

        # ── Restart ──────────────────────────────────────────────────────
        if do_restart:
            obs, _ = env.reset()
            state = obs
            frame = env.render()
            episode_reward = 0.0
            step_count = 0
            status = "Flying"
            last_reward = 0.0
            done = False
            do_restart = False
            last_step_time = time.time()

        # ── Simulation step (rate-limited by slider) ─────────────────────
        delay_s = SPEED_LEVELS[slider.idx] / 1000.0
        now = time.time()

        if not paused and not done and (now - last_step_time) >= delay_s:
            last_step_time = now

            action = agent.choose_action(state)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            reward = float(reward)
            last_reward = reward

            if mode == "train":
                agent.store_transition(state, action, reward, next_obs, done)
                agent.learn()

            state = next_obs
            episode_reward += reward
            step_count += 1
            frame = env.render()
            status = get_status(state, done, last_reward)

        # ── Episode reset on done ─────────────────────────────────────────
        if done:
            time.sleep(0.25)  # hold final frame briefly

            if episode_reward > best_reward:
                best_reward = episode_reward
            reward_history.append(episode_reward)

            if mode == "train":
                agent.decay_epsilon()
                train_ep_cnt += 1
                if train_ep_cnt % 10 == 0:
                    agent.update_target_network()

            episode += 1
            episode_reward = 0.0
            step_count = 0
            obs, _ = env.reset()
            state = obs
            frame = env.render()
            status = "Flying"
            last_reward = 0.0
            done = False
            last_step_time = time.time()

        # ── Draw ──────────────────────────────────────────────────────────
        screen.fill(C_BG)

        blit_lander_frame(screen, frame)

        panel_info = {
            "mode": mode,
            "paused": paused,
            "episode": episode,
            "step": step_count,
            "episode_reward": episode_reward,
            "best_reward": best_reward if best_reward != float("-inf") else 0.0,
            "avg10": rolling_avg(reward_history, 10),
            "epsilon": agent.epsilon,
            "status": "Paused" if paused else status,
            "history": reward_history,
        }
        draw_panel(screen, fonts, panel_info, slider)

        pygame.display.flip()
        clock.tick(FPS)

    # ── Cleanup ──────────────────────────────────────────────────────────
    env.close()
    pygame.quit()
    print(
        f"\n[Simulation ended]  "
        f"Episodes: {episode}  |  "
        f"Best: {best_reward:.1f}  |  "
        f"Avg-10: {rolling_avg(reward_history):.1f}"
    )
    sys.exit(0)


if __name__ == "__main__":
    main()
