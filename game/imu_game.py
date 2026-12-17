"""CRIMSON DRIFT: steer a ship with classified IMU gestures.

Runs in its own process. Movement comes only from the classifier state received
on the queue. Arrow keys work only in the clearly marked debug mode (F1 when the
game was launched with keyboard debugging allowed).
"""
import math
import os
import queue
import random
import time

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame  # noqa: E402

W, H = 1280, 720
ARENA = pygame.Rect(20, 76, 820, 624)
PANEL = pygame.Rect(860, 76, 400, 624)
RECENTER = pygame.Rect(878, 626, 364, 40)

BG, PANEL_BG, GRID = (7, 6, 9), (15, 10, 13), (36, 14, 20)
RED, RED_DIM, CRIMSON = (255, 31, 61), (110, 20, 34), (178, 12, 38)
TEXT, MUTED, WHITE = (242, 233, 235), (148, 118, 124), (255, 255, 255)
TRACES = [(255, 56, 80), (255, 168, 60), (232, 228, 232)]
VECTORS = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}
STALE_S = 0.5


class Game:
    def __init__(self, speed=360, debug_allowed=False):
        self.speed = float(speed)
        self.debug_allowed, self.debug = debug_allowed, False
        self.pos = pygame.Vector2(ARENA.center)
        self.vel = pygame.Vector2()
        self.heading = -90.0
        self.trail, self.show_trail = [], True
        self.sparks = []
        self.score = 0
        self.orb = self._new_orb()
        self.state, self.received = {}, 0.0
        self.stars = [(random.uniform(ARENA.left, ARENA.right), random.uniform(ARENA.top, ARENA.bottom),
                       random.uniform(0.3, 1.0)) for _ in range(90)]
        pick = lambda size, bold=False: pygame.font.SysFont("bahnschrift,consolas,segoeui", size, bold=bold)
        self.f_big, self.f_title, self.f_mid, self.f_small = pick(54, True), pick(30, True), pick(20), pick(14)

    def _new_orb(self):
        while True:
            p = pygame.Vector2(random.randint(ARENA.left + 40, ARENA.right - 40),
                               random.randint(ARENA.top + 40, ARENA.bottom - 40))
            if p.distance_to(self.pos) > 180:
                return p

    def set_state(self, state):
        self.state, self.received = state, time.monotonic()

    def direction(self):
        """The gesture that drives the ship right now, or None."""
        if self.debug:
            keys = pygame.key.get_pressed()
            for key, name in ((pygame.K_UP, "UP"), (pygame.K_DOWN, "DOWN"),
                              (pygame.K_LEFT, "LEFT"), (pygame.K_RIGHT, "RIGHT")):
                if keys[key]:
                    return name
            return None
        s = self.state
        if time.monotonic() - self.received > STALE_S or not s.get("valid") or not s.get("streaming"):
            return None
        return s.get("gesture") if s.get("gesture") in VECTORS else None

    def update(self, dt):
        gesture = self.direction()
        target = pygame.Vector2(VECTORS.get(gesture, (0, 0))) * self.speed
        self.vel += (target - self.vel) * min(1.0, dt * 9.0)          # smooth start and stop
        self.pos += self.vel * dt
        self.pos.x = min(max(self.pos.x, ARENA.left + 22), ARENA.right - 22)
        self.pos.y = min(max(self.pos.y, ARENA.top + 22), ARENA.bottom - 22)
        if gesture:
            wanted = math.degrees(math.atan2(VECTORS[gesture][1], VECTORS[gesture][0]))
            self.heading += ((wanted - self.heading + 180) % 360 - 180) * min(1.0, dt * 12)
        if self.vel.length() > 20:
            self.trail.append(pygame.Vector2(self.pos))
        elif self.trail:
            self.trail.pop(0)
        del self.trail[:-40]
        if self.pos.distance_to(self.orb) < 30:
            self.score += 1
            for _ in range(28):
                a, s = random.uniform(0, math.tau), random.uniform(60, 260)
                self.sparks.append([pygame.Vector2(self.orb), pygame.Vector2(math.cos(a), math.sin(a)) * s, 0.6])
            self.orb = self._new_orb()
        for spark in self.sparks:
            spark[0] += spark[1] * dt
            spark[2] -= dt
        self.sparks = [s for s in self.sparks if s[2] > 0]

    # ---- drawing ------------------------------------------------------
    def text(self, surf, font, string, color, pos, anchor="topleft"):
        image = font.render(str(string), True, color)
        surf.blit(image, image.get_rect(**{anchor: pos}))

    def panel(self, surf, rect, fill=PANEL_BG):
        pygame.draw.rect(surf, fill, rect)
        pygame.draw.rect(surf, RED_DIM, rect, 1)
        c = 14
        for x, y, dx, dy in ((rect.left, rect.top, 1, 1), (rect.right - 1, rect.top, -1, 1),
                             (rect.left, rect.bottom - 1, 1, -1), (rect.right - 1, rect.bottom - 1, -1, -1)):
            pygame.draw.line(surf, RED, (x, y), (x + dx * c, y), 2)
            pygame.draw.line(surf, RED, (x, y), (x, y + dy * c), 2)

    def draw(self, surf, fps=0.0):
        s = self.state
        fresh = time.monotonic() - self.received <= STALE_S
        gesture = self.direction()
        surf.fill(BG)
        self.panel(surf, ARENA, (10, 7, 10))
        surf.set_clip(ARENA.inflate(-4, -4))
        for x in range(ARENA.left, ARENA.right, 48):
            pygame.draw.line(surf, GRID, (x, ARENA.top), (x, ARENA.bottom))
        for y in range(ARENA.top, ARENA.bottom, 48):
            pygame.draw.line(surf, GRID, (ARENA.left, y), (ARENA.right, y))
        for x, y, b in self.stars:
            surf.fill((int(120 * b), int(50 * b), int(60 * b)), (x, y, 2, 2))
        if self.show_trail:
            for i, p in enumerate(self.trail):
                k = (i + 1) / len(self.trail)
                pygame.draw.circle(surf, (int(230 * k), int(20 * k), int(50 * k)), p, max(1, int(9 * k)))
        pulse = 4 * math.sin(time.monotonic() * 5)
        pygame.draw.circle(surf, RED_DIM, self.orb, 20 + pulse, 2)
        pygame.draw.circle(surf, (255, 190, 80), self.orb, 8)
        for p, _, life in self.sparks:
            surf.fill((255, int(60 + 250 * life), 60), (p.x, p.y, 3, 3))
        self._ship(surf, gesture)
        surf.set_clip(None)

        # header
        self.text(surf, self.f_title, "CRIMSON DRIFT", RED, (22, 18))
        self.text(surf, self.f_small, "IMU GESTURE CONTROL", MUTED, (24, 52))
        connected = fresh and s.get("streaming")
        pygame.draw.circle(surf, (60, 220, 130) if connected else RED, (330, 36), 7)
        self.text(surf, self.f_mid, ("IMU ONLINE" if connected else s.get("link", "WAITING FOR APP")), TEXT, (346, 26))
        self.text(surf, self.f_mid, f"SCORE  {self.score:03d}", TEXT, (700, 26))
        self.text(surf, self.f_mid, f"FPS {fps:4.0f}", MUTED, (1180, 26))
        self.text(surf, self.f_mid, f"SPEED {self.speed:.0f}   SENS {s.get('sensitivity', 0)}", MUTED, (860, 26))
        if s.get("simulated"):
            self.text(surf, self.f_mid, "SIMULATED SENSOR - TEST DATA", (255, 190, 80), ARENA.midtop[:1] + (84,), "midtop")

        # banners
        if fresh and s.get("notice"):
            self.banner(surf, s["notice"], (255, 190, 80))
        elif self.debug:
            self.banner(surf, "KEYBOARD DEBUG MODE - not sensor input", (255, 190, 80))
        elif not connected:
            self.banner(surf, "SENSOR LINK LOST - ship halted", RED)
        elif not s.get("classifying"):
            self.banner(surf, "CLASSIFIER OFF - start Live Tracking in the app", RED)
        elif s.get("message"):
            self.banner(surf, s["message"].upper(), RED)

        # side panel
        self.panel(surf, PANEL)
        x, y = PANEL.left + 18, PANEL.top + 12
        self.text(surf, self.f_small, "PREDICTED GESTURE", MUTED, (x, y))
        shown = gesture or "REST"
        self.text(surf, self.f_big, shown, RED if gesture else TEXT, (x, y + 16))
        self.arrow(surf, (PANEL.right - 60, y + 46), gesture)
        conf = s.get("confidence", 0.0) if fresh and s.get("valid") else 0.0
        self.text(surf, self.f_small, f"CONFIDENCE {conf * 100:3.0f}%", MUTED, (x, y + 82))
        bar = pygame.Rect(x, y + 102, PANEL.width - 36, 10)
        pygame.draw.rect(surf, RED_DIM, bar, 1)
        pygame.draw.rect(surf, RED, (bar.x, bar.y, int(bar.w * conf), bar.h))
        moving = gesture if self.vel.length() > 20 and gesture else ("COASTING" if self.vel.length() > 20 else "STOPPED")
        self.text(surf, self.f_small,
                  f"MOVING {moving}   {s.get('predict_rate', 0):.0f} pred/s   {s.get('sample_rate', 0):.0f} Hz IMU",
                  TEXT, (x, y + 122))
        graphs = s.get("graphs") or []
        for i, (title, unit, data) in enumerate(graphs[:2]):
            self.graph(surf, pygame.Rect(x, PANEL.top + 172 + i * 196, PANEL.width - 36, 164),
                       s.get("graph_t"), title, unit, data)
        hover = RECENTER.collidepoint(pygame.mouse.get_pos())
        pygame.draw.rect(surf, CRIMSON if hover else RED_DIM, RECENTER)
        pygame.draw.rect(surf, RED, RECENTER, 2)
        self.text(surf, self.f_mid, "RECENTER  (C)", WHITE, RECENTER.center, "center")
        hint = "C recenter   +/- speed   [ ] sensitivity   T trail   ESC quit"
        if self.debug_allowed:
            hint += "   F1 debug"
        self.text(surf, self.f_small, hint, MUTED, (x, PANEL.bottom - 24))

    def graph(self, surf, rect, t, title, unit, data):
        self.text(surf, self.f_small, title, MUTED, (rect.x, rect.y - 4))
        box = pygame.Rect(rect.x, rect.y + 14, rect.width, rect.height - 14)
        pygame.draw.rect(surf, BG, box)
        pygame.draw.rect(surf, RED_DIM, box, 1)
        pygame.draw.line(surf, GRID, (box.x, box.centery), (box.right, box.centery))
        if t is None or len(data) < 2:
            self.text(surf, self.f_small, "no signal", MUTED, box.center, "center")
            return
        peak = max(60.0 if unit == "deg/s" else 15.0, float(abs(data).max()) * 1.1)
        xs = box.right - 1 + t / 4.0 * (box.width - 2)
        for c in range(3):
            ys = box.centery - data[:, c] / peak * (box.height / 2 - 3)
            points = [(px, py) for px, py in zip(xs.tolist(), ys.tolist()) if px >= box.x]
            if len(points) > 1:
                pygame.draw.lines(surf, TRACES[c], False, points, 1)
        self.text(surf, self.f_small, f"±{peak:.0f} {unit}", MUTED, (box.right - 4, box.y + 2), "topright")

    def arrow(self, surf, center, gesture):
        c = pygame.Vector2(center)
        for name, v in VECTORS.items():
            d = pygame.Vector2(v)
            side = pygame.Vector2(-d.y, d.x)
            pts = [c + d * 40, c + d * 18 + side * 13, c + d * 18 - side * 13]
            pygame.draw.polygon(surf, RED if name == gesture else RED_DIM, pts, 0 if name == gesture else 2)
        pygame.draw.circle(surf, RED_DIM, c, 8, 2)

    def banner(self, surf, message, color):
        image = self.f_mid.render(message, True, WHITE)
        rect = image.get_rect(center=(ARENA.centerx, ARENA.bottom - 36)).inflate(28, 14)
        pygame.draw.rect(surf, (20, 4, 8), rect)
        pygame.draw.rect(surf, color, rect, 2)
        surf.blit(image, image.get_rect(center=rect.center))

    def _ship(self, surf, gesture):
        a = math.radians(self.heading)
        f, side = pygame.Vector2(math.cos(a), math.sin(a)), pygame.Vector2(-math.sin(a), math.cos(a))
        p = self.pos
        if gesture:
            flame = p - f * (24 + random.uniform(6, 16))
            pygame.draw.polygon(surf, (255, 150, 40), [p - f * 12 + side * 6, flame, p - f * 12 - side * 6])
        hull = [p + f * 26, p - f * 18 + side * 18, p - f * 8, p - f * 18 - side * 18]
        pygame.draw.polygon(surf, CRIMSON, hull)
        pygame.draw.polygon(surf, (255, 110, 125), hull, 2)
        pygame.draw.circle(surf, WHITE, p + f * 4, 4)


def run_game(inbox, outbox, speed=360, debug_allowed=False):
    """Process entry point."""
    pygame.init()
    screen = pygame.display.set_mode((W, H), pygame.SCALED | pygame.RESIZABLE)
    pygame.display.set_caption("BioWave IMU - Crimson Drift")
    clock = pygame.time.Clock()
    game = Game(speed, debug_allowed)
    running, last_report = True, 0.0
    while running:
        dt = min(clock.tick(60) / 1000.0, 0.05)
        try:
            while True:
                message = inbox.get_nowait()
                if message.get("quit"):
                    running = False
                elif "speed" in message:
                    game.speed = float(message["speed"])
                else:
                    game.set_state(message)
        except queue.Empty:
            pass
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and RECENTER.collidepoint(event.pos):
                outbox.put({"recenter": True})
            elif event.type == pygame.KEYDOWN:
                sens = game.state.get("sensitivity", 60)
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_c:
                    outbox.put({"recenter": True})
                elif event.key == pygame.K_t:
                    game.show_trail = not game.show_trail
                elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    game.speed = min(900, game.speed + 40)
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    game.speed = max(80, game.speed - 40)
                elif event.key == pygame.K_RIGHTBRACKET:
                    outbox.put({"sensitivity": sens + 5})
                elif event.key == pygame.K_LEFTBRACKET:
                    outbox.put({"sensitivity": sens - 5})
                elif event.key == pygame.K_F1 and game.debug_allowed:
                    game.debug = not game.debug
        game.update(dt)
        game.draw(screen, clock.get_fps())
        pygame.display.flip()
        if time.monotonic() - last_report > 0.5:
            last_report = time.monotonic()
            outbox.put({"status": {"score": game.score, "fps": clock.get_fps(), "x": game.pos.x, "y": game.pos.y}})
    pygame.quit()
