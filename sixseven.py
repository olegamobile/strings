"""The six-seven trainer: juggle a 6 and a 7 with alternating hands. Gesture logic only."""
import math
from collections import deque

from engine import Instrument

GOAL = 67
PALM = (0, 5, 9, 13, 17)


class Digit:
    """One number: rests on its palm, flies when tossed, falls back into the hand."""

    def __init__(self, value):
        self.value = value
        self.hand = None
        self.x = self.y = 0.0         # palm position, smoothed
        self.size = 100.0             # palm size, px
        self.height = self.speed = 0.0    # above the palm, px and px/s (1280-wide frame)
        self.flight = self.airtime = 0.0
        self.peak = self.travel = 0.0     # upward movement of the hand so far
        self.fell = False             # the hand has gone down since the last toss
        self.tossed_at = self.landed_at = -99.0

    @property
    def flying(self):
        return self.airtime > 0

    def land(self, now):
        self.height = self.speed = self.flight = self.airtime = 0.0
        self.landed_at = now

    @property
    def spin(self):
        """Degrees: one full turn per flight."""
        return 360 * min(self.flight / self.airtime, 1) if self.flying else 0.0


class SixSeven(Instrument):
    name = "six-seven"
    MIN_SPEED, MAX_SPEED, TRAVEL = 300, 1800, 35   # px/s, px/s, px of upward hand movement
    CATCH = 80                        # px/s of hand movement that counts as going up or down
    GRAVITY = 4200
    TOGETHER, TOO_SLOW = 0.1, 1.5     # s between tosses that still counts as alternating

    def __init__(self, width, height):
        super().__init__(width)
        self.width, self.height = width, height
        self.digits = (Digit(6), Digit(7))
        self.best = 0
        self.reset()

    def reset(self):
        self.count = self.streak = 0      # finished six-sevens; tosses in a row without a mistake
        self.last = None                  # (value, time) of the last toss
        self.times = deque(maxlen=9)
        self.goal_at = -99.0

    @property
    def tempo(self):
        """Six-sevens per minute over the last few tosses."""
        if len(self.times) < 3:
            return 0
        return 30 * (len(self.times) - 1) / (self.times[-1] - self.times[0])

    def leave(self):
        for d in self.digits:
            self._drop(d)
        self._break()
        return super().leave()

    def update(self, detected, now):
        self.events = []
        pairs, lost = self._track(detected, now)
        for d in self.digits:
            if d.hand in lost:
                self._drop(d)
        self._assign()
        moves = {hand: (points, previous, dt) for hand, points, previous, dt in pairs}
        for d in self.digits:
            if d.hand in moves:
                self._follow(d, *moves[d.hand], now)
        if self.last and now - self.last[1] > self.TOO_SLOW:
            self._break()
        return self.events

    # --- internals --------------------------------------------------------
    @staticmethod
    def _palm(points):
        return tuple(sum(points[i][a] for i in PALM) / len(PALM) for a in (0, 1))

    @staticmethod
    def _drop(d):
        d.__init__(d.value)

    def _break(self):
        self.streak, self.last = 0, None
        self.times.clear()

    def _assign(self):
        """6 goes to the hand on the left of the picture, 7 to the right; then they stay put."""
        free = sorted((h for h in self.hands if all(d.hand is not h for d in self.digits)),
                      key=lambda h: self._palm(h.points)[0])
        empty = [d for d in self.digits if d.hand is None]
        if len(free) == 1 and len(empty) == 2:
            empty = [self.digits[self._palm(free[0].points)[0] > self.width / 2]]
        for d, hand in zip(empty, free):
            d.hand = hand
            d.x, d.y = self._palm(hand.points)

    def _follow(self, d, points, previous, dt, now):
        x, y = self._palm(points)
        d.x, d.y = d.x + 0.7 * (x - d.x), d.y + 0.7 * (y - d.y)
        d.size += 0.2 * (max(math.dist(points[0], points[9]), 1) - d.size)
        if not previous:
            d.peak = d.travel = 0.0
            return
        if d.flying:
            d.flight += dt
            d.speed -= self.GRAVITY * dt
            d.height += d.speed * dt
            if d.height <= 0 and d.speed < 0:
                d.land(now)
        step = (self._palm(previous)[1] - y) / self.k     # upwards is positive
        speed = step / dt
        if speed < -self.CATCH:
            d.fell = True
        elif d.flying and d.fell and speed > self.CATCH:
            d.land(now)                   # every new swing starts with the number in the hand
        # The number leaves the hand when the hand brakes at the top of its swing.
        if d.peak >= self.MIN_SPEED and d.travel >= self.TRAVEL and speed < 0.5 * d.peak:
            self._toss(d, d.peak, now)
            d.peak = d.travel = 0.0
        elif speed > 0:
            d.peak, d.travel = max(d.peak, speed), d.travel + step
        else:
            d.peak = d.travel = 0.0

    def _toss(self, d, hand_speed, now):
        if now - d.tossed_at < 0.15:
            return
        power = min((hand_speed - self.MIN_SPEED) / (self.MAX_SPEED - self.MIN_SPEED), 1)
        d.tossed_at, d.fell = now, False
        d.height, d.flight, d.speed = 0.0, 0.0, 700 + 400 * power     # 60 to 145 px high
        d.airtime = 2 * d.speed / self.GRAVITY
        good = self.last and self.last[0] != d.value and now - self.last[1] >= self.TOGETHER
        if self.last and not good:
            self._break()
        self.streak += 1
        self.best = max(self.best, self.streak)
        self.times.append(now)
        self.last = (d.value, now)
        self.events.append(("toss", d, 0.6 + 0.4 * power, self.streak))
        if good and d.value == 7:
            self.count += 1
            self.events.append(("rep", self.count))
            if self.count % GOAL == 0:
                self.goal_at = now
                self.events.append(("goal", self.count))
