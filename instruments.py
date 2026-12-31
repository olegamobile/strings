"""Air piano and steel tongue drum. Like engine.py: gesture logic only."""
import math

from engine import HIGH, LOW, SCALES, Instrument

TIPS = (4, 8, 12, 16, 20)


class Piano(Instrument):
    """Keys hang from the top of the picture: raise a fingertip into one to press it, lower it to release."""

    name = "piano"
    WHITE = [0, 2, 4, 5, 7, 9, 11]
    WHITES = 14                       # two octaves
    TOP, BLACK_TOP, WHITE_BOTTOM, BLACK_BOTTOM = 0.06, 0.24, 0.40, 0.46   # fractions of frame height
    SLACK = 12                        # px a finger may drift before it leaves its key

    def __init__(self, width, height):
        super().__init__(width)
        self.width, self.height, self.low = width, height, 48
        self.pressed = {}             # (Hand, tip) -> midi
        self.flash = {}               # midi -> (time, velocity)
        w = width / self.WHITES
        self.rects = {}               # semitone above self.low -> (left, top, right, bottom, is_black)
        for i in range(self.WHITES):
            note = 12 * (i // 7) + self.WHITE[i % 7]
            self.rects[note] = (i * w, self.TOP * height, (i + 1) * w, self.WHITE_BOTTOM * height, False)
            if i % 7 not in (2, 6):
                x = (i + 1) * w
                self.rects[note + 1] = (x - .27 * w, self.BLACK_TOP * height, x + .27 * w,
                                        self.BLACK_BOTTOM * height, True)

    def update(self, detected, now):
        self.events = []
        pairs, lost = self._track(detected, now)
        for hand, tip in [k for k in self.pressed if k[0] in lost]:
            self._up((hand, tip))
        for hand, points, previous, dt in pairs:
            for tip in TIPS:
                key = (hand, tip)
                if not self._plays(tip):
                    if key in self.pressed:
                        self._up(key)
                    continue
                old = self.pressed.get(key)
                new = self._key_at(points[tip], old)
                if new == old:
                    continue
                if old is not None:
                    self._up(key)
                elif not previous or self._key_at(previous[tip], None) is not None:
                    continue          # fingers must come from below, not appear on a key
                if new is not None:
                    speed = max(previous[tip][1] - points[tip][1], 0) / dt / self.k if previous else 0
                    velocity = min(0.35 + speed / 2200, 1) if old is None else 0.5
                    already = new in self.pressed.values()
                    self.pressed[key] = new
                    if not already:
                        self.flash[new] = (now, velocity)
                        self.events.append(("hit", self.name, new, velocity, points[tip], speed))
        return self.events

    def _key_at(self, p, current):
        x, y = min(max(p[0], 0), self.width - 1), p[1]
        if current is not None:
            left, _, right, bottom, _ = self.rects[current - self.low]
            m = self.SLACK * self.k
            if left - m <= x <= right + m and y <= bottom + m:
                return current
        for note, (left, top, right, bottom, black) in self.rects.items():
            # Coming from below always lands on the black key; sliding along the back does not.
            if black and left <= x <= right and y <= bottom and (current is None or y >= top):
                return self.low + note
        for note, (left, _, right, bottom, black) in self.rects.items():
            if not black and left <= x < right and y <= bottom:
                return self.low + note
        return None

    def _up(self, key):
        midi = self.pressed.pop(key)
        if midi not in self.pressed.values():
            self.events.append(("up", self.name, midi))

    def leave(self):
        self.events = []
        for key in list(self.pressed):
            self._up(key)
        super().leave()
        return self.events

    def shift(self, octaves):
        """Move the keyboard; returns release events for keys that were down."""
        events = self.leave()
        self.low = min(max(self.low + 12 * octaves, LOW), HIGH - 24)
        return events


class TongueDrum(Instrument):
    """Tap downwards in the air: the tongue under the fingertip where the tap stops rings."""

    name = "drum"
    MIN_TAP, MAX_TAP, TRAVEL = 300, 2200, 22      # px/s, px/s, px
    ANGLES = (90, 45, 135, 0, 180, -45, -135, -90)   # low notes nearest the player, then alternating

    def __init__(self, width, height):
        super().__init__(width)
        self.scale_name, self.root = "C minor pentatonic", 55
        self.center, self.radius = (width * .5, height * .61), (width * .34, height * .36)
        self.taps = {}                # (Hand, tip) -> [peak speed, distance]
        self.flash = {}               # tongue index -> (time, velocity)

    @property
    def notes(self):
        """Centre tongue first (lowest), then the ring in ANGLES order."""
        return [m for m in range(self.root, 128) if m % 12 in SCALES[self.scale_name]][:9]

    def update(self, detected, now):
        self.events = []
        pairs, lost = self._track(detected, now)
        self.taps = {k: v for k, v in self.taps.items() if k[0] not in lost}
        for hand, points, previous, dt in pairs:
            for tip in TIPS:
                key = (hand, tip)
                if not previous or not self._plays(tip):
                    self.taps.pop(key, None)
                    continue
                step = (points[tip][1] - previous[tip][1]) / self.k
                speed = step / dt
                peak, travel = self.taps.get(key, (0, 0))
                if peak >= self.MIN_TAP and travel >= self.TRAVEL and speed < 0.4 * peak:
                    self._strike(points[tip], peak, now)
                    peak, travel = 0, 0
                self.taps[key] = (max(peak, speed), travel + step) if speed > 0 else (0, 0)
        return self.events

    def tongue_at(self, p):
        x, y = ((p[i] - self.center[i]) / self.radius[i] for i in (0, 1))
        r = math.hypot(x, y)
        if r > 1:
            return None
        if r < 0.42:
            return 0
        angle = math.degrees(math.atan2(y, x))
        return 1 + min(range(8), key=lambda i: abs((angle - self.ANGLES[i] + 180) % 360 - 180))

    def _strike(self, p, speed, now):
        i = self.tongue_at(p)
        if i is None or now - self.flash.get(i, (-99, 0))[0] < 0.07:
            return
        velocity = 0.3 + 0.7 * min((speed - self.MIN_TAP) / (self.MAX_TAP - self.MIN_TAP), 1)
        self.flash[i] = (now, velocity)
        self.events.append(("hit", self.name, self.notes[i], velocity, p, speed))

    def leave(self):
        self.taps.clear()
        return super().leave()

    def shift(self, octaves):
        self.root = min(max(self.root + 12 * octaves, 43), 67)
        return []
