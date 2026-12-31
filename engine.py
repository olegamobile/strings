"""Gesture logic: turns hand landmarks into strings and plucks. No camera, audio or drawing."""
import math
from dataclasses import dataclass, field

REF_WIDTH = 1280          # all distances below are in pixels of a 1280-wide frame
PINCH_ON, PINCH_OFF = 0.25, 0.42   # thumb-index gap relative to hand size
MIN_LENGTH = 110          # shorter strings are discarded
GRAB_RADIUS = 55          # pinch this close to a string's end to grab it
MIN_FLICK, MAX_FLICK = 250, 2600   # px/s: slower is silent, faster is full volume
RETRIGGER = 0.09          # s between plucks of one string by one finger
FINGER_GAP = 0.06         # s between plucks of one string by any finger
SETTLE = 0.3              # s without plucks after a hand opens (the finger leaves the string)
BOW_LENGTH = 620          # px
BOW_MIN, BOW_MAX = 40, 940   # px/s of bow movement: silent below, loudest above
LOST = 0.3                # s a hand may vanish before it counts as gone

WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_MCP = 0, 4, 8, 9
NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
SCALES = {
    "C minor": {0, 2, 3, 5, 7, 8, 10},
    "C major": {0, 2, 4, 5, 7, 9, 11},
    "C major pentatonic": {0, 2, 4, 7, 9},
    "C minor pentatonic": {0, 3, 5, 7, 10},
    "chromatic": set(range(12)),
}
LOW, HIGH = 36, 96        # C2..C7


def note_name(midi):
    return f"{NAMES[midi % 12]}{midi // 12 - 1}"


def length_to_midi(length, scale):
    """Note of a new string: half the length is an octave up. 563 px is G3."""
    return snap(55 + 12 * math.log2(563 / max(length, 1)), scale)


def snap(exact, scale):
    notes = [m for m in range(LOW, HIGH + 1) if m % 12 in scale]
    return min(notes, key=lambda m: abs(m - exact))


def crossing(p, q, a, b):
    """Where segment p->q crosses a->b, as a 0..1 position along a->b, else None."""
    rx, ry, sx, sy = q[0] - p[0], q[1] - p[1], b[0] - a[0], b[1] - a[1]
    d = rx * sy - ry * sx
    if abs(d) < 1e-9:
        return None
    t = ((a[0] - p[0]) * sy - (a[1] - p[1]) * sx) / d
    u = ((a[0] - p[0]) * ry - (a[1] - p[1]) * rx) / d
    return u if 0 < t <= 1 and 0 <= u <= 1 else None


class Instrument:
    """Shared hand tracking. Subclasses turn hands into events in update()."""

    def __init__(self, width):
        self.k = width / REF_WIDTH
        self.hands, self.events = [], []
        self.all_fingers = True

    def leave(self):
        """Forget the hands when switching instrument. Returns closing events."""
        self.hands = []
        return []

    def _plays(self, tip):
        return self.all_fingers or tip == INDEX_TIP

    def _track(self, detected, now):
        """Returns ([(hand, points, previous points, dt)], [hands that just disappeared]).

        Keeps hand identity between frames by nearest wrist (left/right labels can flip).
        """
        options = sorted(
            ((math.dist(h.points[WRIST], p[WRIST]), i, j)
             for i, h in enumerate(self.hands) for j, p in enumerate(detected)))
        owner, taken = {}, set()
        for d, i, j in options:
            if j not in owner and i not in taken and d < 450 * self.k:
                owner[j] = self.hands[i]
                taken.add(i)
        pairs = []
        for j, points in enumerate(detected):
            hand = owner.get(j)
            if hand:
                previous, dt = hand.points, now - hand.seen
                hand.points, hand.seen = points, now
            else:
                previous, dt = None, 0
                hand = Hand(points, now)
                self.hands.append(hand)
            pairs.append((hand, points, previous if 0 < dt < 0.15 else None, dt))
        lost = [h for h in self.hands if now - h.seen > LOST]
        self.hands = [h for h in self.hands if h not in lost]
        return pairs, lost


@dataclass(eq=False)
class String:
    a: tuple
    b: tuple
    pitch: float = 60.0       # MIDI note, fractional while the string is being bent
    base: float = 60.0        # pitch at the rest length
    rest: float = 0.0         # length when created; 0 while still being made
    amp: float = 0.0          # loudness of the last pluck
    plucked_at: float = -99.0
    flicked_at: float = -99.0
    pluck_pos: float = 0.5
    bow: float = 0.0          # loudness of the bow right now, 0..1
    bow_pos: float = 0.5
    last_hit: dict = field(default_factory=dict)

    @property
    def length(self):
        return math.dist(self.a, self.b)

    @property
    def midi(self):
        return round(self.pitch)

    @property
    def tension(self):
        """1 at rest, above 1 when stretched, below 1 when slack."""
        return self.length / self.rest if self.rest else 1.0


@dataclass(eq=False)
class Hand:
    points: list
    seen: float
    gap: float = 1.0
    pinch: bool = False
    streak: int = 0           # consecutive frames that contradict `pinch`
    pos: tuple = (0, 0)       # smoothed pinch point
    opened_at: float = -99.0
    pinched_at: float = -99.0
    held: tuple = None        # (String, "a" | "b")
    grab_length: float = 0.0  # string length when this hand took it


@dataclass(eq=False)
class Bow:
    """Held by a pinched hand; always lies square across its string."""
    string: String
    last: tuple               # hand position in the previous frame
    side: int = 1             # which side of the string the hand is on
    speed: float = 0.0        # signed, px/s, smoothed
    tip: tuple = (0, 0)
    touching: bool = False


class Engine(Instrument):
    """The strings."""

    name = "strings"

    def __init__(self, width):
        super().__init__(width)
        self.strings = []
        self.live = None          # string being stretched between two pinches
        self.live_hands = ()
        self.violin = False
        self.bows = {}            # Hand -> Bow
        self.elastic = True       # stretching tightens (higher); False: longer is lower
        self.scale_name = next(iter(SCALES))

    # --- public -----------------------------------------------------------
    def update(self, detected, now):
        """detected: up to two lists of 21 (x, y) pixel points. Returns events for this frame."""
        self.events = []
        pairs, lost = self._track(detected, now)
        for hand in lost:
            if hand.pinch:
                self._open(hand, now)
        for hand, points, previous, dt in pairs:
            self._pinch(hand, now)
        self._stretch()
        self._bow({hand: dt for hand, _, previous, dt in pairs if previous}, now)
        for hand, points, previous, dt in () if self.violin else pairs:
            # A pinched hand may still play, as if holding a pick, while the other holds a string.
            busy = hand.held or hand in self.live_hands
            picking = any(h.held for h in self.hands if h is not hand)
            if previous and not busy and (picking or not hand.pinch) and now - hand.opened_at > SETTLE:
                self._flick(hand, previous, points, dt, now)
        return self.events

    def set_scale(self, name):
        self.scale_name = name
        for s in self.strings:
            self._tune(s)

    def leave(self):
        self.live, self.live_hands = None, ()
        self.bows = {}
        super().leave()
        for s in self.strings:
            s.bow = 0.0
            self._tune(s)
        return []

    def set_elastic(self, elastic):
        self.elastic = elastic
        for s in self.strings:
            self._tune(s)

    def clear(self):
        self.strings.clear()
        for h in self.hands:
            h.held = None

    def undo(self):
        if self.strings:
            gone = self.strings.pop()
            for h in self.hands:
                if h.held and h.held[0] is gone:
                    h.held = None

    # --- internals --------------------------------------------------------
    def _tune(self, s):
        scale = SCALES[self.scale_name]
        if not s.rest:
            s.pitch = length_to_midi(s.length / self.k, scale)
            return
        bend = 12 * math.log2(max(s.tension, 0.01))
        exact = min(max(s.base + (bend if self.elastic else -bend), LOW), HIGH)
        # Slides freely while held, settles on the nearest scale note when let go.
        s.pitch = exact if self._is_held(s) else snap(exact, scale)

    def _is_held(self, s):
        return any(h.held and h.held[0] is s for h in self.hands)

    def _pinch(self, hand, now):
        p = hand.points
        size = max(math.dist(p[WRIST], p[MIDDLE_MCP]), 1)
        hand.gap = math.dist(p[THUMB_TIP], p[INDEX_TIP]) / size
        mid = tuple((u + v) / 2 for u, v in zip(p[THUMB_TIP], p[INDEX_TIP]))
        wants = hand.gap < (PINCH_OFF if hand.pinch else PINCH_ON)
        hand.streak = 0 if wants == hand.pinch else hand.streak + 1
        if hand.streak >= 2:      # two frames, so one noisy frame changes nothing
            hand.streak = 0
            if wants:
                hand.pinch, hand.pos, hand.pinched_at = True, mid, now
                self._grab(hand)
                self.events.append(("pinch", hand.gap))
            else:
                self._open(hand, now)
        elif hand.pinch and wants:   # freeze the point while the fingers are opening
            hand.pos = tuple(0.4 * u + 0.6 * v for u, v in zip(hand.pos, mid))
        if hand.pinch and hand.held:
            s, end = hand.held
            setattr(s, end, hand.pos)
            before = s.midi
            self._tune(s)
            if s.midi != before:
                self.events.append(("bend", s))

    def _grab(self, hand):
        ends = [(math.dist(hand.pos, getattr(s, e)), i, e)
                for i, s in enumerate(self.strings) for e in "ab"
                if not any(h.held and h.held[0] is s and h.held[1] == e for h in self.hands)]
        if ends:
            d, i, e = min(ends)
            if d < GRAB_RADIUS * self.k * (1.6 if self.violin else 1):
                hand.held = (self.strings[i], e)
                hand.grab_length = self.strings[i].length

    def _stretch(self):
        if self.live:
            self.live.a, self.live.b = (h.pos for h in self.live_hands)
            self._tune(self.live)
            return
        free = [h for h in self.hands if h.pinch and not h.held]
        # With a bow in one hand, a late pinch of the other must not start a new string.
        together = len(free) == 2 and abs(free[0].pinched_at - free[1].pinched_at) < 0.5
        if len(free) == 2 and (together or not self.violin or not self.strings):
            self.live_hands = tuple(sorted(free, key=lambda h: h.pos[0]))
            self.live = String(*(h.pos for h in self.live_hands))
            self._tune(self.live)

    def _bow(self, moved, now):
        """moved: {hand: seconds since its previous frame} for hands seen in this frame."""
        for s in self.strings:
            s.bow = 0.0
        bows = {}
        for hand in self.hands if self.violin and not self.live else ():
            if not hand.pinch or hand.held:
                continue
            bow = self.bows.get(hand)
            if bow is None or bow.string not in self.strings:
                near = [(self._distance(hand.pos, s), i) for i, s in enumerate(self.strings)]
                if not near or min(near)[0] > BOW_LENGTH * self.k:
                    continue
                bow = Bow(self.strings[min(near)[1]], hand.pos)
            bows[hand] = bow
            s = bow.string
            length = max(s.length, 1)
            along = ((s.b[0] - s.a[0]) / length, (s.b[1] - s.a[1]) / length)
            normal = (-along[1], along[0])
            rel = (hand.pos[0] - s.a[0], hand.pos[1] - s.a[1])
            u = (rel[0] * along[0] + rel[1] * along[1]) / length
            d = rel[0] * normal[0] + rel[1] * normal[1]
            if d * bow.side < -20 * self.k:
                bow.side = -bow.side
            if hand in moved:
                step = (hand.pos[0] - bow.last[0]) * normal[0] + (hand.pos[1] - bow.last[1]) * normal[1]
                bow.speed += 0.5 * (step / moved[hand] / self.k - bow.speed)
                bow.last = hand.pos
            elif now - hand.seen > 0.1 or hand.seen == now:
                bow.speed, bow.last = 0.0, hand.pos
            reach = BOW_LENGTH * self.k * bow.side
            bow.tip = (hand.pos[0] - normal[0] * reach, hand.pos[1] - normal[1] * reach)
            was = bow.touching
            bow.touching = -0.05 <= u <= 1.05 and abs(d) <= BOW_LENGTH * self.k
            if bow.touching and abs(bow.speed) > BOW_MIN:
                level = min((abs(bow.speed) - BOW_MIN) / (BOW_MAX - BOW_MIN), 1) ** 0.6
                s.bow, s.bow_pos = max(s.bow, level), min(max(u, 0.03), 0.97)
            if bow.touching and not was:
                self.events.append(("bow", s))
        self.bows = bows

    @staticmethod
    def _distance(p, s):
        dx, dy = s.b[0] - s.a[0], s.b[1] - s.a[1]
        t = ((p[0] - s.a[0]) * dx + (p[1] - s.a[1]) * dy) / max(dx * dx + dy * dy, 1e-9)
        t = min(max(t, 0), 1)
        return math.dist(p, (s.a[0] + t * dx, s.a[1] + t * dy))

    def _open(self, hand, now):
        hand.pinch = False
        if self.live and hand in self.live_hands:
            hand.opened_at = now
            s, ends = self.live, self.live_hands
            self.live, self.live_hands = None, ()
            if s.length >= MIN_LENGTH * self.k:
                s.rest, s.base = s.length, s.pitch
                self.strings.append(s)
                self.events.append(("string", s, len(self.strings)))
                for h, end in zip(ends, "ab"):    # the other hand keeps hold of its end
                    if h is not hand and h.pinch:
                        h.held, h.grab_length = (s, end), s.length
                self._pluck(s, 0.35, 0.5, now)    # quiet preview of the pitch
        elif hand.held:
            hand.opened_at = now
            s = hand.held[0]
            hand.held = None
            if s.length < MIN_LENGTH * self.k:
                self.strings.remove(s)
                for h in self.hands:
                    if h.held and h.held[0] is s:
                        h.held = None
                self.events.append(("removed", s))
            else:
                self._tune(s)
                if abs(s.length / hand.grab_length - 1) > 0.03:
                    self.events.append(("string", s, self.strings.index(s) + 1))

    def _flick(self, hand, previous, points, dt, now):
        for tip in filter(self._plays, (INDEX_TIP, 12, 16, 20, THUMB_TIP)):
            speed = math.dist(previous[tip], points[tip]) / dt / self.k
            if speed < MIN_FLICK:
                continue
            for s in self.strings:
                pos = crossing(previous[tip], points[tip], s.a, s.b)
                key = (id(hand), tip)
                if pos is None or now - s.last_hit.get(key, -99) < RETRIGGER:
                    continue
                if now - s.flicked_at < FINGER_GAP:   # a whole hand passing is one stroke
                    continue
                s.flicked_at = now
                s.last_hit[key] = now
                loud = min((speed - MIN_FLICK) / (MAX_FLICK - MIN_FLICK), 1)
                self.events.append(("flick", speed, s))
                self._pluck(s, 0.3 + 0.7 * loud, pos, now)

    def _pluck(self, s, velocity, pos, now):
        s.amp, s.plucked_at, s.pluck_pos = velocity, now, pos
        self.events.append(("play", s, velocity, pos))
