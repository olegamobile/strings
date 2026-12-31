"""Air Strings: strings, a piano, a tongue drum and a six-seven trainer for the webcam."""
import argparse
import math
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from digits3d import FACE, Digits3D
from engine import HIGH, INDEX_TIP, LOW, SCALES, Engine, note_name
from instruments import Piano, TongueDrum
from sixseven import GOAL, SixSeven
from synth import Synth

MODEL = Path(__file__).with_name("hand_landmarker.task")
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
         (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
         (18, 19), (19, 20), (0, 17)]
COLORS = [(255, 190, 235), (130, 235, 255), (255, 225, 140), (170, 255, 190), (150, 170, 255)]  # BGR
FONT = cv2.FONT_HERSHEY_SIMPLEX
WINDOW = "Air Strings"
MODES = ("strings", "piano", "drum", "six-seven")


class Camera:
    """Reads frames on a thread so the app always works on the newest one."""

    def __init__(self, source):
        self.cap = cv2.VideoCapture(source)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.ready = threading.Condition()
        self.frame, self.stamp, self.running = None, 0.0, self.cap.isOpened()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            with self.ready:
                if ok:
                    self.frame, self.stamp = frame, time.perf_counter()
                else:
                    self.running = False
                self.ready.notify()

    def read(self, timeout=10):
        """Next unseen frame and its capture time, or None when the camera stops."""
        with self.ready:
            self.ready.wait_for(lambda: self.frame is not None or not self.running, timeout)
            frame, self.frame = self.frame, None
            return None if frame is None else (frame, self.stamp)

    def close(self):
        self.running = False
        self.thread.join(1)
        self.cap.release()


class Tracker:
    def __init__(self):
        self.landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL)),
            running_mode=vision.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.4,
            min_tracking_confidence=0.4))
        self.last_ms = -1

    def __call__(self, frame, now):
        h, w = frame.shape[:2]
        self.last_ms = max(self.last_ms + 1, int(now * 1000))   # must always increase
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        result = self.landmarker.detect_for_video(image, self.last_ms)
        return [[(p.x * w, p.y * h) for p in hand] for hand in result.hand_landmarks]


class Renderer:
    def __init__(self):
        self.log = deque(maxlen=10)
        self.sparks = []              # [x, y, vx, vy, born]
        self.rng = np.random.default_rng()
        self.digits = Digits3D()
        self.show_panel = True

    def note(self, left, right, bright=False):
        self.log.append((left, right, bright))

    def burst(self, at, velocity, now):
        x, y = at
        for _ in range(int(10 + 25 * velocity)):
            angle, speed = self.rng.uniform(0, 2 * math.pi), self.rng.uniform(40, 420) * velocity
            self.sparks.append([x, y, math.cos(angle) * speed, math.sin(angle) * speed, now])

    def draw(self, frame, instrument, now, fps, ms):
        k = instrument.k
        if instrument.name == "strings":
            self._hands(frame, instrument, k)
            frame = self._strings(frame, instrument, now, k)
        else:
            if instrument.name == "six-seven":
                self._hands(frame, instrument, k)
                self._trainer(frame, instrument, now, k)
            else:
                (self._piano if instrument.name == "piano" else self._drum)(frame, instrument, now, k)
                self._hands(frame, instrument, k)
            core = np.zeros_like(frame)
            self._sparks(core, now, k)
            frame = cv2.add(frame, core)
        x = 14 * k
        for i, name in enumerate(MODES):
            text = f"{i + 1} {name}"
            self._text(frame, text, (x, 26 * k), 0.55 * k,
                       (255, 255, 255) if name == instrument.name else (140, 140, 140))
            x += cv2.getTextSize(text, FONT, 0.55 * k, 1)[0][0] + 22 * k
        if self.show_panel:
            self._panel(frame, instrument, fps, ms, k)
        return frame

    @staticmethod
    def _heat(flash, now, rate):
        """How brightly something struck at flash = (time, velocity) still glows, 0..1."""
        return flash[1] * math.exp(-rate * max(now - flash[0], 0)) if flash else 0.0

    def _piano(self, frame, piano, now, k):
        top = int(piano.TOP * piano.height)
        area = frame[top:int(piano.BLACK_BOTTOM * piano.height) + 1]
        keys = area.copy()
        down = set(piano.pressed.values())
        for black in (False, True):
            for note, (x1, y1, x2, y2, is_black) in piano.rects.items():
                if is_black != black:
                    continue
                midi = piano.low + note
                heat = max(self._heat(piano.flash.get(midi), now, 4), 0.55 if midi in down else 0)
                base = np.array((35, 30, 30) if black else (245, 240, 235), float)
                color = (base + (np.array(COLORS[midi % len(COLORS)]) * (1 if black else .8) - base) * heat).tolist()
                p1, p2 = (int(x1), int(y1) - top), (int(x2), int(y2) - top)
                cv2.rectangle(keys, p1, p2, color, -1)
                cv2.rectangle(keys, p1, p2, (90, 90, 90), 1)
        cv2.addWeighted(keys, 0.62, area, 0.38, 0, area)
        for note, (x1, y1, _, _, black) in piano.rects.items():
            if not black:
                self._text(frame, note_name(piano.low + note), (x1 + 8 * k, y1 + 22 * k), 0.5 * k,
                           (255, 255, 255))

    def _drum(self, frame, drum, now, k):
        layer = frame.copy()
        cx, cy = drum.center
        rx, ry = drum.radius
        center = (int(cx), int(cy))
        cv2.ellipse(layer, center, (int(rx), int(ry)), 0, 0, 360, (95, 70, 45), -1, cv2.LINE_AA)
        cv2.ellipse(layer, center, (int(rx), int(ry)), 0, 0, 360, (200, 170, 130), max(2, round(4 * k)), cv2.LINE_AA)
        labels = []
        for i, midi in enumerate(drum.notes):
            if i:
                angle = math.radians(drum.ANGLES[i - 1])
                x, y, r = cx + .7 * rx * math.cos(angle), cy + .7 * ry * math.sin(angle), .245
            else:
                x, y, r = cx, cy, .36
            heat = self._heat(drum.flash.get(i), now, 2.5)
            size = 1 + 0.12 * heat * math.cos(40 * (now - drum.flash[i][0])) if heat else 1
            axes = (int(rx * r * size), int(ry * r * size))
            base = np.array((150, 120, 85), float)
            color = (base + (np.array(COLORS[i % len(COLORS)]) - base) * heat).tolist()
            cv2.ellipse(layer, (int(x), int(y)), axes, 0, 0, 360, color, -1, cv2.LINE_AA)
            cv2.ellipse(layer, (int(x), int(y)), axes, 0, 0, 360, (45, 30, 20), max(2, round(3 * k)), cv2.LINE_AA)
            labels.append((note_name(midi), (x - 14 * k, y + 6 * k)))
        cv2.addWeighted(layer, 0.62, frame, 0.38, 0, frame)
        for text, at in labels:
            self._text(frame, text, at, 0.6 * k, (255, 255, 255))

    def _trainer(self, frame, trainer, now, k):
        fh, fw = frame.shape[:2]
        party = max(0.0, 1 - (now - trainer.goal_at) / 3)
        for d in trainer.digits:
            if d.hand is None:
                continue
            height = min(max(2.6 * d.size, 170 * k), 360 * k) * (1 + 0.3 * party)
            squash = 0.22 * math.exp(-9 * max(now - d.landed_at, 0)) if not d.flying else 0
            stretch = 1 - squash + (0.1 * min(abs(d.speed) / 1400, 1) if d.flying else 0)
            sway = 26 * math.sin(now * 1.8 + d.value)
            lift = 0.36 * height * stretch + 0.15 * d.size      # sits on the palm
            at = (d.x, max(d.y - lift - d.height * k, height * stretch / 2))   # never above the picture
            shadow = 1 / (1 + d.height / 90)
            cv2.ellipse(frame, (int(d.x), int(d.y)), (int(.26 * height * shadow), int(.06 * height * shadow)),
                        0, 0, 360, (25, 20, 20), -1, cv2.LINE_AA)
            self.digits.draw(frame, d.value, at, height, sway + d.spin, stretch)

        beat = math.exp(-7 * max(now - trainer.last[1], 0)) if trainer.last else 0
        self._centred(frame, str(trainer.count), 105 * k, (2.6 + 0.5 * beat) * k, (255, 255, 255), 5)
        self._centred(frame, f"streak {trainer.streak}   best {trainer.best}   tempo {trainer.tempo:.0f}/min",
                      140 * k, 0.6 * k, (150, 240, 240))
        w = 300 * k                       # progress to 67
        x, y = (fw - w) / 2, 155 * k
        done = GOAL if party else trainer.count % GOAL
        cv2.rectangle(frame, (int(x), int(y)), (int(x + w), int(y + 8 * k)), (70, 70, 70), -1)
        cv2.rectangle(frame, (int(x), int(y)), (int(x + w * done / GOAL), int(y + 8 * k)), FACE[7], -1)
        if party:
            self._centred(frame, "SIX SEVEN!", fh * .5, (2.6 + 0.3 * math.sin(now * 14)) * k, FACE[6], 6)
        elif not trainer.hands:
            self._centred(frame, "hold both palms up and toss: six, seven, six, seven", fh * .5, 0.8 * k, (255, 255, 255))

    @staticmethod
    def _centred(frame, text, y, size, color, thick=1):
        (tw, _), _ = cv2.getTextSize(text, FONT, size, thick)
        at = (int((frame.shape[1] - tw) / 2), int(y))
        cv2.putText(frame, text, (at[0] + 2, at[1] + 2), FONT, size, (0, 0, 0), thick, cv2.LINE_AA)
        cv2.putText(frame, text, at, FONT, size, color, thick, cv2.LINE_AA)

    @staticmethod
    def _hands(frame, instrument, k):
        for hand in instrument.hands:
            pts = np.int32(hand.points)
            for a, b in BONES:
                cv2.line(frame, pts[a].tolist(), pts[b].tolist(), (40, 30, 225), max(1, round(2 * k)), cv2.LINE_AA)
            for p in pts:
                cv2.circle(frame, p.tolist(), max(2, round(5 * k)), (60, 255, 130), -1, cv2.LINE_AA)

    def _strings(self, frame, engine, now, k):
        glow = np.zeros_like(frame)
        core = np.zeros_like(frame)
        strings = engine.strings + ([engine.live] if engine.live else [])
        for i, s in enumerate(strings):
            self._string(glow, core, s, COLORS[i % len(COLORS)], now, k)
        self._sparks(core, now, k)
        if strings or self.sparks:        # blur at quarter size: same look, far cheaper
            h, w = frame.shape[:2]
            small = cv2.resize(glow, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
            small = cv2.GaussianBlur(small, (0, 0), 3.5 * k)
            frame = cv2.add(frame, cv2.resize(cv2.convertScaleAbs(small, alpha=1.6), (w, h)))
            frame = cv2.add(frame, core)
        for hand, bow in engine.bows.items():
            self._bow(frame, np.array(hand.pos), np.array(bow.tip), bow, k)
        for i, s in enumerate(strings):
            x, y = max(s.a, s.b)
            label = note_name(s.midi)
            if abs(s.tension - 1) > 0.03:
                label += f"  tension {s.tension:.2f}"
            self._text(frame, label, (x + 14 * k, y - 10 * k), 0.6 * k, COLORS[i % len(COLORS)])
        hint = ""
        if not strings:
            hint = "pinch with both hands and pull apart to stretch a string"
        elif engine.violin and not engine.bows and not engine.live:
            hint = "pinch to take the bow, then draw it across the string"
        if hint:
            (tw, _), _ = cv2.getTextSize(hint, FONT, 0.7 * k, 1)
            self._text(frame, hint, ((frame.shape[1] - tw) / 2, 90 * k), 0.7 * k, (255, 255, 255))
        return frame

    @staticmethod
    def _bow(frame, hand, tip, bow, k):
        along = (tip - hand) / max(np.linalg.norm(tip - hand), 1)
        side = np.array([-along[1], along[0]])
        start = hand - along * 25 * k
        u = np.linspace(0, 1, 24)[:, None]
        stick = start + (tip - start) * u + side * (13 - 6 * np.sin(np.pi * u)) * k

        def line(points, color, width):
            cv2.polylines(frame, [np.int32(points * 8)], False, color, max(1, round(width * k)), cv2.LINE_AA, 3)

        line(stick, (20, 35, 60), 9)
        line(stick, (50, 95, 165), 6)
        line(np.array([start, tip]), (235, 245, 250) if bow.touching else (160, 165, 170), 3)
        line(np.array([start + side * 13 * k, start]), (25, 25, 25), 10)     # frog
        line(np.array([tip + side * 13 * k, tip]), (50, 95, 165), 5)

    def _string(self, glow, core, s, color, now, k):
        a, b = np.array(s.a), np.array(s.b)
        length = max(s.length, 1)
        normal = np.array([-(b - a)[1], (b - a)[0]]) / length
        u = np.linspace(0, 1, 48)
        age = now - s.plucked_at
        energy = s.amp * math.exp(-2.2 * age)
        tight = min(max(s.tension, 0.4), 2.5)   # tight: thin, small, fast; slack: the opposite
        size = energy * min(26 * k, length * 0.07) / tight
        bowed = s.bow * min(15 * k, length * 0.05) / tight
        energy = max(energy, 0.7 * s.bow)
        peak = np.where(u < s.pluck_pos, u / max(s.pluck_pos, .05), (1 - u) / max(1 - s.pluck_pos, .05))
        early = math.exp(-9 * age)        # starts as a plucked corner, settles into a sine
        shape = early * np.clip(peak, 0, 1) + (1 - early) * np.sin(np.pi * u)
        shape = shape + 0.35 * np.sin(2 * np.pi * u) * math.cos(age * 71 * tight)
        # Under a bow the string is a corner that runs along it.
        corner = (now * 7 * tight) % 1
        swing = bowed * np.sin(np.pi * corner) * np.minimum(u / max(corner, .02), (1 - u) / max(1 - corner, .02))

        def path(offset):
            pts = a + (b - a) * u[:, None] + normal * offset[:, None]
            return [np.int32(pts * 8)]     # 3 fractional bits for smooth movement

        main = path(size * shape * math.cos(age * 47 * tight) + swing * math.cos(now * 53))
        cv2.polylines(glow, main, False, color, max(4, round((9 + 9 * energy) * k)), cv2.LINE_AA, 3)
        if energy > 0.03:                  # loose strands around a ringing string
            for _ in range(5):
                strand = path(size * shape * self.rng.uniform(-1.3, 1.3)
                              + bowed * np.sin(np.pi * u) * self.rng.uniform(-1, 1))
                cv2.polylines(core, strand, False, [c * 0.45 for c in color], 1, cv2.LINE_AA, 3)
        cv2.polylines(core, main, False, color, max(2, round(4 * k / tight)), cv2.LINE_AA, 3)
        cv2.polylines(core, main, False, (255, 255, 255), max(1, round(2 * k)), cv2.LINE_AA, 3)
        for x, y in np.int32([a, b]).tolist():
            r = round(9 * k)
            cv2.line(core, (x - r, y), (x + r, y), (255, 255, 255), 1, cv2.LINE_AA)
            cv2.line(core, (x, y - r), (x, y + r), (255, 255, 255), 1, cv2.LINE_AA)
            cv2.circle(glow, (x, y), r, color, -1)

    def _sparks(self, core, now, k):
        self.sparks = [p for p in self.sparks if now - p[4] < 0.5][-300:]
        for x, y, vx, vy, born in self.sparks:
            t = now - born
            px, py = x + vx * t * k, y + (vy * t + 300 * t * t) * k
            c = 255 * (1 - t / 0.5)
            cv2.circle(core, (int(px), int(py)), max(1, round(1.5 * k)), (c * .7, c * .9, c), -1, cv2.LINE_AA)

    @staticmethod
    def _text(frame, text, at, size, color):
        at = (int(at[0]), int(at[1]))
        cv2.putText(frame, text, (at[0] + 1, at[1] + 2), FONT, size, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(frame, text, at, FONT, size, color, 1, cv2.LINE_AA)

    def _panel(self, frame, instrument, fps, ms, k):
        fh, fw = frame.shape[:2]
        strings = instrument.name == "strings"
        low = strings or instrument.name == "piano"    # the piano hangs from the top, the drum sits below
        rows = 10 if strings else 4
        w, h, row = int(430 * k), int((72 + 19 * rows) * k), 19 * k
        x, y = fw - w, fh - h if low else 0
        frame[y:y + h, x:] = (frame[y:y + h, x:] * 0.15).astype(np.uint8)
        cv2.rectangle(frame, (x, y), (fw - 1, y + h - 1), (150, 150, 150), 1)
        if strings:
            info = f"{'violin' if instrument.violin else 'strings'} {len(instrument.strings)}   {instrument.scale_name}"
        elif instrument.name == "piano":
            info = f"keys {len(set(instrument.pressed.values()))}   from {note_name(instrument.low)}"
        elif instrument.name == "six-seven":
            info = f"goal {GOAL}"
        else:
            info = instrument.scale_name
        yellow, dim, white = (150, 240, 240), (150, 150, 150), (255, 255, 255)

        def put(text, dx, line, color):
            cv2.putText(frame, text, (int(x + dx * k), int(y + 18 * k + line * row)), FONT, 0.42 * k,
                        color, 1, cv2.LINE_AA)

        put("live tracking", 10, 0, white)
        put(f"{fps:.0f} fps  {ms:.0f} ms", 315, 0, (130, 255, 160))
        cv2.line(frame, (x, int(y + 26 * k)), (fw, int(y + 26 * k)), (150, 150, 150), 1)
        n = len(instrument.hands)
        put(f"hands {n}   points {21 * n}   {info}", 10, 1.2, yellow)
        for i, (left, right, bright) in enumerate(list(self.log)[-rows:]):
            put("> " + left, 10, 2.4 + i, yellow if bright else dim)
            put("-> " + right, 260, 2.4 + i, white if bright else dim)


def handle(events, renderer, synth, width):
    for kind, *args in events:
        if kind == "pinch":
            renderer.note(f"fingers touch, gap {args[0]:.2f}", "pinch")
        elif kind == "string":
            s, number = args
            renderer.note(f"let go, {s.length:.0f} px", f"string {number} is {note_name(s.midi)}")
        elif kind == "bend":
            renderer.note(f"stretch, tension {args[0].tension:.2f}", f"bend to {note_name(args[0].midi)}")
        elif kind == "bow":
            renderer.note("bow on the string", f"violin {note_name(args[0].midi)}", True)
        elif kind == "removed":
            renderer.note("let go, too short", "string removed")
        elif kind == "flick":
            renderer.note(f"flick {args[0]:.0f} px/s", f"play {note_name(args[1].midi)}", True)
        elif kind == "play":
            s, velocity, pos = args
            pan = (s.a[0] + (s.b[0] - s.a[0]) * pos) / width
            at = [u + (v - u) * pos for u, v in zip(s.a, s.b)]
            renderer.burst(at, velocity, s.plucked_at)
            synth.play(s.pitch, velocity, min(max(pan, 0.15), 0.85), id(s), s.tension)
        elif kind == "hit":
            name, midi, velocity, at, speed = args
            renderer.note(f"{'press' if name == 'piano' else 'tap'} {speed:.0f} px/s", f"play {note_name(midi)}", True)
            renderer.burst(at, velocity, time.perf_counter())
            synth.play(midi, velocity, min(max(at[0] / width, 0.15), 0.85), (name, midi), instrument=name)
        elif kind == "up":
            synth.release(tuple(args))
        elif kind == "toss":
            d, velocity, streak = args
            word = "six" if d.value == 6 else "seven"
            renderer.note(f"toss {d.value}, {d.speed:.0f} px/s", f"{word}!", True)
            renderer.burst((d.x, d.y - d.size), velocity, time.perf_counter())
            # The voice climbs one semitone every ten tosses in a row.
            synth.say(word, min(streak // 10, 7), velocity, min(max(d.x / width, 0.25), 0.75))
        elif kind == "goal":
            renderer.note(f"{args[0]} six-sevens", "goal!", True)
            for i, midi in enumerate((60, 64, 67, 72, 76)):
                synth.play(midi, 0.8, 0.2 + 0.15 * i, ("goal", midi), instrument="drum")
                renderer.burst((width * (i + 1) / 6, width * 0.25), 1, time.perf_counter())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="camera number (default 0)")
    args = parser.parse_args()
    if not MODEL.exists():
        sys.exit(f"Missing {MODEL.name}. See README.md for the download command.")

    sys.setswitchinterval(0.001)      # let the audio thread in quickly while a frame is processed
    print("Tuning strings...")
    synth = Synth(LOW, HIGH)
    synth.load_words()
    tracker = Tracker()
    camera = Camera(args.camera)
    first = camera.read()
    if first is None:
        sys.exit("No picture from the camera. On macOS allow your terminal under System Settings > "
                 "Privacy & Security > Camera, restart it, or try --camera 1.")
    height, width = first[0].shape[:2]
    strings, renderer = Engine(width), Renderer()
    players = {"strings": strings, "piano": Piano(width, height), "drum": TongueDrum(width, height),
               "six-seven": SixSeven(width, height)}
    tuned = (players["piano"], players["drum"])
    current = strings
    try:
        synth.start()
    except Exception as error:
        print(f"No sound: {error}")
    print("1 strings | 2 piano | 3 tongue drum | 4 six-seven | [ ] octave | s scale | f fingers | "
          "t tension | v violin | z undo | c clear | r reset | h hide panel | q quit")
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1280, 1280 * first[0].shape[0] // first[0].shape[1])

    fps, ms, last, last_tip = 30.0, 0.0, time.perf_counter(), 0.0
    try:
        while (got := camera.read()) is not None:
            frame, now = cv2.flip(got[0], 1), got[1]
            start = time.perf_counter()
            hands = tracker(frame, now)
            ms += 0.1 * ((time.perf_counter() - start) * 1000 - ms)
            handle(current.update(hands, now), renderer, synth, width)
            for s in strings.strings:     # ringing notes follow their string's length
                synth.bend(id(s), s.pitch, s.amp, s.tension)
            synth.bow({id(s): (s.pitch, s.bow, min(max((s.a[0] + s.b[0]) / 2 / width, 0.25), 0.75))
                       for s in strings.strings if s.bow > 0})
            if current.hands and now - last_tip > 1.5:
                last_tip, hand = now, current.hands[0]
                x, y = hand.points[INDEX_TIP]
                renderer.note(f"index tip {x / width:.3f}, {y / height:.3f}",
                              f"gap {hand.gap:.2f}" if current is strings else "tracking")
            shown = time.perf_counter()
            fps += 0.1 * (1 / max(shown - last, 1e-3) - fps)
            last = shown
            cv2.imshow(WINDOW, renderer.draw(frame, current, shown, fps, ms))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in tuple(map(ord, "1234")):
                chosen = players[MODES[key - ord("1")]]
                if chosen is not current:
                    handle(current.leave(), renderer, synth, width)
                    current = chosen
            elif key in (ord("["), ord("]")) and current in tuned:
                handle(current.shift(1 if key == ord("]") else -1), renderer, synth, width)
            elif key == ord("s") and hasattr(current, "scale_name"):
                names = list(SCALES)
                name = names[(names.index(current.scale_name) + 1) % len(names)]
                if current is strings:
                    strings.set_scale(name)
                else:
                    current.scale_name = name
            elif key == ord("h"):
                renderer.show_panel = not renderer.show_panel
            elif key == ord("f"):
                everyone = not current.all_fingers
                for player in players.values():
                    player.all_fingers = everyone
                renderer.note("fingers", "all five" if everyone else "index only")
            elif current is players["six-seven"] and key == ord("r"):
                current.reset()
            elif current is strings and key == ord("c"):
                strings.clear()
            elif current is strings and key == ord("z"):
                strings.undo()
            elif current is strings and key == ord("v"):
                strings.violin = not strings.violin
                renderer.note("strings are now", "a violin" if strings.violin else "plucked", True)
            elif current is strings and key == ord("t"):
                strings.set_elastic(not strings.elastic)
                renderer.note("stretching a string", "higher" if strings.elastic else "lower")
        else:
            print("The camera stopped sending pictures.")
    except KeyboardInterrupt:
        pass
    finally:
        camera.close()
        synth.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
