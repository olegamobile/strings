"""Run: .venv/bin/python -m unittest"""
import unittest

import numpy as np

from engine import Engine, length_to_midi, note_name, SCALES
from instruments import Piano, TongueDrum
from sixseven import SixSeven
from synth import RATE, Synth, render, render_drum, render_piano


def hand(x, y, pinch):
    """21 points with the index tip at (x, y); hand size 100 px."""
    p = [(x, y + 150)] * 21
    p[9] = (x, y + 50)
    p[8] = (x, y)
    p[4] = (x + (10 if pinch else 90), y)
    return p


class Player:
    def __init__(self, width=1280):
        self.e, self.t, self.log = Engine(width), 0.0, []

    def frame(self, *hands, n=1):
        for _ in range(n):
            self.t += 1 / 30
            self.log += self.e.update(list(hands), self.t)

    def stretch(self, x1=400, x2=900, y=300):
        self.frame(hand(600, y, 1), hand(700, y, 1), n=3)
        for i in range(1, 11):
            f = i / 10
            self.frame(hand(600 + (x1 - 600) * f, y, 1), hand(700 + (x2 - 700) * f, y, 1))
        self.frame(hand(x1, y, 1), hand(x2, y, 1), n=15)
        self.frame(hand(x1, y, 0), hand(x2, y, 0), n=15)

    def kinds(self, kind):
        return [e for e in self.log if e[0] == kind]


class Gestures(unittest.TestCase):
    def test_stretch_makes_one_string_where_released(self):
        p = Player(); p.stretch()
        self.assertEqual(len(p.e.strings), 1)
        self.assertAlmostEqual(p.e.strings[0].a[0], 405, delta=3)
        self.assertAlmostEqual(p.e.strings[0].b[0], 905, delta=3)
        self.assertEqual(p.kinds("flick"), [])

    def test_flick_plays_and_slow_move_does_not(self):
        p = Player(); p.stretch(); p.frame(n=12)
        for y in range(200, 420, 4): p.frame(hand(650, y, 0))      # 120 px/s
        self.assertEqual(p.kinds("flick"), [])
        for y in (420, 360, 280, 200): p.frame(hand(650, y, 0))
        self.assertEqual(len(p.kinds("flick")), 1)

    def test_flick_beside_or_pinched_is_silent(self):
        p = Player(); p.stretch(); p.frame(n=12)
        for y in (420, 360, 280, 200): p.frame(hand(1100, y, 0))
        p.frame(n=12)
        p.frame(hand(650, 420, 1), n=4)
        for y in (360, 280, 200): p.frame(hand(650, y, 1))
        self.assertEqual(p.kinds("flick"), [])

    def test_short_string_is_dropped(self):
        p = Player(); p.stretch(620, 680)
        self.assertEqual(p.e.strings, [])

    def test_grab_end_retunes_and_shrinking_removes(self):
        p = Player(); p.stretch(); p.frame(n=12)
        before = p.e.strings[0].midi
        p.frame(hand(900, 300, 1), n=4)
        for x in range(900, 640, -20): p.frame(hand(x, 300, 1))
        p.frame(hand(640, 300, 0), n=4)
        self.assertLess(p.e.strings[0].midi, before)      # slack is lower
        self.assertEqual(p.e.strings[0].pitch % 1, 0)     # settled on a note
        p.frame(n=12)
        p.frame(hand(640, 300, 1), n=4)
        for x in range(640, 440, -20): p.frame(hand(x, 300, 1))
        p.frame(hand(440, 300, 0), n=4)
        self.assertEqual(p.e.strings, [])

    def test_play_while_stretching(self):
        for pick in (0, 1):               # open hand, or pinched as if holding a pick
            p = Player(); p.stretch(400, 700); p.frame(n=12)
            p.frame(hand(700, 300, 1), n=4)
            y, step, pitches = 200, 40, []
            for x in range(700, 1100, 8):
                y += step
                if not 200 <= y <= 400: step = -step
                p.frame(hand(x, 300, 1), hand(500, y, pick))
                pitches.append(p.e.strings[0].pitch)
            self.assertGreater(len(p.kinds("flick")), 5)
            self.assertEqual(len(p.e.strings), 1)
            self.assertGreater(pitches[-1] - pitches[0], 10)
            self.assertLess(max(np.abs(np.diff(pitches))), 1)     # smooth slide

    def test_other_hand_keeps_hold_of_new_string(self):
        p = Player()
        p.frame(hand(400, 300, 1), hand(800, 300, 1), n=6)
        p.frame(hand(400, 300, 0), hand(800, 300, 1), n=4)
        before = p.e.strings[0].pitch
        for x in range(800, 1000, 20): p.frame(hand(400, 300, 0), hand(x, 300, 1))
        self.assertGreater(p.e.strings[0].pitch, before + 2)

    def test_non_elastic_mode_is_lower_when_longer(self):
        p = Player(); p.stretch(400, 700); p.frame(n=12); p.e.set_elastic(False)
        before = p.e.strings[0].pitch
        p.frame(hand(700, 300, 1), n=4)
        for x in range(700, 1000, 20): p.frame(hand(x, 300, 1))
        self.assertLess(p.e.strings[0].pitch, before - 2)

    def test_lost_hands_release_string(self):
        p = Player()
        p.frame(hand(400, 300, 1), hand(900, 300, 1), n=6)
        p.frame(n=15)
        self.assertEqual(len(p.e.strings), 1)
        self.assertIsNone(p.e.live)

    def test_hand_order_swap(self):
        p = Player()
        a, b = hand(400, 300, 1), hand(900, 300, 1)
        for _ in range(6): p.frame(a, b); p.frame(b, a)
        self.assertAlmostEqual(p.e.live.length, 500, delta=1)

    def test_other_resolution(self):
        p = Player(640); p.frame(hand(100, 200, 1), hand(381.5, 200, 1), n=6)
        self.assertEqual(note_name(p.e.live.midi), "G3")


def fingers(**tips):
    """A hand resting high up, with chosen fingertips at given points."""
    p = [(640, 300)] * 21
    names = dict(thumb=4, index=8, middle=12, ring=16, pinky=20)
    for name, at in tips.items():
        p[names[name]] = at
    return p


def below(**tips):
    """The same hand mirrored vertically: resting under the piano, which is at the top."""
    return [(x, 720 - y) for x, y in fingers(**tips)]


class Keys(unittest.TestCase):
    def play(self, instrument, *hands):
        out = []
        for h in hands:
            self.t = getattr(self, "t", 0) + 1 / 30
            out += instrument.update([h] if h else [], self.t)
        return [(e[0], note_name(e[2])) for e in out]

    def test_every_finger_strums_strings(self):
        for tip in ("thumb", "index", "middle", "ring", "pinky"):
            p = Player(); p.stretch(); p.frame(n=12)
            for y in (420, 360, 280, 200): p.frame(fingers(**{tip: (650, y), "index": (900, 100)} if tip != "index" else {tip: (650, y)}))
            self.assertGreaterEqual(len(p.kinds("flick")), 1, tip)

    def test_chord_with_separate_below(self):
        up = dict(index=(45, 400), middle=(228, 400), ring=(411, 400))
        down = {k: (x, 520) for k, (x, _) in up.items()}
        got = self.play(Piano(1280, 720), below(**up), below(**down), below(**down), below(**up))
        self.assertEqual(sorted(got), sorted([("hit", n) for n in ("C3", "E3", "G3")] + [("up", n) for n in ("C3", "E3", "G3")]))

    def test_black_key_stays_black_when_pressed_deep(self):
        got = self.play(Piano(1280, 720), *(below(index=(91, y)) for y in (380, 450, 520, 640, 700)))
        self.assertEqual(got, [("hit", "Db3")])

    def test_jitter_does_not_repeat_and_slide_does(self):
        piano = Piano(1280, 720)
        got = self.play(piano, *(below(index=(45, y)) for y in (400, 480, 470, 480, 470)))
        self.assertEqual(got, [("hit", "C3")])
        got = self.play(piano, below(index=(45, 650)), below(index=(137, 650)))
        self.assertEqual(got, [("up", "C3"), ("hit", "D3")])

    def test_finger_appearing_on_key_is_silent_and_lost_hand_releases(self):
        piano = Piano(1280, 720)
        self.assertEqual(self.play(piano, below(index=(45, 600)), below(index=(45, 600))), [])
        got = self.play(piano, below(index=(45, 400)), below(index=(45, 520)), *[None] * 12)
        self.assertEqual(got, [("hit", "C3"), ("up", "C3")])

    def test_all_piano_keys_can_be_reached(self):
        piano = Piano(1280, 720); names = set()
        for note, (l, _, r, _, _) in piano.rects.items():
            x = (l + r) / 2
            names |= set(self.play(piano, below(index=(x, 400)), below(index=(x, 500)), below(index=(x, 400))))
        self.assertEqual(len([n for n in names if n[0] == "hit"]), 24)

    def test_piano_is_at_the_top(self):
        rects = Piano(1280, 720).rects.values()
        self.assertLess(max(bottom for _, _, _, bottom, _ in rects), 360)

    def test_drum_tap_rings_once_where_it_stops(self):
        drum = TongueDrum(1280, 720)
        ys = (300, 340, 390, 435, 440, 440, 400, 340)
        self.assertEqual(self.play(drum, *(fingers(index=(640, y)) for y in ys)), [("hit", "G3")])
        self.assertEqual(self.play(drum, *(fingers(index=(640, y)) for y in range(340, 460, 5))), [])
        self.assertEqual(self.play(drum, *(fingers(index=(60, y)) for y in ys)), [])

    def test_drum_two_fingers(self):
        drum = TongueDrum(1280, 720); ys = (340, 390, 435, 437)
        got = self.play(drum, *(fingers(index=(640, y), pinky=(940, y)) for y in ys))
        self.assertEqual(len(set(got)), 2)

    def test_leave_releases_keys(self):
        piano = Piano(1280, 720)
        self.play(piano, below(index=(45, 400)), below(index=(45, 520)))
        self.assertEqual(len(piano.leave()), 1)
        self.assertEqual(piano.pressed, {})


class Juggling(unittest.TestCase):
    """Hands move as sine waves, like the real gesture."""

    def run_hands(self, seconds, phase=np.pi, hz=1.5, size=60, trainer=None, only=None):
        t0 = getattr(self, "t", 0.0)
        g, log = trainer or SixSeven(1280, 720), []
        for i in range(int(seconds * 30)):
            a = 2 * np.pi * hz * i / 30
            hands = [[(400, 450 + size * np.cos(a))] * 21, [(880, 450 + size * np.cos(a + phase))] * 21]
            self.t = t0 + i / 30
            log += g.update(hands if only is None else [hands[only]], self.t)
        self.t += 1 / 30
        return g, log

    def test_alternating_hands_count(self):
        for hz in (1, 1.5, 2.2):
            self.t = 0.0
            g, log = self.run_hands(10, hz=hz)
            values = [e[1].value for e in log if e[0] == "toss"]
            self.assertAlmostEqual(g.count, 10 * hz, delta=2)
            self.assertTrue(all(a != b for a, b in zip(values, values[1:])))
            self.assertEqual(g.streak, len(values))
            self.assertAlmostEqual(g.tempo, 60 * hz, delta=6 * hz)

    def test_together_or_one_hand_does_not_count(self):
        self.assertEqual(self.run_hands(5, phase=0)[0].count, 0)
        g, log = self.run_hands(5, only=0)
        self.assertEqual(g.count, 0)
        self.assertEqual({e[1].value for e in log if e[0] == "toss"}, {6})

    def test_small_shaking_is_ignored(self):
        self.assertEqual(self.run_hands(4, size=8, hz=3)[1], [])

    def test_digit_flies_and_lands(self):
        g, _ = self.run_hands(1.2)
        top = 0
        for _ in range(40):
            self.t += 1 / 30
            g.update([[(400, 450)] * 21, [(880, 450)] * 21], self.t)
            top = max(top, *(d.height for d in g.digits))
        self.assertGreater(top, 40)
        self.assertTrue(all(not d.flying and d.height == 0 and d.spin == 0 for d in g.digits))

    def test_digit_is_in_hand_on_every_upswing(self):
        for hz in (1, 2, 3, 4):
            g, flew = SixSeven(1280, 720), 0
            for i in range(150):
                a = 2 * np.pi * hz * i / 30
                ys = [450 + 60 * np.cos(a), 450 - 60 * np.cos(a)]
                g.update([[(x, y)] * 21 for x, y in zip((400, 880), ys)], i / 30)
                for d, up in zip(g.digits, (np.sin(a), -np.sin(a))):
                    flew += d.flying
                    if up > 0.95:         # middle of the swing upwards
                        self.assertEqual(d.height, 0, hz)
            self.assertGreater(flew, 30)

    def test_sides_pause_and_goal(self):
        g, _ = self.run_hands(1)
        self.assertLess(g.digits[0].x, g.digits[1].x)
        for _ in range(60):
            self.t += 1 / 30
            g.update([], self.t)
        self.assertEqual((g.streak, g.digits[0].hand), (0, None))
        g.reset()
        g, log = self.run_hands(48, trainer=g)
        self.assertEqual([e[1] for e in log if e[0] == "goal"], [67])


class Violin(unittest.TestCase):
    def ready(self, **size):
        p = Player(); p.stretch(400, 800); p.frame(n=12); p.e.violin = True
        return p

    def draw_bow(self, p, *others, x=600, amp=80, hz=1.0, frames=60):
        levels = []
        for i in range(frames):
            y = 480 + amp * np.sin(2 * np.pi * hz * i / 30)
            p.frame(hand(x, y, 1), *(o(i) if callable(o) else o for o in others))
            levels.append(p.e.strings[0].bow)
        return np.array(levels[8:])

    def test_moving_bow_sounds_still_bow_is_silent(self):
        p = self.ready()
        slow, fast = self.draw_bow(p, amp=30), self.draw_bow(p, amp=130)
        self.assertGreater(np.median(fast), np.median(slow) + 0.15)
        self.assertGreater(np.mean(fast > 0), 0.8)
        self.assertEqual(self.draw_bow(p, amp=0)[10:].max(), 0)
        self.assertEqual(len(p.e.strings), 1)
        self.assertEqual(p.kinds("flick"), [])

    def test_beside_the_string_or_open_hand_is_silent(self):
        p = self.ready()
        self.assertEqual(self.draw_bow(p, x=1000).max(), 0)
        p = self.ready()
        for y in (500, 400, 300, 200, 300, 400): p.frame(hand(600, y, 0))
        self.assertEqual((p.e.strings[0].bow, p.kinds("flick")), (0, []))

    def test_bow_while_other_hand_stretches(self):
        p = self.ready(); before = p.e.strings[0].pitch
        p.frame(hand(600, 480, 1), n=20)
        p.frame(hand(600, 480, 1), hand(800, 300, 1), n=4)       # late pinch grabs the end
        levels = self.draw_bow(p, lambda i: hand(800 + 4 * i, 300, 1))
        self.assertEqual((len(p.e.strings), p.e.live), (1, None))
        self.assertGreater(p.e.strings[0].pitch, before + 5)
        self.assertGreater(np.mean(levels > 0), 0.8)

    def test_late_pinch_elsewhere_makes_no_string_but_together_does(self):
        p = self.ready()
        p.frame(hand(600, 480, 1), n=20)
        p.frame(hand(600, 480, 1), hand(1100, 600, 1), n=5)
        self.assertIsNone(p.e.live)
        p.frame(n=12); p.frame(hand(600, 600, 1), hand(900, 600, 1), n=5)
        self.assertIsNotNone(p.e.live)

    def test_lost_hand_undo_and_leave_stop_the_sound(self):
        for stop in (lambda p: p.frame(n=12), lambda p: p.e.leave(), lambda p: (p.e.undo(), p.frame(hand(600, 480, 1)))):
            p = self.ready(); self.draw_bow(p); stop(p)
            self.assertTrue(all(s.bow == 0 for s in p.e.strings))

    def test_sound_sustains_in_tune_and_stops(self):
        s = Synth(55, 72, ["strings"])
        def run(blocks, state): return np.concatenate([(s.bow(state), s.mix(256))[1] for _ in range(blocks)])
        y = run(600, {1: (69, .8, .5)})[:, 0]
        rms = [np.sqrt(np.mean(c ** 2)) for c in np.array_split(y[20000:], 10)]
        self.assertGreater(min(rms), 0.03); self.assertLess(max(rms) / min(rms), 1.5)
        self.assertLessEqual(np.abs(y).max(), 0.851)
        part, size = y[40000:40000 + 65536], 1 << 19
        spec = np.abs(np.fft.rfft(part * np.hanning(len(part)), size))
        lo, hi = int(420 * size / RATE), int(460 * size / RATE)
        centre = (np.arange(lo, hi) * spec[lo:hi] ** 2).sum() / (spec[lo:hi] ** 2).sum() * RATE / size
        self.assertLess(abs(1200 * np.log2(centre / 440)), 10)
        glide = run(200, {1: (62, .8, .5)})[:, 0]
        self.assertLess(np.abs(np.diff(glide)).max(), 1.5 * np.abs(np.diff(y)).max())
        run(900, {})
        self.assertEqual(s.voices, [])
        self.assertLess(np.abs(s.mix(256)).max(), 1e-3)


class Sound(unittest.TestCase):
    def test_words_are_loud_and_start_at_once(self):
        s = Synth(60, 60, ["drum"]); s.load_words()
        for word in ("six", "seven"):
            x = np.abs(s.samples[word].astype(float)).max(1) / 32767
            self.assertGreater(x[:RATE // 20].max(), 0.1)
            s.say(word, 0, 1, .5)
        self.assertLessEqual(max(np.abs(s.mix(256)).max() for _ in range(200)), 0.851)

    def test_piano_and_drum_are_in_tune(self):
        for make in (render_piano, render_drum):
            for midi in (43, 60, 84):
                y = make(midi)[1].mean(1)[RATE // 10:][:RATE * 2]
                f, size = 440 * 2 ** ((midi - 69) / 12), 1 << 19
                spec = np.abs(np.fft.rfft(y * np.hanning(len(y)), size))
                lo, hi = int(f * .94 * size / RATE), int(f * 1.06 * size / RATE)
                got = (lo + spec[lo:hi].argmax()) * RATE / size
                self.assertLess(abs(1200 * np.log2(got / f)), 6)

    def test_big_chords_are_clean(self):
        """The output is the plain sum of notes times a slow gain: no clipping, no clicks."""
        for name in ("strings", "piano", "drum"):
            s = Synth(55, 66, [name]); raw = []
            limit = s._limit
            s._limit = lambda block: (raw.append(block.copy()), limit(block))[1]
            out = []
            for i in range(120):
                if i % 40 == 0:
                    for m in range(55, 67): s.play(m, 1, .5, m, instrument=name)
                out.append(s.mix(256))
            raw, out = np.concatenate(raw[:-1])[:, 0], np.concatenate(out[1:])[:, 0]
            self.assertGreater(np.abs(raw).max(), 1)          # would have clipped
            self.assertLessEqual(np.abs(out).max(), 0.851)
            loud = np.abs(raw) > 0.05
            gain = out[loud] / raw[loud]
            self.assertLess(np.abs(np.diff(gain)).max(), 0.02)

    def test_replaced_notes_fade_smoothly_in_tiny_blocks(self):
        s = Synth(57, 57, ["strings"]); s.play(57, 1, .5, 1)
        for _ in range(400): s.mix(15)
        s.voices[0].fading = True
        gone = 0
        while s.voices: s.mix(15); gone += 15
        self.assertAlmostEqual(gone / RATE, 0.01, delta=0.001)

    def test_too_many_notes_fade_out_oldest(self):
        s = Synth(57, 57, ["strings"])
        for i in range(40): s.play(57, 1, .5, i)
        self.assertEqual(sum(not v.fading for v in s.voices), 24)
        s.mix(512)
        self.assertEqual(len(s.voices), 24)

    def test_piano_release_damps(self):
        s = Synth(60, 60, ["piano"]); s.play(60, 1, .5, "x", instrument="piano")
        for _ in range(20): s.mix(512)
        s.release("x")
        for _ in range(110): s.mix(512)
        self.assertEqual(s.voices, [])

    def test_pitch_mapping(self):
        self.assertEqual(note_name(length_to_midi(563, SCALES["C minor"])), "G3")
        self.assertEqual(note_name(length_to_midi(281.5, SCALES["C minor"])), "G4")

    def test_rendered_notes_are_in_tune(self):
        for midi in (36, 55, 69, 84, 96):
            y = render(midi, 1.0).mean(1)[RATE // 10:]
            self.assertTrue(np.isfinite(y).all())
            f = 440 * 2 ** ((midi - 69) / 12)
            size = 1 << 20
            spec = np.abs(np.fft.rfft(y[:RATE * 2] * np.hanning(RATE * 2), size))
            lo, hi = int(f * .94 * size / RATE), int(f * 1.06 * size / RATE)
            got = (lo + spec[lo:hi].argmax()) * RATE / size
            self.assertLess(abs(1200 * np.log2(got / f)), 6, note_name(midi))

    def test_ringing_note_bends_without_clicks(self):
        s = Synth(57, 57, ["strings"]); s.play(57, 1, .5, 1)
        out = [s.mix(512) for _ in range(40)]
        plain = max(np.abs(np.diff(o[:, 0])).max() for o in out[10:])
        s.bend(1, 60, 1, 1.2)
        after = [s.mix(512) for _ in range(90)]
        y = np.concatenate(out[-1:] + after)
        self.assertLess(np.abs(np.diff(y[:, 0])).max(), plain * 1.5)
        tail = y[-32768:, 0]; size = 1 << 19
        spec = np.abs(np.fft.rfft(tail * np.hanning(len(tail)), size))
        f = 440 * 2 ** ((60 - 69) / 12)
        lo, hi = int(f * .9 * size / RATE), int(f * 1.1 * size / RATE)
        got = (lo + spec[lo:hi].argmax()) * RATE / size
        self.assertLess(abs(1200 * np.log2(got / f)), 8)

    def test_voices_end(self):
        s = Synth(57, 57, ["strings"]); s.play(57, 1, .5, 1); s.play(57, 1, .5, 1)
        s.mix(512); self.assertEqual(len(s.voices), 1)
        for _ in range(320): s.mix(512)
        self.assertEqual(s.voices, [])


if __name__ == "__main__":
    unittest.main()
