"""Strings (Karplus-Strong), piano and tongue drum (additive), pre-rendered and mixed live."""
import shutil
import subprocess
import threading
import wave
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np

RATE = 44100
SECONDS = 3.5
BLOCK = 256               # samples per callback (6 ms); tiny blocks starve when many notes ring
FADE = 0.01               # s to silence a note that is replaced
MAX_VOICES = 24
CEILING = 0.85            # loudest output; chords are turned down smoothly to stay under it


def render(midi, bright):
    """One stereo string pluck. bright 0..1 sets how sharp the attack is."""
    freq = 440 * 2 ** ((midi - 69) / 12)
    n = int(RATE / freq - 0.5)
    period = n + 0.5                      # the averaging filter adds half a sample
    total = int(SECONDS * RATE)
    size = int(total * period * freq / RATE) + n + 2
    rng = np.random.default_rng(midi)
    burst = rng.uniform(-1, 1, n)
    spectrum = np.fft.rfft(burst)
    h = np.arange(len(spectrum))
    spectrum *= np.exp(-h * freq / (1500 + 5000 * bright)) * np.abs(np.sin(np.pi * h * 0.18))
    burst = np.fft.irfft(spectrum, n)

    y = np.zeros(size + n)
    y[1:n + 1] = burst
    y[0] = burst[-1]
    loss = 10 ** (-3 / (freq * (1.5 + 2.5 * min(1, 200 / freq))))   # time to fall by 60 dB
    for i in range(n + 1, size, n):       # one period at a time, vectorised
        m = min(n, size - i)
        y[i:i + m] = loss * 0.5 * (y[i - n:i - n + m] + y[i - n - 1:i - n - 1 + m])
    # Resample from the whole-sample period to the exact pitch.
    dry = np.interp(np.arange(total) * period * freq / RATE, np.arange(size), y[:size])

    return in_room(dry)


@lru_cache(None)
def rooms(fft):
    """Spectra of a small room, one per ear."""
    t = np.arange(int(0.9 * RATE)) / RATE
    noise = [np.random.default_rng(ch).normal(size=len(t)) * np.exp(-6 * t) for ch in range(2)]
    return [np.fft.rfft(np.convolve(n, np.ones(6) / 6, "same"), fft) for n in noise]


def in_room(dry):
    """Mono to stereo with a little reverb and a clean ending."""
    total = len(dry)
    fft = 1 << int(np.ceil(np.log2(total + RATE)))
    spec = np.fft.rfft(dry, fft)
    out = np.empty((total, 2), np.float32)
    for ch, room in enumerate(rooms(fft)):
        wet = np.fft.irfft(spec * room, fft)[:total]
        out[:, ch] = dry / np.abs(dry).max() + 0.22 * wet / np.abs(wet).max()
    fade = int(0.3 * RATE)
    out[-fade:] *= np.linspace(1, 0, fade)[:, None]
    return out * 0.4


def additive(partials, knock):
    """Soft and hard versions of a struck note.

    partials: (frequency, soft level, hard level, seconds to fall to 1/e).
    knock: loudness of the short noise of the strike.
    """
    t = np.arange(int(SECONDS * RATE), dtype=np.float32) / RATE
    layers = [np.zeros_like(t), np.zeros_like(t)]
    for f, soft, hard, tau in partials:
        # Fast first decay, slower tail, as in real struck instruments.
        wave = np.sin(np.float32(2 * np.pi * f) * t)
        wave *= 0.7 * np.exp(-t / np.float32(tau)) + 0.3 * np.exp(-t / np.float32(3 * tau))
        layers[0] += soft * wave
        layers[1] += hard * wave
    attack = np.minimum(t / 0.002, 1)
    noise = np.convolve(np.random.default_rng(1).normal(size=2000), np.ones(12) / 12, "same")
    noise *= np.exp(-np.arange(2000) / 350)
    for layer, level in zip(layers, (0.3 * knock, knock)):
        layer *= attack
        layer /= np.abs(layer).max()
        layer[:2000] += level * noise
    return tuple(in_room(layer) for layer in layers)


def render_strings(midi):
    return render(midi, 0.0), render(midi, 1.0)


def render_piano(midi):
    f = 440 * 2 ** ((midi - 69) / 12)
    stiff = 0.0003 * 2 ** ((midi - 60) / 14)      # real piano strings run slightly sharp up high
    partials = []
    for n in range(1, 25):
        fn = n * f * np.sqrt((1 + stiff * n * n) / (1 + stiff))
        if fn > 10000:
            break
        level = (abs(np.sin(np.pi * n / 8)) + 0.05) / n
        partials.append((fn, level * np.exp(-n * f / 1400), level * np.exp(-n * f / 5000),
                         1.1 * (262 / f) ** 0.6 / (1 + 0.15 * (n - 1))))
    return additive(partials, 0.12)


def render_drum(midi):
    f = 440 * 2 ** ((midi - 69) / 12)
    return additive([(f, 1, 1, 1.1), (2 * f, .22, .4, .6), (3 * f, .05, .16, .35),
                     (5.4 * f, .01, .1, .06)], 0.08)


SOUNDS = Path(__file__).with_name("sounds")


def spoken(word, bass):
    """A spoken word over a bass hit, from sounds/<word>.wav.

    The file is made once with the macOS voice; replace it with your own recording if you like.
    """
    path = SOUNDS / f"{word}.wav"
    if not path.exists() and shutil.which("say"):
        SOUNDS.mkdir(exist_ok=True)
        subprocess.run(["say", "-v", "Samantha", "-r", "210", "-o", str(path),
                        "--data-format=LEI16@44100", f"{word}!"], check=False, timeout=20)
    t = np.arange(int(1.0 * RATE)) / RATE
    out = 0.55 * np.sin(2 * np.pi * (bass * t + 6 * (1 - np.exp(-t * 28)) / 2)) * np.exp(-t * 6)
    out *= np.minimum(t / 0.002, 1)
    try:
        with wave.open(str(path)) as f:
            if f.getsampwidth() != 2:
                raise ValueError("only 16-bit WAV files work")
            data = np.frombuffer(f.readframes(f.getnframes()), np.int16).astype(float)
            data = data.reshape(-1, f.getnchannels()).mean(1)
            data = np.interp(np.arange(0, len(data), f.getframerate() / RATE), np.arange(len(data)), data)
        heard = np.flatnonzero(np.abs(data) > 0.03 * np.abs(data).max())
        data = data[heard[0]:heard[-1] + 1][:len(out)]    # no silence before the word
        out[:len(data)] += 1.1 * data / np.abs(data).max()
    except (OSError, ValueError, IndexError, wave.Error) as error:
        print(f"No voice for '{word}' ({error}); using the bass hit only.")
    return in_room(np.append(out, np.zeros(RATE // 2)))


RENDERERS = {"strings": render_strings, "piano": render_piano, "drum": render_drum}


class Voice:
    """One ringing pluck. Its speed (pitch) and brightness can change while it sounds."""

    def __init__(self, note, soft, hard, pitch, bright, gains, owner):
        self.note, self.soft, self.hard, self.gains, self.owner = note, soft, hard, gains, owner
        self.pos, self.fading = 0.0, False
        self.level, self.released = 1.0, False
        self.fade = 1.0
        self.rate = self.rate_target = 2 ** ((pitch - note) / 12)
        self.bright = self.bright_target = bright

    def bend(self, pitch, bright):
        self.rate_target, self.bright_target = 2 ** ((pitch - self.note) / 12), bright

    def next(self, frames):
        """Next block, or None when finished. Glides to the targets over about 30 ms."""
        ease = 1 - np.exp(-frames / (0.03 * RATE))
        rate = self.rate + (self.rate_target - self.rate) * ease
        bright = self.bright + (self.bright_target - self.bright) * ease
        steps = np.linspace(self.rate, rate, frames + 1)[1:]
        at = self.pos + np.cumsum(steps) - steps[0]
        self.pos = at[-1] + rate
        mix = np.linspace(self.bright, bright, frames, dtype=np.float32)[:, None]
        self.rate, self.bright = rate, bright
        i = at.astype(np.int64)
        if i[-1] + 1 >= len(self.soft):
            return None
        f = (at - i).astype(np.float32)[:, None]
        start, end = i[0], i[-1] + 2
        i -= start
        soft, hard = self.soft[start:end], self.hard[start:end]
        a = soft[i] * (1 - f) + soft[i + 1] * f
        b = hard[i] * (1 - f) + hard[i + 1] * f
        out = (a * (1 - mix) + b * mix) * self.gains / 32767
        if self.released:                 # damper: the note dies away in about half a second
            end = self.level * np.exp(-frames / (0.16 * RATE))
            out *= np.linspace(self.level, end, frames, dtype=np.float32)[:, None]
            self.level = end
            if end < 0.002:
                self.fading = True
        if self.fading:                   # fixed time, however small the block is
            ramp = self.fade - np.arange(1, frames + 1, dtype=np.float32) / (FADE * RATE)
            out *= np.maximum(ramp, 0)[:, None]
            self.fade = float(ramp[-1])
        return out


TABLE = 2048


def violin_tables(low, high):
    """One cycle of a bowed string per note, soft and hard, shaped by a violin body."""
    tables = {}
    for midi in range(low, high + 2):
        f = 440 * 2 ** ((midi - 69) / 12)
        n = np.arange(1, max(2, min(int(9000 / f), 90) + 1))
        hz = n * f
        body = 0.35 + sum(g * np.exp(-(np.log2(hz / c) / w) ** 2) for c, g, w in (
            (280, .8, .3), (480, 1.0, .3), (1100, .6, .4), (2700, .9, .5)))
        pair = []
        for cut in (1500, 5000):          # slow bow is mellow, fast bow is bright
            spectrum = np.zeros(TABLE // 2 + 1, complex)
            spectrum[n] = -1j * body / n * np.exp(-hz / cut)
            wave = np.fft.irfft(spectrum, TABLE)
            wave /= np.sqrt(np.mean(wave ** 2))
            pair.append(np.append(wave, wave[0]).astype(np.float32))
        tables[midi] = pair
    return tables


class BowVoice:
    """A note that sounds for as long as the bow moves."""

    def __init__(self, tables, owner, pitch, pan):
        self.tables, self.owner = tables, owner
        self.pitch = self.pitch_target = pitch
        self.pan, self.level, self.target = pan, 0.0, 0.0
        self.phase, self.age, self.hiss = 0.0, 0.0, 0.0
        self.fading, self.released, self.fade = False, False, 1.0
        self.rng = np.random.default_rng()

    def next(self, frames):
        sec = frames / RATE
        target = 0.0 if self.fading else self.target
        level = self.level + (target - self.level) * (1 - np.exp(-sec / (0.045 if target > self.level else 0.09)))
        if target == 0 and level < 0.001:
            return None
        pitch = self.pitch + (self.pitch_target - self.pitch) * (1 - np.exp(-sec / 0.03))
        t = self.age + np.arange(1, frames + 1) / RATE
        vibrato = 0.13 * np.minimum(np.maximum(t - 0.25, 0) / 0.5, 1) * np.sin(2 * np.pi * 5.6 * t)
        notes = np.linspace(self.pitch, pitch, frames + 1)[1:] + vibrato
        phase = self.phase + np.cumsum(440 * 2 ** ((notes - 69) / 12) / RATE)
        self.phase = phase[-1] % 1
        at = (phase % 1) * TABLE
        i = at.astype(np.int64)
        f = (at - i).astype(np.float32)
        loud = np.linspace(self.level, level, frames + 1, dtype=np.float32)[1:]
        note = min(max(int(pitch), min(self.tables)), max(self.tables) - 1)
        lean = np.clip(np.linspace(self.pitch, pitch, frames + 1, dtype=np.float32)[1:] - note, 0, 1)
        out = 0
        for table, share in ((self.tables[note], 1 - lean), (self.tables[note + 1], lean)):
            soft, hard = (w[i] * (1 - f) + w[i + 1] * f for w in table)
            out = out + share * (soft * (1 - loud) + hard * loud)
        noise = self.rng.normal(size=frames + 3).astype(np.float32)
        out = (out + 0.05 * (noise[3:] + noise[2:-1] + noise[1:-2] + noise[:-3])) * loud * 0.17
        self.pitch, self.level = pitch, level
        self.age += sec
        angle = self.pan * np.pi / 2
        return out[:, None] * np.array([np.cos(angle), np.sin(angle)], np.float32) * 1.4


class Room:
    """Light live reverb for bowed notes (plucked ones have theirs built in)."""

    DELAYS = ((1237, 1481, 1811, 2053), (1301, 1553, 1747, 2141))    # all longer than a block

    def __init__(self):
        self.lines = [[np.zeros(d, np.float32) for d in ear] for ear in self.DELAYS]
        self.at = 0
        self.quiet = RATE

    def __call__(self, x):
        self.quiet = 0 if np.abs(x).max() > 1e-5 else self.quiet + len(x)
        if self.quiet > 2 * RATE:
            return x
        out = x.copy()
        steps = self.at + np.arange(len(x))
        for ch, ear in enumerate(self.lines):
            for line in ear:
                i = steps % len(line)
                echo = line[i]
                line[i] = x[:, ch] + 0.78 * echo
                out[:, ch] += 0.09 * echo
        self.at += len(x)
        return out


def brightness(velocity, tension):
    """Harder plucks and tighter strings sound sharper; slack ones sound dull."""
    return float(np.clip(velocity ** 1.5 + 0.6 * np.log2(max(tension, 0.01)), 0, 1))


class Synth:
    def __init__(self, low, high, instruments=tuple(RENDERERS)):
        jobs = [(name, m) for name in instruments for m in range(low, high + 1)]

        def build(job):                   # 16-bit samples halve the memory
            return tuple(np.int16(np.clip(x, -1, 1) * 32767) for x in RENDERERS[job[0]](job[1]))

        with ThreadPoolExecutor(4) as pool:
            self.notes = dict(zip(jobs, pool.map(build, jobs)))
        self.low, self.high = low, high
        self.samples = {}
        self.tables = violin_tables(low, high) if "strings" in instruments else {}
        self.room = Room()
        self.voices = []
        self.lock = threading.Lock()
        self.stream = None
        self.gain, self.pending = 1.0, None

    def start(self):
        import sounddevice as sd
        self.stream = sd.OutputStream(samplerate=RATE, channels=2, dtype="float32",
                                      blocksize=BLOCK, latency="low", callback=self._callback)
        self.stream.start()

    def stop(self):
        if self.stream:
            self.stream.stop()
            self.stream.close()

    def play(self, pitch, velocity, pan, owner, tension=1.0, instrument="strings"):
        note = min(max(round(pitch), self.low), self.high)
        soft, hard = self.notes[instrument, note]
        self._start(note, soft, hard, pitch, brightness(velocity, tension), velocity, pan, owner)

    def load_words(self):
        for word, bass in (("six", 65.4), ("seven", 98.0)):
            self.samples[word] = np.int16(np.clip(spoken(word, bass) * 1.6, -1, 1) * 32767)

    def say(self, word, semitones, velocity, pan):
        sample = self.samples[word]
        self._start(0, sample, sample, semitones, 0.0, velocity, pan, word)

    def _start(self, note, soft, hard, pitch, bright, velocity, pan, owner):
        gains = velocity * np.array([np.cos(pan * np.pi / 2), np.sin(pan * np.pi / 2)], np.float32) * 1.4
        with self.lock:
            for v in self.voices:         # a string can only sound one note at a time
                if v.owner == owner:
                    v.fading = True
            active = [v for v in self.voices if not v.fading]
            for v in active[:max(0, len(active) - MAX_VOICES + 1)]:
                v.fading = True           # the oldest notes make room without a click
            self.voices = self.voices + [
                Voice(note, soft, hard, pitch, bright, gains, owner)]

    def bend(self, owner, pitch, velocity, tension):
        """Move a string's ringing note to a new pitch and tone."""
        with self.lock:
            for v in self.voices:
                if v.owner == owner and not v.fading:
                    v.bend(pitch, brightness(velocity, tension))

    def bow(self, strings):
        """strings: {owner: (pitch, loudness 0..1, pan)} for every bowed string; others fall silent."""
        with self.lock:
            sounding = {v.owner: v for v in self.voices if isinstance(v, BowVoice) and not v.fading}
            for owner, voice in sounding.items():
                voice.target = 0.0
            for owner, (pitch, level, pan) in strings.items():
                voice = sounding.get(("bow", owner))
                if voice is None:
                    if level <= 0:
                        continue
                    voice = BowVoice(self.tables, ("bow", owner), pitch, pan)
                    self.voices = self.voices + [voice]
                voice.pitch_target, voice.target = pitch, level

    def release(self, owner):
        with self.lock:
            for v in self.voices:
                if v.owner == owner:
                    v.released = True

    def _callback(self, out, frames, time, status):
        out[:] = self.mix(frames)

    def mix(self, frames):
        total = np.zeros((frames, 2), np.float32)
        bowed = np.zeros((frames, 2), np.float32)
        with self.lock:
            voices = list(self.voices)
        done = set()
        for v in voices:
            part = v.next(frames)
            if part is not None:
                if isinstance(v, BowVoice):
                    bowed += part
                else:
                    total += part
            if part is None or v.fade <= 0:
                done.add(id(v))
        if done:
            with self.lock:
                self.voices = [v for v in self.voices if id(v) not in done]
        return self._limit(total + self.room(bowed))

    def _limit(self, block):
        """Keep the sum under CEILING without distortion.

        Plays one block late, so the volume is already down when a loud block arrives.
        """
        now, self.pending = self.pending, block
        if now is None or len(now) != len(block):
            now = np.zeros_like(block)
        recovered = 1 - (1 - self.gain) * np.exp(-len(block) / (0.25 * RATE))
        peak = max(np.abs(now).max(), np.abs(block).max(), 1e-9)
        target = min(recovered, CEILING / peak)
        ramp = np.linspace(self.gain, target, len(block) + 1, dtype=np.float32)[1:]
        self.gain = target
        return now * ramp[:, None]
