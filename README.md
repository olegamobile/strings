# Air Strings

Play music in the air in front of your webcam: stretchy glowing strings, a violin, a piano and a steel
tongue drum. There is also a trainer for the six-seven gesture.

![Strings, violin, piano and the six-seven trainer](docs/modes.jpg)

OpenCV handles the video, MediaPipe tracks the hands, and a small NumPy synth makes the sound.
Everything runs on your computer; no video leaves it.

## Install and run

You need Python 3, a webcam and speakers. Developed and tested on macOS (Apple silicon, Python 3.14).

    git clone https://github.com/olegamobile/strings.git
    cd strings
    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt
    curl -LO https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
    .venv/bin/python air_strings.py            # --camera 1 for another webcam

macOS asks for camera access the first time. If the picture never appears, allow your terminal in
System Settings > Privacy & Security > Camera and restart it.

## Keys

| Key | Action |
| --- | --- |
| `1` `2` `3` `4` | Strings, piano, tongue drum, six-seven |
| `v` | Strings: violin on or off |
| `t` | Strings: stretching sounds higher or lower |
| `z` / `c` | Strings: undo / clear |
| `s` | Strings and drum: next scale |
| `[` `]` | Piano and drum: octave down or up |
| `r` | Six-seven: reset the count |
| `f` | Play with all fingers or index only |
| `h` | Hide or show the live tracking panel |
| `q` or Esc | Quit |

## How to play

Press `1` for strings, `2` for piano, `3` for the tongue drum, `4` for the six-seven trainer. All fingers play.

### Strings

| Gesture | Result |
| --- | --- |
| Pinch thumb and index on both hands, pull apart, let go | New string. A longer new string is lower. |
| Flick any finger across a string | Plays it. Faster is louder. |
| Pinch an end and move it | Changes length and tension. Stretching sounds higher and sharper, slackening lower and duller. Very short removes it. |
| Hold an end with one hand, flick with the other | Plays while you stretch; the ringing note bends with the string. |

After making a string you can open just one hand: the other keeps hold of its end, ready to stretch.
A string you let go settles on the nearest note of the scale.

**Violin:** press `v` in this mode. Pinch near a string to take the bow and move your hand across the
string, back and forth. The note lasts while the bow moves; faster is louder and brighter. The other hand
can pinch an end to stretch the string or shake it for vibrato. The bow stays with the nearest string: open
and pinch again to change strings. To add a string, pinch with both hands at the same moment. `v` returns to
plucking.

### Piano

The keys are at the top of the picture. Hold your hands below them and raise a fingertip into a key to press
it. Lower it to release. Faster is louder. Black keys reach a little lower than white ones. `[` and `]` change octave.

### Tongue drum

Tap downwards in the air. The tongue where the fingertip stops rings. Faster is louder.
`[` and `]` change octave, `s` changes scale.

### Six-seven

Hold both palms up and move them up and down in turn. Each upward swing tosses its number, which is
spoken aloud. A 6 followed by a 7 counts as one; the goal is 67. The streak ends if you repeat a hand,
toss both together or pause for 1.5 s. `r` resets the count.

The voice is made on first start (macOS only) in `sounds/six.wav` and `sounds/seven.wav`. Replace them with
your own 16-bit WAV recordings if you like.

## Files

- `engine.py`: hand tracking and string gestures; sensitivity settings are at the top
- `instruments.py`: piano and tongue drum gestures
- `sixseven.py`, `digits3d.py`: the trainer and its 3D numbers
- `synth.py`: all the sounds
- `air_strings.py`: camera, tracking, drawing
- `test_engine.py`: run with `.venv/bin/python -m unittest`

## License

[MIT](LICENSE)
