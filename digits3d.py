"""Solid 3D numbers, drawn once from every angle at startup and pasted into the video."""
import math

import cv2
import numpy as np

SIZE = 300                # px of one stored picture
ANGLES = 60               # pictures per full turn
DEPTH = 0.30              # thickness relative to height
FACE = {6: (255, 190, 40), 7: (60, 120, 255)}     # BGR


def outline(value):
    """Contours of a chunky digit, roughly -0.5..0.5, y down."""
    mask = np.zeros((800, 800), np.uint8)
    t = np.linspace(0, 1, 40)[:, None]
    if value == 6:
        cv2.circle(mask, (400, 500), 150, 255, 120, cv2.LINE_AA)
        a, b, c = np.array([[250, 490], [265, 240], [490, 150]], float)
        lines = [(1 - t) ** 2 * a + 2 * t * (1 - t) * b + t ** 2 * c]
    else:
        lines = [np.array([[225, 160], [575, 160], [360, 640]], float)]
    for line in lines:
        cv2.polylines(mask, [np.int32(line)], False, 255, 120, cv2.LINE_AA)
    mask = cv2.threshold(cv2.GaussianBlur(mask, (0, 0), 7), 127, 255, cv2.THRESH_BINARY)[1]
    contours, _ = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    # Average neighbours along the edge: pixel steps would show up as stripes on the sides.
    smooth = [sum(np.roll(c[:, 0], i, axis=0) for i in range(-12, 13)) / 25 for c in contours if len(c) > 50]
    return [(c[::5] - (400, 400)) / 620 for c in smooth]


def picture(contours, color, yaw, tilt=math.radians(-14)):
    """One RGBA view. Drawn at double size and shrunk for smooth edges."""
    big = SIZE * 2
    image, alpha = np.zeros((big, big, 3), np.uint8), np.zeros((big, big), np.uint8)
    turn = np.array([[math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0], [-math.sin(yaw), 0, math.cos(yaw)]])
    lean = np.array([[1, 0, 0], [0, math.cos(tilt), -math.sin(tilt)], [0, math.sin(tilt), math.cos(tilt)]])
    spin = lean @ turn                    # camera looks along +z; smaller z is nearer
    light = np.array([-0.45, -0.7, -0.55])
    light /= np.linalg.norm(light)
    color = np.array(color, float)

    def place(points, z):
        p = np.column_stack([points, np.full(len(points), z)]) @ spin.T
        scale = big * 0.72 / (1 + 0.35 * p[:, 2])
        return np.int32(np.column_stack([p[:, 0] * scale, p[:, 1] * scale]) * 8 + big * 4), p[:, 2]

    def paint(polygons, normal, dark=1.0):
        shine = max(float(normal @ light), 0)
        shade = np.clip(color * (0.35 + 0.65 * shine) * dark + 110 * shine ** 6, 0, 255).tolist()
        cv2.fillPoly(image, polygons, shade, cv2.LINE_AA, 3)
        cv2.fillPoly(alpha, polygons, 255, cv2.LINE_AA, 3)

    walls = []
    for c in contours:
        after = np.roll(c, -1, axis=0)
        front, zf = place(c, -DEPTH / 2)
        back, zb = place(c, DEPTH / 2)
        edge = after - c
        normals = np.column_stack([edge[:, 1], -edge[:, 0], np.zeros(len(c))])
        normals /= np.maximum(np.linalg.norm(normals, axis=1), 1e-9)[:, None]
        # findContours runs outer edges and holes in opposite directions: both point outwards.
        area = sum(np.cross(np.append(a, 0), np.append(b, 0))[2] for a, b in zip(contours[0], np.roll(contours[0], -1, axis=0)))
        normals = normals * (1 if area > 0 else -1) @ spin.T
        for i in range(len(c)):
            j = (i + 1) % len(c)
            walls.append((zf[i] + zb[i], np.array([front[i], front[j], back[j], back[i]]), normals[i]))
    for _, quad, normal in sorted(walls, key=lambda w: -w[0]):
        paint([quad], normal, 0.75)
    z = -DEPTH / 2 if spin[2, 2] > 0 else DEPTH / 2
    face = [place(c, z)[0] for c in contours]
    paint(face, spin @ np.array([0, 0, np.sign(z)]))
    edge = np.clip(color * 0.5 + 135, 0, 255).tolist()
    cv2.polylines(image, face, True, edge, 5, cv2.LINE_AA, 3)
    small = cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return np.dstack([small, cv2.resize(alpha, (SIZE, SIZE), interpolation=cv2.INTER_AREA)])


class Digits3D:
    def __init__(self):
        self.views = {}
        for value, color in FACE.items():
            shape = outline(value)
            self.views[value] = [picture(shape, color, 2 * math.pi * i / ANGLES) for i in range(ANGLES)]

    def draw(self, frame, value, center, height, degrees, stretch=1.0):
        """stretch above 1 is tall and thin, below 1 squashed."""
        view = self.views[value][round(degrees / 360 * ANGLES) % ANGLES]
        w, h = max(int(height / stretch), 2), max(int(height * stretch), 2)
        view = cv2.resize(view, (w, h), interpolation=cv2.INTER_AREA if h < SIZE else cv2.INTER_LINEAR)
        x, y = int(center[0] - w / 2), int(center[1] - h / 2)
        x1, y1, x2, y2 = max(x, 0), max(y, 0), min(x + w, frame.shape[1]), min(y + h, frame.shape[0])
        if x1 >= x2 or y1 >= y2:
            return
        view = view[y1 - y:y2 - y, x1 - x:x2 - x]
        a = view[:, :, 3:].astype(np.float32) / 255
        area = frame[y1:y2, x1:x2]
        # image colours are already faded at the edges, so only the background needs alpha
        area[:] = np.clip(view[:, :, :3] + area * (1 - a), 0, 255).astype(np.uint8)
