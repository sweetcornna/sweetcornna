"""One line of type draws the whole profile (plates/*.svg).

Run by hand after changing the drawing or the words; the Hang workflow only fills in numbers.
  pip install numpy scipy pillow fonttools brotli
  python scripts/draw.py FONT_DIR
FONT_DIR holds JetBrainsMono.ttf and NotoSansSC.ttf from github.com/google/fonts (OFL).
"""
import base64
import io
import pathlib
import re
import sys
from xml.sax.saxutils import escape

import numpy as np
from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

ROOT = pathlib.Path(__file__).parent.parent
FONTS = pathlib.Path(sys.argv[1])
CACHE = FONTS / "cache"
CACHE.mkdir(exist_ok=True)


def rad(a):
    return np.radians(a)


class Line:
    """A pen that never lifts. w is how many strands of type lie on each side of the middle one."""

    def __init__(self, x, y, w=0, z=0):
        self.top = 0                # y of the section being drawn
        self.p = [np.array([[x, y]], float)]
        self.n = 1
        self.pens = [(0, w, z)]
        self.words = []
        self.marks = {}

    @property
    def at(self):
        return self.p[-1][-1] - [0, self.top]

    def _add(self, q):
        self.p.append(q[1:] + [0, self.top])
        self.n += len(q) - 1
        return self

    def curve(self, q):
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
        s = np.linspace(0, d[-1], max(1, round(d[-1])) + 1)
        return self._add(np.stack([np.interp(s, d, q[:, 0]), np.interp(s, d, q[:, 1])], 1))

    def to(self, x, y):
        return self.curve(np.array([self.at, [x, y]], float))

    def arc(self, cx, cy, a0, a1, r=None, r1=None):
        """Turn round (cx, cy) from angle a0 to a1; a different r1 makes it a spiral."""
        r = r or np.hypot(*(self.at - [cx, cy]))
        a = rad(np.linspace(a0, a1, 40 + int(abs(a1 - a0) * 3)))
        k = np.linspace(r, r1 or r, len(a))
        return self.curve(np.stack([cx + k * np.cos(a), cy + k * np.sin(a)], 1))

    def bez(self, x1, y1, x2, y2, x3, y3):
        t = np.linspace(0, 1, 500)[:, None]
        b, c, d = (np.array(v, float) for v in ((x1, y1), (x2, y2), (x3, y3)))
        return self.curve(self.at * (1 - t) ** 3 + 3 * b * t * (1 - t) ** 2 + 3 * c * t * t * (1 - t) + d * t ** 3)

    def weave(self, q, w):
        """Draw a curve that crosses itself, going over and under in turn."""
        d = np.diff(q, axis=0)
        hits = []
        for i in range(len(d)):
            j = np.arange(i + 3, len(d) - (3 if i < 3 else 0))
            e = q[j] - q[i]
            den = d[i, 0] * d[j, 1] - d[i, 1] * d[j, 0] + 1e-12
            u, v = (e[:, 0] * d[j, 1] - e[:, 1] * d[j, 0]) / den, (e[:, 0] * d[i, 1] - e[:, 1] * d[i, 0]) / den
            for h in j[(u >= 0) & (u < 1) & (v >= 0) & (v < 1)]:
                hits += [i, h]
        hits.sort()
        cuts = [0] + [(a + b) // 2 for a, b in zip(hits, hits[1:])] + [len(q) - 1]
        for n, (a, b) in enumerate(zip(cuts, cuts[1:])):
            self.pen(w, 1 + n % 2).curve(q[a:b + 1])
        return self

    def pen(self, w, z=0):
        self.pens.append((self.n - 1, w, z))
        return self

    def say(self, text):
        self.words.append((self.n - 1, text))
        return self

    def mark(self, name):
        self.marks[name] = self.n - 1
        return self


def instance(src, out, **axes):
    file = CACHE / out
    if not file.exists():
        instantiateVariableFont(TTFont(FONTS / src), axes).save(file)
    return file


def woff(file, chars):
    o = subset.Options()
    o.layout_features, o.hinting = [], False
    font = TTFont(file)
    s = subset.Subsetter(o)
    s.populate(text=chars)
    s.subset(font)
    font.flavor = "woff2"
    buf = io.BytesIO()
    font.save(buf)
    return base64.b64encode(buf.getvalue()).decode()


MONO = instance("JetBrainsMono.ttf", "mono800.ttf", wght=800)
HAN = instance("NotoSansSC.ttf", "han800.ttf", wght=800)


# ---------------------------------------------------------------- shapes cut from coloured paper

def blob(*pts):
    """A closed soft edge through the points."""
    q = np.array(pts, float)
    t = (np.roll(q, -1, 0) - np.roll(q, 1, 0)) / 6
    out = [q[:1]]
    for i in range(len(q)):
        j = (i + 1) % len(q)
        out.append(np.array([q[i] + t[i], q[j] - t[j], q[j]]))
    return np.concatenate(out)


def trace(c):
    """The points along a shape's edge."""
    s = np.linspace(0, 1, 16)[:, None]
    return np.concatenate([a * (1 - s) ** 3 + 3 * b * s * (1 - s) ** 2 + 3 * d * s * s * (1 - s) + e * s ** 3
                           for a, b, d, e in zip(c[:-1:3], c[1::3], c[2::3], c[3::3])])


def disc(x, y, r):
    k = .5523 * r
    return np.array([(x, y - r), (x + k, y - r), (x + r, y - k), (x + r, y), (x + r, y + k), (x + k, y + r), (x, y + r),
                     (x - k, y + r), (x - r, y + k), (x - r, y), (x - r, y - k), (x - k, y - r), (x, y - r)], float)


def band(*ys):
    """Everything below a wavy edge."""
    x = np.linspace(-40, 886, len(ys))
    q = np.stack([x, np.array(ys, float)], 1)
    t = np.gradient(q, axis=0) / 3
    out = [q[:1]]
    for i in range(len(q) - 1):
        out.append(np.array([q[i] + t[i], q[i + 1] - t[i + 1], q[i + 1]]))
    end, a = np.array([886, 9000.]), q[-1]
    corner, b = np.array([-40, 9000.]), q[0]
    return np.concatenate(out + [[a, end, end], [end, corner, corner], [corner, b, b]])


# ---------------------------------------------------------------- the drawing

YEL, COR, SKY, PINK, MINT, LILAC, WHITE, ORG = "#ffd91f", "#ff5a3c", "#8fd6ff", "#ffb3d4", "#9df0c4", "#cbb7ff", "#fffaf0", "#ff9a2e"
BLUE, RED, MAG, GREEN, VIO = "#2a1fe0", "#f5301c", "#d9107a", "#006b4a", "#5a14d1"

FIELDS = []
SECTIONS = [("hero", 800), ("year", 440), ("mathodology", 490), ("free-search-mcp", 530), ("Super-Cage", 540),
            ("university-helper", 500), ("upstream", 480), ("Dormice", 490), ("hermes-agent", 490), ("openclaw", 500), ("sub2api", 510), ("hi", 480)]
TOP = dict(zip([s[0] for s in SECTIONS], np.cumsum([0] + [s[1] for s in SECTIONS]).tolist()))
# other people's projects I have merged work into
REPO = {"Dormice": "BitMiracle-AI/Dormice", "hermes-agent": "NousResearch/hermes-agent", "openclaw": "openclaw/openclaw", "sub2api": "Wei-Shaw/sub2api"}
# on a phone the captions move under the pictures: section, height where the line runs straight down, pixels to add
ROOM = [("year", 120, 74), ("year", 250, 28), ("year", 439, 62)] + [(s, h - 1, 118) for s, h in SECTIONS[2:11] if s != "upstream"] + [("hi", 479, 100)]


def cut(sec, shape, ground, ink=None, ink2=None, drift=None, pace=0):
    """Lay down a piece of paper; with drift it sways between two shapes, and the type on it changes ink as the edge passes.
    Without ink it hides the type under it."""
    FIELDS.append((sec, [shape] if drift is None else [shape, drift], pace, ground, ink, ink2))
    return sec, shape


def beside(q, side, to=1):
    """The line side pixels off a curve given by its four handles, and which way it runs at its end."""
    a, b, c, d = np.array(q, float)
    t = np.linspace(0, to, 200)[:, None]
    p = a * (1 - t) ** 3 + 3 * b * t * (1 - t) ** 2 + 3 * c * t * t * (1 - t) + d * t ** 3
    v = np.gradient(p, axis=0)
    v /= np.hypot(*v.T)[:, None]
    return p + side * np.stack([v[:, 1], -v[:, 0]], 1)


def ring(x, y, r, a0, a1):
    a = rad(np.linspace(a0, a1, 200))
    return np.stack([x + r * np.cos(a), y + r * np.sin(a)], 1)


def poly(*pts):
    """A shape with straight edges."""
    q = np.array(pts, float)
    return np.concatenate([q[:1]] + [np.array([a + (b - a) / 3, b - (b - a) / 3, b]) for a, b in zip(q, np.roll(q, -1, 0))])


def around(q, n):
    """A shape through n points spaced evenly along a closed outline."""
    q = np.r_[q, q[:1]]
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    s = np.linspace(0, d[-1], n + 1)[:-1]
    return blob(*np.stack([np.interp(s, d, q[:, 0]), np.interp(s, d, q[:, 1])], 1))


def ribbon(p, half):
    """A strip of paper with round ends along a line."""
    v = np.gradient(p, axis=0)
    v /= np.hypot(*v.T)[:, None]
    n = np.stack([v[:, 1], -v[:, 0]], 1) * half
    a = rad(np.linspace(0, 180, 40))[1:-1, None]
    cap = lambda i, s: p[i] + s * n[i] * np.cos(a) + s * v[i] * half * np.sin(a)
    q = np.concatenate([p + n, cap(-1, 1), p[::-1] - n[::-1], cap(0, -1)])
    return around(q, int(np.hypot(*np.diff(q, axis=0).T).sum() / half * 1.6))


def moon(x, y, r, turn):
    """A crescent: a disc with a smaller disc bitten out."""
    d, r2 = r * .42, r * .86
    a = np.degrees(np.arccos((d * d + r * r - r2 * r2) / (2 * d * r)))
    b = np.degrees(np.arctan2(r * np.sin(rad(a)), r * np.cos(rad(a)) - d))
    x2, y2 = x + d * np.cos(rad(turn)), y + d * np.sin(rad(turn))
    return around(np.r_[ring(x, y, r, turn + a, turn + 360 - a), ring(x2, y2, r2, turn + 360 - b, turn + b)], 40)


# one flight path, and the paper planes on it: how far along, size
ROUTE = [[(784, 40), (784, 175), (700, 388), (522, 388)], [(522, 388), (428, 388), (356, 322), (356, 236)],
         [(356, 236), (356, 150), (428, 84), (522, 84)], [(522, 84), (700, 84), (784, 300), (784, 440)]]
PLANES = [(.17, 74), (.45, 56), (.7, 42)]
ARCHES = [("claude", 250, COR, WHITE), ("openai", 190, YEL, BLUE), ("gemini", 130, SKY, BLUE), ("grok", 70, LILAC, BLUE)]


def zed(L, x, y, w, h, r):
    """A letter z with round corners; the pen comes in and leaves heading right."""
    a, b = np.array([x + w - r, y + r]), np.array([x + r, y + h - r])
    d = b - a
    f = np.degrees(np.arctan2(d[1], d[0]) - np.arccos(2 * r / np.hypot(*d)))
    L.to(*(a - [0, r])).arc(*a, -90, f)
    L.to(*(b - r * np.array([np.cos(rad(f)), np.sin(rad(f))]))).arc(*b, f + 180, 90)
    return L.to(x + w, y + h)


def draw():
    r = 104
    L = Line(165 + r * np.cos(rad(-42)), 222 + r * np.sin(rad(-42)), 3, 1).say("hero")
    # cor
    L.arc(165, 222, -42, -318, r).pen(0)
    x, y = L.at
    L.bez(x + 48, y - 53, 336, 118, 336, 222).pen(3, 1)
    L.arc(440, 222, 180, -180).pen(0)
    L.arc(440, 222, 180, 90)
    L.bez(560, 326, 640, 408, 640, 350).to(640, 336).pen(3, 1)
    L.to(640, 215).arc(726, 215, 180, 330).pen(0)
    x, y = L.at
    L.bez(x + 20, y + 35, 850, 396, 600, 396).to(76, 396).arc(76, 456, 270, 180).to(16, 706).arc(45, 706, 180, 0).to(74, 696).pen(3, 1)
    # nna
    L.to(74, 545).arc(160, 545, 180, 360).to(246, 694).pen(0)
    L.to(246, 706).arc(297, 706, 180, 0).to(348, 694).pen(3, 1)
    L.to(348, 545).arc(434, 545, 180, 360).to(520, 694).pen(0)
    L.to(520, 716).arc(554, 716, 180, 0).to(588, 560).pen(3, 1)
    L.arc(686, 560, 180, 540).pen(0)
    L.arc(686, 560, 180, 270).bez(745, 462, 735, 392, 760, 392).bez(780, 392, 784, 405, 784, 430).pen(3, 2)
    L.to(784, 694).pen(0).to(784, 800)

    L.top = TOP["year"]
    L.say("year").to(784, 150).arc(744, 150, 0, 90).to(76, 190).arc(76, 250, 270, 90).mark("spring").pen(-1)
    x = np.linspace(76, 786, 300)
    L.curve(np.stack([x, 310 - 15 * np.sin((x - 76) / 710 * 2 * np.pi)], 1)).mark("winter").pen(0)
    L.bez(822, 317, 806, 350, 806, 440)

    L.top = TOP["mathodology"]
    L.say("mathodology").bez(806, 100, 800, 160, 800, 240)
    t = np.linspace(0, 2 * np.pi, 1400)
    L.weave(np.stack([570 + 230 * np.cos(3 * t), 240 + 190 * np.sin(2 * t)], 1), 1).pen(0)
    L.bez(800, 340, 784, 400, 784, 490)

    L.top = TOP["free-search-mcp"]
    L.say("free-search-mcp").bez(784, 90, 560, 22, 262, 22).pen(2, 1)
    L.arc(262, 230, 270, 110 - 720, 208, 70).pen(0, 2)
    x, y = L.at
    L.to(x + 260, y + 260 * .364).pen(3, 2).to(x + 440, y + 440 * .364).pen(0, 0)
    x, y = L.at
    L.bez(x + 60, y + 22, 784, y + 10, 784, 530)

    L.top = TOP["Super-Cage"]
    L.say("Super-Cage").to(784, 432).arc(746, 432, 0, 90).pen(2, 1).to(400, 470).pen(0)
    L.bez(384, 470, 372, 462, 372, 436)
    tops = lambda x: 274 - np.sqrt(188 ** 2 - (x - 552) ** 2)
    for i in range(11):
        x = 372 + 36 * i
        if i % 2 == 0:
            L.to(x, tops(x) + 22)
            if i < 10:
                L.bez(x, tops(x) - 4, x + 36, tops(x + 36) - 4, x + 36, tops(x + 36) + 22)
        else:
            L.to(x, 422).arc(x + 18, 422, 180, 0)
    L.bez(732, 150, 726, 140, 716, 128).pen(1, 1)
    L.arc(552, 268, -40.5, -90, 215.5).pen(0, 2)
    L.arc(552, 268 - 215.5 - 20, 90, 450).pen(1, 1)
    L.arc(552, 268, -90, -185, 215.5).pen(0)
    x, y = L.at
    L.bez(x + 12, y + 130, 62, 400, 62, 540)

    L.top = TOP["university-helper"]
    L.say("university-helper").to(62, 50).arc(106, 50, 180, 90).pen(3, 1)
    zed(L, 90, 94, 262, 262, 46).pen(0)
    L.bez(405, 356, 370, 246, 425, 246).pen(2, 1)
    zed(L, 425, 246, 172, 160, 34).pen(0)
    L.bez(645, 406, 610, 340, 650, 340).pen(1, 1)
    zed(L, 650, 340, 96, 92, 21).pen(0)
    L.bez(775, 432, 784, 450, 784, 500)

    L.top = TOP["upstream"]
    L.say("upstream").to(784, 86).pen(-1).bez(784, 200, 640, 262, 480, 268).pen(0).mark("river").bez(300, 274, 150, 320, 150, 480)

    L.top = TOP["Dormice"]
    L.say("Dormice").bez(150, 120, 62, 130, 62, 270).to(62, 318).arc(88, 318, 180, 0).to(114, 300).pen(1, 1)
    L.arc(300, 300, 180, 360).pen(0).to(486, 330).arc(446, 330, 0, 90).pen(2, 1)
    x = np.linspace(446, 146, 300)
    L.curve(np.stack([x, 370 - 9 * np.sin((446 - x) / 150 * 2 * np.pi)], 1)).pen(0)
    L.to(116, 370).arc(116, 404, 270, 90).to(740, 438).arc(740, 482, 270, 360).to(784, 490)

    L.top = TOP["hermes-agent"]
    L.say("hermes-agent").to(784, 40)
    L.weave(np.concatenate([beside(q, 0)[bool(n):] for n, q in enumerate(ROUTE)]), 1).pen(0).to(784, 490)

    L.top = TOP["openclaw"]
    L.say("openclaw").to(784, 392).arc(746, 392, 0, 90).to(300, 430).arc(300, 405, 90, 270).pen(2, 1)
    L.arc(300, 250, 90, -90, 130).pen(0).arc(300, 150, -90, -270).pen(2, 1)
    L.arc(300, 250, -90, 90, 70).pen(0).bez(262, 320, 262, 275, 222, 275).pen(2, 1)
    L.arc(222, 205, 90, 270, 70).pen(0).arc(222, 105, 90, -90).pen(2, 1)
    L.arc(222, 205, 270, 90, 130).pen(0).arc(222, 361, -90, 90)
    L.bez(130, 387, 62, 410, 62, 500)

    L.top = TOP["sub2api"]
    L.say("sub2api").to(62, 395).arc(107, 395, 180, 90).to(267, 440).arc(267, 395, 90, 0).to(312, 385)
    for n, (word, r, _, _) in enumerate(ARCHES):
        a, b = (180, 360) if n % 2 == 0 else (360, 180)
        L.say(word).pen(2, 1).arc(562, 385, a, b, r).say("sub2api").pen(0)
        if n < 3:
            L.arc(562 + (r - 30) * (1 if n % 2 == 0 else -1), 385, *((0, 180) if n % 2 == 0 else (180, 0)))
    L.to(492, 432).arc(449, 432, 0, 90).to(97, 475).arc(97, 510, 270, 180)

    L.top = TOP["hi"]
    L.say("hi").bez(62, 50, 150, 10, 150, 66).pen(3, 2).to(150, 380).pen(0)
    L.to(150, 392).arc(166, 392, 180, 0).to(182, 300).bez(182, 270, 150, 280, 150, 238).pen(3, 1)
    L.arc(236, 238, 180, 360).to(322, 380).pen(0)
    L.to(322, 392).arc(381, 392, 180, 0).to(440, 380).pen(3, 1).to(440, 178).pen(0)
    L.to(440, 134)
    return L


def paper():
    cut("hero", band(-50, -50), YEL, BLUE, RED)
    cut("hero", blob((520, -80), (900, -60), (920, 420), (700, 470), (560, 380), (420, 480), (250, 420), (330, 250), (480, 160)), COR, "#fff6d8", YEL,
        blob((430, -80), (900, -60), (920, 360), (760, 520), (600, 470), (500, 380), (330, 330), (280, 190), (360, 90)), 14)
    cut("hero", blob((-60, 560), (120, 500), (260, 600), (420, 560), (560, 640), (640, 900), (-60, 900)), SKY, MAG, BLUE,
        blob((-60, 470), (120, 580), (260, 540), (420, 640), (560, 590), (640, 900), (-60, 900)), 17)
    cut("year", band(20, -30, 0, 30, -40, 10), PINK, RED, BLUE)
    cut("mathodology", band(10, 0, 30, -20, 10), MINT, BLUE, RED)
    cut("mathodology", disc(560, 236, 172), WHITE, RED, BLUE, disc(588, 252, 172), 13)
    cut("free-search-mcp", band(-20, 40, 0, -30, 20), SKY, BLUE, RED)
    cut("free-search-mcp", disc(214, 282, 186), YEL, RED, BLUE, disc(306, 270, 186), 15)
    cut("Super-Cage", band(20, -20, 10, 40, 0), YEL, BLUE, RED)
    cut("Super-Cage", disc(552, 318, 96), COR, WHITE, YEL, disc(552, 272, 96), 14)
    cut("university-helper", band(-10, 30, -20, 20, -10), LILAC, VIO, RED)
    cut("university-helper", moon(236, 226, 196, 192), YEL, RED, VIO, moon(236, 226, 196, 216), 16)
    cut("upstream", band(-20, 20, -10, 30, 0), MINT, BLUE, RED)
    cut("Dormice", band(30, -10, -20, 20, 0), WHITE, BLUE, RED)
    cut("Dormice", disc(300, 292, 150), COR, WHITE, YEL, disc(300, 312, 150), 12)
    cut("Dormice", band(296, 308, 292, 306, 294, 304), SKY, BLUE, BLUE, band(306, 294, 306, 292, 306, 294), 6)
    cut("hermes-agent", band(-20, 20, 0, -30, 20), PINK, BLUE, RED)
    cut("hermes-agent", disc(500, 246, 176), SKY, BLUE, RED, disc(540, 226, 176), 14)
    way = np.concatenate([beside(q, 0) for q in ROUTE])
    for far, size in PLANES:
        i = int(far * len(way))
        u = way[i - 3] - way[i + 3]
        u /= np.hypot(*u)
        v = np.array([-u[1], u[0]])
        at = lambda x, y: way[i] + size * (x * u + y * v)
        cut("hermes-agent", poly(at(1, 0), at(-.86, -.74), at(-.52, -.06)), WHITE)
        cut("hermes-agent", poly(at(1, 0), at(-.52, .06), at(-.86, .74)), WHITE)
        cut("hermes-agent", poly(at(1, 0), at(-.52, -.06), at(-.78, 0), at(-.52, .06)), COR)
    cut("openclaw", band(20, -20, 20, 0, -30), MINT, BLUE, RED)
    cut("openclaw", around(ring(223, 205, 164, 90, 270), 26), RED, "#fff6d8", YEL, around(ring(216, 205, 164, 90, 270), 26), 6)
    cut("openclaw", around(ring(299, 250, 164, -90, 90), 26), WHITE, BLUE, RED, around(ring(306, 250, 164, -90, 90), 26), 6)
    cut("sub2api", band(0, 25, -15, 20, -10), WHITE, BLUE, RED)
    for _, r, ground, ink in ARCHES:
        cut("sub2api", ribbon(ring(562, 385, r, 180, 360), 29), ground, ink, ink)
    cut("hi", band(-20, 10, 40, 0, -30), YEL, BLUE, RED)
    cut("hi", disc(330, 252, 176), COR, "#fff6d8", YEL, disc(350, 240, 176), 14)
    cut("hi", disc(440, 100, 32), BLUE)


# ---------------------------------------------------------------- words

W = {
    "en": {
        "hero": ["I BUILD TOOLS AROUND CODING AGENTS. ", "SOFTWARE ENGINEERING, JILIN UNIVERSITY. ", "ONE LINE, NEVER LIFTED. ", "CLASSES, CONTESTS, GAMES. ",
                 "HELLO, I AM CORNNA. ", "SEVEN STRANDS, SEVEN DAYS A WEEK. ", "WRITE IT, RUN IT, SHIP IT. "],
        "year": ["ONE LINE, NEVER LIFTED. "],
        "mathodology": ["MODEL THE PROBLEM. ", "RUN THE NUMBERS. ", "EVERY FIGURE COMES FROM CODE. ", "CHECK THE UNITS. ", "WRITE THE PAPER. "],
        "free-search-mcp": ["PAPERS, PAGES, NEWS. ", "NO API KEY. ", "ASK ONCE, SEARCH EVERYWHERE. ", "FETCH, READ, CITE. ", "ONE BINARY. ", "FOUND IT. ", "HERE IT IS. "],
        "Super-Cage": ["CHECK FIRST, THEN OPEN. ", "INSIDE THE CAGE, WORK FREELY. ", "ISOLATED BY DEFAULT. ", "CLAUDE CODE, CODEX. ", "NOTHING LEAKS. "],
        "university-helper": ["GO TO SLEEP. ", "IT IS STILL WORKING. ", "SIGN IN, WATCH, ANSWER. ", "DONE BEFORE DAWN. ", "ZZZ ZZZ ZZZ. ", "NEXT CHAPTER. ", "GOOD NIGHT. "],
        "Dormice": ["SLEEP WHEN IDLE. ", "WAKE IN FIFTY MILLISECONDS. ", "FREEZE, STOP, ARCHIVE, RESTORE. ", "ONE MACHINE. ", "SANDBOXES THAT LIVE FOREVER. ", "IDLE COSTS NOTHING. ", "CURL UP. "],
        "hermes-agent": ["CARRY THE WORD. ", "FAST FEET. ", "MESSAGES WAIT IN LINE. ", "RUN, RUN, RUN. ", "NOTHING GETS OVERWRITTEN. ", "NEXT MESSAGE, PLEASE. ", "DELIVERED. "],
        "openclaw": ["PINCH. ", "NO MORE REPEATED CONTEXT. ", "THE RIGHT SESSION. ", "TELEGRAM, WEBCHAT, FEISHU. ", "SAY SO WHEN YOU ARE DONE. ", "OPEN, CLOSE. ", "SNAP. "],
        "sub2api": ["COME IN. ", "MANY ACCOUNTS. ", "THE RIGHT ADDRESS. ", "ONE WAY IN. ", "ASK ANY OF THEM. ", "SAME DOOR. ", "PASS IT ON. "],
        "claude": ["CLAUDE. "],
        "openai": ["OPENAI. "],
        "gemini": ["GEMINI. "],
        "grok": ["GROK. "],
        "upstream": ["MERGED. "],
        "hi": ["WRITE TO ME. ", "SAY HELLO. ", "TELL ME WHAT YOU ARE BUILDING. ", "THE LINE ENDS HERE. ", "HI, HI, HI. ", "BUG REPORTS WELCOME. ", "SEE YOU UPSTREAM. "],
    },
    "zh": {
        "hero": ["我给编程智能体做工具。", "吉林大学软件工程专业。", "一条线，一笔画到底。", "上课，比赛，打游戏。", "你好，我是康娜。", "七行字，一周七天。", "写出来，跑起来，发出去。"],
        "year": ["一条线，一笔画到底。"],
        "mathodology": ["先把问题建成模型。", "数字都来自代码。", "算一遍，再算一遍。", "检查单位。", "写成论文。"],
        "free-search-mcp": ["网页，论文，新闻。", "不要密钥。", "问一次，到处搜。", "打开，读完，注明出处。", "一个程序。", "找到了。", "在这里。"],
        "Super-Cage": ["先检查，再放行。", "笼子里随便干活。", "默认隔离。", "离开电脑，手机接着用。", "一笔画成的鸟笼。"],
        "university-helper": ["去睡吧。", "它还在干活。", "签到，看课，答题。", "天亮前做完。", "呼噜呼噜。", "下一章。", "晚安。"],
        "Dormice": ["闲着就睡。", "五十毫秒醒来。", "冻结，停机，归档，恢复。", "一台机器就够。", "沙箱一直都在。", "空闲不花钱。", "蜷起来。"],
        "hermes-agent": ["把话带到。", "跑得快。", "消息排队等着。", "跑，跑，跑。", "不会互相覆盖。", "下一条。", "送到了。"],
        "openclaw": ["夹住。", "上下文不再重复。", "会话不会认错。", "电报，网页，飞书。", "做完了会说一声。", "张开，合上。", "咔嚓。"],
        "sub2api": ["请进。", "账号有很多。", "地址不会错。", "入口只有一个。", "问谁都行。", "同一扇门。", "往下传。"],
        "claude": ["CLAUDE. "],
        "openai": ["OPENAI. "],
        "gemini": ["GEMINI. "],
        "grok": ["GROK. "],
        "upstream": ["合并。"],
        "hi": ["写信给我。", "打个招呼。", "说说你在做什么。", "线到这里收笔。", "你好你好。", "欢迎报错。", "上游见。"],
    },
}
W["zh"]["hero"][4] = "你好，这里是 cornna。"

SAY = {
    "en": {
        "hero": "中文 →",
        "intro": "I’m a software engineering student at Jilin University. I build tools around coding agents, and tools for whatever class, contest or game I’m in the middle of.",
        "year": ["{total} contributions in a year.", "Seven strands, seven weekdays."], "year-s": ["The last six months.", "Seven strands, seven weekdays."],
        "mathodology": "Agent skills for math modeling contests. Every number in the paper comes from code.",
        "free-search-mcp": "Web and paper search for any agent. One binary, no API key, no signup.",
        "Super-Cage": "Isolated machines for Claude Code and Codex. The network opens after checks pass.",
        "university-helper": "A campus study assistant. It keeps working after you nod off.",
        "Dormice": "Permanent sandboxes for AI agents. I work on the installer, firewall, health checks and file transfers.",
        "hermes-agent": "The agent from Nous Research. I made messages sent while it is busy wait in line.",
        "openclaw": "The personal AI assistant. I fixed repeated context in Telegram and session status in webchat.",
        "sub2api": "One gateway for Claude, OpenAI, Gemini and Grok accounts. I fixed where it sends Antigravity requests.",
        "merged": "PRs merged",
        "upstream": "pull requests merged into other people’s projects",
    },
    "zh": {
        "hero": "English →",
        "intro": "我在吉林大学读软件工程。我做编程 Agent 周边的工具，也给手头的课、比赛和游戏做工具。",
        "year": ["一年 {total} 次贡献。", "七行字是一周七天，一个字是一天。"], "year-s": ["最近半年。", "七行字是一周七天，一个字是一天。"],
        "mathodology": "给数学建模竞赛用的 Agent 技能包。论文里的每个数字都来自代码。",
        "free-search-mcp": "让任何 Agent 都能搜网页、查论文。一个程序，不要密钥，不用注册。",
        "Super-Cage": "Claude Code、Codex 的隔离工作台。外网先检查，通过了才放行。",
        "university-helper": "校园学习助手。你睡着了，它还在后台干活。",
        "Dormice": "给 AI Agent 用的永久沙箱。我做安装脚本、防火墙、自检和文件传输。",
        "hermes-agent": "Nous Research 的智能体。它忙的时候收到的消息，我让它们排队处理。",
        "openclaw": "个人 AI 助理。我修了 Telegram 重复上下文和网页聊天的会话状态。",
        "sub2api": "把 Claude、OpenAI、Gemini、Grok 账号接到同一个入口。我修了 Antigravity 请求发错地址的问题。",
        "merged": "个 PR 已合并",
        "upstream": "个 PR 合并进了别人的项目",
    },
}
# lane, name, colour; one strand for every few merged pull requests
STREAMS = [((1, 2), "OPENCLAW", RED), ((3,), "HERMES-AGENT", MAG), ((4,), "SUB2API", VIO), ((5, 6, 7, 8), "ESSENCE-ODYSSEY", GREEN),
           ((-1, -2, -3, -4, -5, -6), "DORMICE", "#e85a00")]
# where captions go: x, y, width on the desktop sheet, colour
PLACE = {"mathodology": (40, 150, 256, BLUE), "free-search-mcp": (540, 120, 270, BLUE), "Super-Cage": (40, 130, 276, BLUE), "university-helper": (450, 70, 360, VIO),
         "Dormice": (548, 96, 240, BLUE), "hermes-agent": (40, 130, 250, BLUE), "openclaw": (520, 120, 250, BLUE), "sub2api": (96, 104, 215, BLUE)}


def width(s, em):
    return sum(em * (.6 if ord(c) < 0x2E80 else 1) for c in s)


def wrap(text, em, w):
    out, line = [], ""
    words = text.split(" ") if text.isascii() or "’" in text else None
    if words:
        for word in words:
            if line and width(line + " " + word, em) > w:
                out.append(line)
                line = word
            else:
                line = (line + " " + word).strip()
        return out + [line]
    for c in re.findall("[!-~]+|.", text):
        if width(line + c, em) > w and c not in "，。、":
            out.append(line)
            line = ""
        line = (line + c).lstrip()
    return out + [line]


class Sheet:
    """The drawing laid out for one screen width, in one language."""

    def __init__(self, line, lang, wide):
        self.lang, self.wide = lang, wide
        self.k = 1 if wide else 420 / 846
        self.w = 846 if wide else 420
        self.gap = (11 if lang == "en" else 11.4) * (1 if wide else .7)
        self.em = (12 if lang == "en" else 10.8) * (1 if wide else .7)
        self.half = (lambda w: w) if wide else {-1: -1, 0: 0, 1: 1, 2: 1, 3: 2}.get
        self.room = [] if wide else [(TOP[s] + y, more) for s, y, more in ROOM]
        self.tops = [round(self.level(y)) for y in np.cumsum([0] + [h for _, h in SECTIONS])]
        p = np.concatenate(line.p)
        p = np.stack([p[:, 0] * self.k, [self.level(y) for y in p[:, 1]]], 1)
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
        u = np.linspace(0, s[-1], round(s[-1]) + 1)
        self.old = np.round(s).astype(int)      # sample number on the desktop sheet -> here
        p = np.stack([np.interp(u, s, p[:, 0]), np.interp(u, s, p[:, 1])], 1)
        self.p = ndi.gaussian_filter1d(p, 3 if wide else 2, axis=0, mode="nearest")
        t = np.gradient(self.p, axis=0)
        t /= np.hypot(*t.T)[:, None] + 1e-9
        self.nrm = np.stack([-t[:, 1], t[:, 0]], 1)
        pens = [(self.old[a], w, z) for a, w, z in line.pens]
        cuts = sorted({self.old[a] for a, _ in line.words} | {a for a, _, _ in pens})
        ends = cuts[1:] + [len(self.p) - 1]
        self.pieces = []
        for a, b in zip(cuts, ends):
            w, z = [(w, z) for c, w, z in pens if c <= a][-1]
            word = [t for c, t in line.words if self.old[c] <= a][-1]
            if b > a:
                self.pieces.append((z, a, b, self.half(w), word))
        self.pieces.sort()
        self.run = {}       # length of each strand up to a point, so its words carry on from piece to piece
        self.marks = {k: self.old[v] for k, v in line.marks.items()}

    def level(self, y):
        return y * self.k + sum(more for at, more in self.room if at < y)

    def fit(self, sec, q):
        """A shape of one section, in this sheet's coordinates."""
        return q * self.k + [0, self.level(TOP[sec])]

    def svg(self, q):
        out = "M%.0f %.0f" % tuple(q[0])
        for i in range(1, len(q), 3):
            out += "C%.0f %.0f %.0f %.0f %.0f %.0f" % tuple(q[i:i + 3].ravel())
        return out + "z"

    def strand(self, s, text, ink, start=0):
        """Set one line of type along the polyline s, letter by letter. ink is 0 or 1 for the paper's own inks, or a colour."""
        u = start + np.r_[0, np.cumsum(np.hypot(*np.diff(s, axis=0).T))]
        step = np.array([width(c, self.em) for c in text])
        ends = np.cumsum(step)
        first = int(u[0] // ends[-1])
        many = int(u[-1] // ends[-1]) + 1 - first
        mid = (np.arange(first, first + many)[:, None] * ends[-1] + ends - step / 2).ravel()
        run, step = np.array(list(text * many)), np.tile(step, many)
        at = np.stack([np.interp(mid, u, s[:, 0]), np.interp(mid, u, s[:, 1])], 1)
        ok = (mid >= u[0]) & (mid <= u[-1]) & (at[:, 1] > -self.em) & (at[:, 1] < self.h + self.em) & (run != " ")
        t = np.gradient(s, axis=0)
        # angles in steps of three degrees: the browser keeps one set of letter shapes per angle
        turn = np.round(np.degrees(np.arctan2(np.interp(mid, u, t[:, 1]), np.interp(mid, u, t[:, 0]))) / 3) * 3
        self.set_ += [(c, x, y, a, w, ink) for c, (x, y), a, w in zip(run[ok], at[ok], turn[ok], step[ok])]

    def middle(self):
        """Where the letters set so far sit."""
        g = np.array([(x, y, a) for _, x, y, a, _, _ in self.set_]).reshape(-1, 3)
        return g[:, :2] + self.rise * np.stack([np.sin(rad(g[:, 2])), -np.cos(rad(g[:, 2]))], 1)

    def lift(self, q, reach):
        """Take out the letters under a new stroke, so none is left half covered."""
        if self.set_:
            far, i = cKDTree(q).query(self.middle())
            gone = (far < reach) & (i > 1) & (i < len(q) - 2)
            self.set_ = [g for g, x in zip(self.set_, gone) if not x]

    def type(self, x, y, s, em, fill, more=""):
        self.used |= set(s) | set("0123456789,")
        self.top_.append('<text x="%g" y="%g" style="font-size:%gpx;fill:%s"%s>%s</text>' % (x, y, em, fill, more, escape(s)))

    def slice(self, name):
        i = [s[0] for s in SECTIONS].index(name)
        y0, h, w, em = self.tops[i], self.tops[i + 1] - self.tops[i], self.w, self.em
        self.h, self.set_, self.top_, self.used = h, [], [], set()
        self.rise = em * (.365 if self.lang == "en" else .38)
        for _, a, b, half, word in self.pieces:
            q, n = self.p[a:b + 1] - [0, y0], self.nrm[a:b + 1]
            wide = half * self.gap + em * .5
            if half < 0 or q[:, 1].max() + wide < 0 or q[:, 1].min() - wide > h:
                continue
            if len(q) > 9:
                self.lift(q[4:-4], wide + em * .3 + (3 if half else 1))
            say = W[self.lang][word]
            for k in range(-half, half + 1):
                o = k * self.gap + self.rise
                if k not in self.run:
                    self.run[k] = np.r_[0, np.cumsum(np.hypot(*np.diff(self.p + self.nrm * o, axis=0).T))]
                self.strand(q + n * o, say[(k + 3) % len(say)], int(abs(k) == 3 or (half == 2 and abs(k) == 2 and not self.wide)), self.run[k][a])
        getattr(self, "on_" + name.replace("-", "_").lower(), lambda *_: self.caption(name, h))(h, y0)
        # where a ring closes, its last letters land on its first
        twice = {i for i, _ in cKDTree(self.middle()).query_pairs(em * .5)}
        self.set_ = [g for i, g in enumerate(self.set_) if i not in twice]
        self.used |= {g[0] for g in self.set_}
        latin = "".join(sorted(c for c in self.used if ord(c) < 0x2E80))
        han = "".join(sorted(c for c in self.used if ord(c) >= 0x2E80))
        faces = "@font-face{font-family:m;src:url(data:font/woff2;base64,%s)}" % woff(MONO, latin or "a")
        if han:
            faces += "@font-face{font-family:h;src:url(data:font/woff2;base64,%s)}" % woff(HAN, han)
        return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" width="%d" height="%d" preserveAspectRatio="none" role="img">'
                '<style>%stext{font:%.2fpx m,h;white-space:pre}.d{text-anchor:middle;font-size:%gpx}.l0{opacity:.4}.q{display:none}@media(prefers-reduced-motion:reduce){.m{display:none}.q{display:inline}}.a{fill:%s}.b{fill:%s}</style>%s%s</svg>'
                % (w, h, w, h, faces, em, 13.5 if self.lang == "en" else 12, RED, BLUE, self.collage(w, h, y0), "".join(self.top_)))

    def mask(self, c, w, h, pad):
        im = Image.new("1", (w + 2 * pad, h + 2 * pad))
        ImageDraw.Draw(im).polygon([tuple(p + pad) for p in trace(c)], fill=1)
        return np.asarray(im)

    def collage(self, w, h, y0):
        """Paper from the bottom up, each with the letters that lie on it. Letters the edge can reach are set on both sides of it."""
        mid = self.middle()
        pad = 60
        spot = np.clip((mid + pad).astype(int), 0, [w + 2 * pad - 1, h + 2 * pad - 1])
        sheets = []
        for sec, shapes, pace, ground, *inks in FIELDS:
            q = [self.fit(sec, s) - [0, y0] for s in shapes]
            v = np.concatenate(q)
            if v[:, 1].max() < 0 or v[:, 1].min() > h:
                continue
            ever, always = np.zeros((2, h + 2 * pad, w + 2 * pad), bool)
            always[:] = True
            for t in np.linspace(0, 1, 9 if len(q) > 1 else 1):
                c = q[0] * (1 - t) + q[-1] * t
                on = self.mask(c, w, h, pad)
                ever |= on
                always &= on
            r = self.em * .75
            ever = ndi.distance_transform_edt(~ever) <= r
            always = ndi.distance_transform_edt(always) > r
            sheets.append((q, pace, ground, inks, ever[spot[:, 1], spot[:, 0]], always[spot[:, 1], spot[:, 0]]))
        out = []
        hidden = np.zeros(len(mid), bool)
        plan = []
        for shapes, pace, ground, inks, ever, always in sheets[::-1]:
            plan.append((shapes, pace, ground, inks, always & ~hidden, ever & ~always & ~hidden))
            hidden |= always
        for n, (shapes, pace, ground, inks, inside, edge) in enumerate(plan[::-1]):
            d = [self.svg(s) for s in shapes]
            sway = ""
            if len(d) > 1:
                sway = ('<animate attributeName="d" dur="%ds" repeatCount="indefinite" calcMode="spline" keySplines=".45 0 .55 1;.45 0 .55 1" '
                        'keyTimes="0;.5;1" values="%s;%s;%s"/>' % (pace, d[0], d[1], d[0]))
            shape = '<path d="%s"/>' % d[0]
            if sway:
                shape = '<path class="m" d="%s">%s</path>' % (d[0], sway) + shape.replace("<path", '<path class="q"')
            out.append('<g fill="%s">%s</g>' % (ground, shape) + (self.letters(inside, inks) if inks[0] else ""))
            if inks[0] and edge.any():
                out.append('<clipPath id="f%d">%s</clipPath><g clip-path="url(#f%d)">%s</g>' % (n, shape, n, self.letters(edge, inks)))
        return "".join(out)

    def letters(self, some, inks):
        groups = {}
        for i in np.flatnonzero(some):
            g = self.set_[i]
            groups.setdefault(inks[g[5]] if isinstance(g[5], int) else g[5], []).append(g)
        out = ""
        f = lambda v: " ".join(("%.1f" % x).removesuffix(".0") for x in v)
        for ink, g in groups.items():
            x, y, a, s = np.array([v[1:5] for v in g]).T
            out += '<text fill="%s" x="%s" y="%s" rotate="%s">%s</text>' % (ink, f(x - np.cos(rad(a)) * s / 2), f(y - np.sin(rad(a)) * s / 2),
                                                                          " ".join("%d" % v for v in a), escape("".join(v[0] for v in g)))
        return out

    def caption(self, name, h):
        x, y, w, ink = PLACE[name]
        big, small = (30, 15) if self.wide else (22, 13)
        if not self.wide:
            x, y, w = 52 if name in ("Super-Cage", "openclaw", "sub2api") else 20, h - 92, 320 if name in ("openclaw", "sub2api") else 330
        self.type(x, y, name, big, ink)
        facts = "★ {stars:%s}" % REPO.get(name, name)
        if self.wide:
            self.type(x, y + 28, facts + (" · {prs:%s} %s" % (REPO[name], SAY[self.lang]["merged"]) if name in REPO else ""), 17, ink)
            y += 28
        else:
            self.type(x + width(name, big) + 14, y, facts + (" · {prs:%s} %s" % (REPO[name], "PRs" if self.lang == "en" else "个 PR") if name in REPO else ""), 14, ink)
        for j, s in enumerate(wrap(SAY[self.lang][name], small, w)):
            self.type(x, y + 28 + j * small * 1.5, s, small, ink)

    def on_hero(self, h, y0):
        if self.wide:
            self.type(820, 40, SAY[self.lang]["hero"], 17, WHITE, ' text-anchor="end"')
        else:
            self.type(406, 26, SAY[self.lang]["hero"], 13, WHITE, ' text-anchor="end"')

    def on_year(self, h, y0):
        em, w = (19, 690) if self.wide else (15, 350)
        for j, s in enumerate(wrap(SAY[self.lang]["intro"], em, w)):
            self.type(40 if self.wide else 20, (58 if self.wide else 40) + j * em * 1.5, s, em, RED)
        a, b = self.marks["spring"], self.marks["winter"]
        weeks, step = (53, 15) if self.wide else (26, 13.5)
        dy = 0 if self.wide else 0
        ramp = "·-+#@" if self.lang == "en" else "·一工忙肝"
        self.used |= set(ramp)
        for i in range(weeks):
            at = int(a + (b - a) * (i + .5) / weeks)
            p, n = self.p[at] - [0, y0 - dy], self.nrm[at]
            turn = np.degrees(np.arctan2(-n[0], n[1]))
            for d in range(7):
                x, y = p + n * ((d - 3) * step + 4.6)
                self.top_.append('<text class="d" transform="translate(%.1f %.1f)rotate(%.0f)">{day:%d:%d:%s}</text>' % (x, y, turn, weeks - i, d, ramp))
        foot = SAY[self.lang]["year" if self.wide else "year-s"]
        if self.wide:
            self.type(40, 418, " ".join(foot) if self.lang == "en" else "".join(foot), 15, BLUE)
        else:
            for j, s in enumerate(foot):
                self.type(20, h - 34 + j * 20, s, 13, BLUE)

    def on_upstream(self, h, y0):
        a = self.marks["river"]
        n0 = [s[0] for s in SECTIONS].index("upstream") + 1
        end = int(np.flatnonzero(self.p[:, 1] > self.tops[n0] - 6)[0])
        q, n = self.p[a:end], self.nrm[a:end]
        rise = self.rise
        gate = {1: 236, 3: 172, 4: 132, 5: 92, -1: 330}
        streams = []
        for lanes, name, ink in STREAMS:
            for j, k in enumerate(lanes):
                lane = q + n * (k * self.gap + rise) - [0, y0]
                t = np.linspace(0, 1, 400)[:, None]
                src = np.array([870 * self.k, (gate[lanes[0]] - np.sign(k) * j * 12) * self.k])
                p0, p3 = src, lane[0]
                d = lane[4] - lane[0]
                d /= np.hypot(*d)
                run = (p0[0] - p3[0]) * .5
                into = p0 * (1 - t) ** 3 + 3 * (p0 - [run, 0]) * t * (1 - t) ** 2 + 3 * (p3 - d * run) * t * t * (1 - t) + p3 * t ** 3
                self.lift(into[::4], self.em * .8)
                streams.append((np.concatenate([into[:-1], lane[:len(lane) - int(abs(k) * 11 * self.k)]]), name + " · ", ink))
        for s in streams:
            self.strand(*s)
        if self.wide:
            self.type(36, 128, "{prs}", 112, BLUE)
            for j, s in enumerate(wrap(SAY[self.lang]["upstream"], 17, 290)):
                self.type(186, 72 + j * 26, s, 17, BLUE)
        else:
            self.type(18, 72, "{prs}", 58, BLUE)
            for j, s in enumerate(wrap(SAY[self.lang]["upstream"], 13, 200)):
                self.type(96, 40 + j * 19, s, 13, BLUE)

    def on_hi(self, h, y0):
        if self.wide:
            self.type(560, 330, "ymy_live@outlook.com", 21, BLUE)
            self.type(560, 362, "cornna.xyz", 21, BLUE)
        else:
            self.type(20, h - 50, "ymy_live@outlook.com", 18, BLUE)
            self.type(20, h - 22, "cornna.xyz", 18, BLUE)


if __name__ == "__main__":
    out = ROOT / "plates"
    out.mkdir(exist_ok=True)
    paper()
    line = draw()
    for lang in ("en", "zh"):
        for wide in (True, False):
            sheet, total = Sheet(line, lang, wide), 0
            for i, (name, _) in enumerate(SECTIONS):
                svg = sheet.slice(name)
                total += len(svg)
                (out / ("%02d-%s-%s-%s.svg" % (i, name.lower(), lang, "wide" if wide else "narrow"))).write_text(svg)
            print(lang, "wide" if wide else "narrow", total // 1024, "KB", sheet.tops)
