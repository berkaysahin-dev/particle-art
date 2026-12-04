"""Draws the New Year tree as a black-and-white engraving and saves it as tree.png.
newyear.py turns that image into particles."""
import math
import random

from PIL import Image, ImageChops, ImageDraw, ImageFont

S = 2                          # supersampling
W, H = 1000, 1400
CX = 500
TOP, BASE = 285, 985           # tip of the tree, bottom of the lowest tier
HALF = 390                     # half width of the lowest tier
TIERS = 6
rnd = random.Random(2027)

img = Image.new("L", (W * S, H * S), 255)
d = ImageDraw.Draw(img)


def P(x, y):
    return (round(x * S), round(y * S))


def line(pts, w=2.0, fill=0):
    d.line([P(*p) for p in pts], fill=fill, width=max(1, round(w * S)), joint="curve")


def bez(p0, p1, p2, p3, n=30):
    out = []
    for i in range(n + 1):
        t = i / n
        a, b, c, e = (1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t * t, t ** 3
        out.append((a * p0[0] + b * p1[0] + c * p2[0] + e * p3[0],
                    a * p0[1] + b * p1[1] + c * p2[1] + e * p3[1]))
    return out


def quad(p0, p1, p2, n=24):
    return bez(p0, (p0[0] + (p1[0] - p0[0]) * 2 / 3, p0[1] + (p1[1] - p0[1]) * 2 / 3),
               (p2[0] + (p1[0] - p2[0]) * 2 / 3, p2[1] + (p1[1] - p2[1]) * 2 / 3), p2, n)


def mask_of(polys):
    m = Image.new("L", img.size, 0)
    md = ImageDraw.Draw(m)
    for poly in polys:
        md.polygon([P(*p) for p in poly], fill=255)
    return m


def hatch(mask, angle, gap, w=1.1, box=None):
    """parallel lines at `angle`, only where `mask` is set"""
    layer = Image.new("L", img.size, 0)
    ld = ImageDraw.Draw(layer)
    x0, y0, x1, y1 = box or (0, 0, W, H)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    span = math.hypot(x1 - x0, y1 - y0)
    dx, dy = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    k = -span
    while k < span:
        px, py = cx - dy * k, cy + dx * k
        ld.line([P(px - dx * span, py - dy * span), P(px + dx * span, py + dy * span)], fill=255,
                width=max(1, round(w * S)))
        k += gap
    img.paste(0, (0, 0), ImageChops.multiply(layer, mask))


# ================================================================ tiers, bottom first
def tier_geometry(i):
    yb = TOP + (BASE - TOP) * (i + 1) / TIERS
    ya = TOP if i == 0 else yb - (BASE - TOP) / TIERS * 1.75
    hw = HALF * (yb - TOP) / (BASE - TOP) + 24
    return ya, yb, hw


for i in reversed(range(TIERS)):
    ya, yb, hw = tier_geometry(i)
    n = 4 + i
    tips = [(CX - hw + 2 * hw * k / (n - 1) * 1.0, yb + 16 - 6 * abs(k / (n - 1) - .5)) for k in range(n)]
    tips[0] = (CX - hw, yb + 4)
    tips[-1] = (CX + hw, yb + 4)
    # outline: concave sides, frond tips along the bottom
    left = bez((CX, ya), (CX - hw * .25, ya + (yb - ya) * .45), (CX - hw * .7, yb - (yb - ya) * .1), tips[0])
    bottom = []
    for k in range(n - 1):
        a, b = tips[k], tips[k + 1]
        mid = ((a[0] + b[0]) / 2, min(a[1], b[1]) - 20)
        bottom += quad(a, (a[0] + (mid[0] - a[0]) * .3, mid[1] + 2), mid, 10)[:-1]
        bottom += quad(mid, (b[0] - (b[0] - mid[0]) * .3, mid[1] + 2), b, 10)[:-1]
    bottom.append(tips[-1])
    right = bez(tips[-1], (CX + hw * .7, yb - (yb - ya) * .1), (CX + hw * .25, ya + (yb - ya) * .45), (CX, ya))
    outline = left + bottom + right
    region = mask_of([outline])
    img.paste(255, (0, 0), region)                       # this tier hides the one behind it

    # shading: underside of the tier and the outer flanks
    band = [(x, y) for x, y in bottom] + [(CX + hw * .92, yb - 52), (CX - hw * .92, yb - 52)]
    hatch(ImageChops.multiply(region, mask_of([band])), 68, 5.2, 1.0, (CX - hw, yb - 70, CX + hw, yb + 30))
    for s in (-1, 1):
        flank = [(CX + s * hw * .35, ya + (yb - ya) * .45), (CX + s * hw * 1.05, yb + 20), (CX + s * hw * .55, yb + 20)]
        hatch(ImageChops.multiply(region, mask_of([flank])), 90 - s * 35, 6.5, .9, (CX - hw, ya, CX + hw, yb + 30))

    # branch ribs from the trunk out to each frond tip, with needles along them
    root_y = ya + (yb - ya) * .3
    for k, tip in enumerate(tips):
        sag = 18 + 10 * abs(tip[0] - CX) / hw
        root = (CX + (tip[0] - CX) * .04, root_y + (yb - ya) * .12 * abs(tip[0] - CX) / hw)
        rib = quad(root, ((root[0] + tip[0]) / 2, (root[1] + tip[1]) / 2 + sag), tip, 26)
        line(rib, 1.6)
        for j in range(2, len(rib) - 1):
            x, y = rib[j]
            tx, ty = rib[j + 1][0] - rib[j - 1][0], rib[j + 1][1] - rib[j - 1][1]
            tl = math.hypot(tx, ty) or 1
            tx, ty = tx / tl, ty / tl
            L = 9 + 6 * (j / len(rib))
            for side in (-1, 1):
                a = math.atan2(ty, tx) + side * math.radians(38)
                line([(x, y), (x + L * math.cos(a), y + L * math.sin(a) + 3)], 1.0)
    d.line([P(*p) for p in outline], fill=0, width=round(2.6 * S), joint="curve")

# ================================================================ string of lights
def tree_half_width(y):
    return HALF * (y - TOP) / (BASE - TOP) + 10

anchors = []
for k in range(56):
    t = k / 55
    y = TOP + 70 + (BASE - TOP - 110) * t
    a = t * 4.6 * 2 * math.pi
    anchors.append((CX + tree_half_width(y) * .9 * math.sin(a), y + 10 * math.cos(a), math.cos(a)))
for (x0, y0, z0), (x1, y1, z1) in zip(anchors, anchors[1:]):
    if z0 > .05 and z1 > .05:
        seg = quad((x0, y0), ((x0 + x1) / 2, (y0 + y1) / 2 + 9), (x1, y1), 10)
        line(seg, 1.6)
for x, y, z in anchors[1::2]:
    if z > .15:
        d.ellipse([P(x - 4.5, y - 2), P(x + 4.5, y + 9)], fill=0)
        d.rectangle([P(x - 2.5, y - 4), P(x + 2.5, y)], fill=0)
        for a in (-60, -90, -120, 0, 180):
            r0, r1 = 9, 15
            line([(x + r0 * math.cos(math.radians(a)), y + 3 + r0 * math.sin(math.radians(a))),
                  (x + r1 * math.cos(math.radians(a)), y + 3 + r1 * math.sin(math.radians(a)))], .9)

# ================================================================ baubles
spots = []
tries = 0
while len(spots) < 20 and tries < 4000:
    tries += 1
    y = rnd.uniform(TOP + 150, BASE - 30)
    x = CX + rnd.uniform(-1, 1) * tree_half_width(y) * .78
    if all(math.hypot(x - a, y - b) > 78 for a, b, _ in spots):
        spots.append((x, y, rnd.uniform(17, 25)))
for k, (x, y, r) in enumerate(spots):
    ball = [(x + r * math.cos(a / 30 * math.pi), y + r * math.sin(a / 30 * math.pi)) for a in range(60)]
    img.paste(255, (0, 0), mask_of([ball]))
    shade = [(x + r * math.cos(a / 30 * math.pi), y + r * math.sin(a / 30 * math.pi)) for a in range(-14, 30)]
    shade += [(x - r * .35 + r * .95 * math.cos(a / 30 * math.pi), y - r * .35 + r * .95 * math.sin(a / 30 * math.pi))
              for a in range(30, -15, -1)]
    hatch(ImageChops.multiply(mask_of([ball]), mask_of([shade])), 45, 3.6, .9, (x - r, y - r, x + r, y + r))
    if k % 3 == 0:
        line([(x - r * .92, y - r * .25), (x + r * .92, y - r * .25)], 1.4)
        line([(x - r * .92, y + r * .25), (x + r * .92, y + r * .25)], 1.4)
    d.ellipse([P(x - r, y - r), P(x + r, y + r)], outline=0, width=round(2.4 * S))
    d.rectangle([P(x - 6, y - r - 8), P(x + 6, y - r + 1)], fill=0)
    d.arc([P(x - 5, y - r - 18), P(x + 5, y - r - 6)], 180, 360, fill=0, width=round(1.6 * S))
    d.arc([P(x - r * .62, y - r * .62), P(x + r * .05, y + r * .05)], 195, 255, fill=0, width=round(2 * S))

# ================================================================ star
def star(cx, cy, r_out, r_in):
    return [(cx + (r_out if k % 2 == 0 else r_in) * math.cos(-math.pi / 2 + k * math.pi / 5),
             cy + (r_out if k % 2 == 0 else r_in) * math.sin(-math.pi / 2 + k * math.pi / 5)) for k in range(10)]

sy = TOP - 46
outer = star(CX, sy, 74, 30)
img.paste(255, (0, 0), mask_of([outer]))
for k in range(10):                                         # faceted, half of each point shaded
    a, b = outer[k], outer[(k + 1) % 10]
    if k % 2 == 0:
        hatch(mask_of([[(CX, sy), a, b]]), 20, 3.4, .9, (CX - 80, sy - 80, CX + 80, sy + 80))
    line([(CX, sy), a], 1.4)
line(outer + [outer[0]], 3.2)
for k in range(24):
    a = k * math.pi / 12 + math.pi / 24
    r0, r1 = 96, 96 + (64 if k % 2 else 30)
    line([(CX + r0 * math.cos(a), sy + r0 * math.sin(a)), (CX + r1 * math.cos(a), sy + r1 * math.sin(a))], 1.4)

# ================================================================ trunk
trunk = [(CX - 30, BASE - 10), (CX + 30, BASE - 10), (CX + 36, BASE + 60), (CX - 36, BASE + 60)]
img.paste(255, (0, 0), mask_of([trunk]))
hatch(mask_of([trunk]), 88, 5, 1.0, (CX - 40, BASE - 10, CX + 40, BASE + 60))
line(trunk + [trunk[0]], 2.4)

# ================================================================ gifts in perspective
def gift(x, y, w, h, dep, pattern):
    """front face at (x, y) size w x h; the box recedes up and to the right by `dep`"""
    ox, oy = dep * .75, -dep * .55
    front = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    side = [(x + w, y), (x + w + ox, y + oy), (x + w + ox, y + h + oy), (x + w, y + h)]
    top = [(x, y), (x + ox, y + oy), (x + w + ox, y + oy), (x + w, y)]
    whole = mask_of([front, side, top])
    img.paste(255, (0, 0), whole)
    hatch(mask_of([side]), 60, 4.2, 1.0, (x + w, y + oy, x + w + ox, y + h))
    hatch(mask_of([side]), -20, 6.5, .9, (x + w, y + oy, x + w + ox, y + h))
    fm = mask_of([front])
    if pattern == "stripes":
        hatch(fm, 45, 22, 5, (x, y, x + w, y + h))
    elif pattern == "dots":
        for gx in range(int(x + 14), int(x + w - 6), 26):
            for gy in range(int(y + 14), int(y + h - 6), 26):
                d.ellipse([P(gx - 4, gy - 4), P(gx + 4, gy + 4)], fill=0)
    else:
        for gx in range(int(x + 22), int(x + w - 10), 40):
            for gy in range(int(y + 22), int(y + h - 10), 40):
                for k in range(3):
                    a = k * math.pi / 3
                    line([(gx - 8 * math.cos(a), gy - 8 * math.sin(a)), (gx + 8 * math.cos(a), gy + 8 * math.sin(a))], 1.3)
    # ribbon: down the front, across the top, around the side
    rw = 13
    cx = x + w / 2
    ribbon_front = [(cx - rw, y), (cx + rw, y), (cx + rw, y + h), (cx - rw, y + h)]
    ribbon_top = [(cx - rw, y), (cx + rw, y), (cx + rw + ox, y + oy), (cx - rw + ox, y + oy)]
    my = y + h / 2
    ribbon_side = [(x + w, my - rw * .8), (x + w + ox, my - rw * .8 + oy), (x + w + ox, my + rw * .8 + oy), (x + w, my + rw * .8)]
    for poly in (ribbon_front, ribbon_top, ribbon_side):
        img.paste(255, (0, 0), mask_of([poly]))
        line(poly + [poly[0]], 1.8)
    line([(cx, y + 4), (cx, y + h - 4)], 1.0)
    # bow: two loops and two tails, sitting in the middle of the lid
    bx, by = cx + ox / 2, y + oy / 2
    for s in (-1, 1):
        loop = bez((bx, by), (bx + s * 20, by - 55), (bx + s * 75, by - 40), (bx + s * 48, by - 4), 24) + \
            bez((bx + s * 48, by - 4), (bx + s * 30, by + 8), (bx + s * 10, by + 4), (bx, by), 12)
        img.paste(255, (0, 0), mask_of([loop]))
        hatch(mask_of([loop[6:18] + [(bx, by)]]), 30 * s, 4, .9, (bx - 80, by - 60, bx + 80, by + 10))
        line(loop, 2.4)
        tail = bez((bx, by), (bx + s * 8, by + 10), (bx + s * 18, by + 16), (bx + s * 26, by + 24), 12)
        line(tail, 2.4)
        line([tail[-1], (tail[-1][0] - s * 9, tail[-1][1] - 3)], 2.0)
    d.ellipse([P(bx - 9, by - 8), P(bx + 9, by + 8)], fill=0)
    for poly in (front, side, top):
        line(poly + [poly[0]], 2.6)

gift(CX - 380, BASE + 30, 190, 130, 70, "stars")
gift(CX + 170, BASE + 50, 160, 110, 60, "dots")
gift(CX - 150, BASE + 95, 130, 90, 50, "stripes")

# ================================================================ snowflakes
def snowflake(cx, cy, r):
    for k in range(6):
        a = k * math.pi / 3 + math.pi / 6
        ex, ey = cx + r * math.cos(a), cy + r * math.sin(a)
        line([(cx, cy), (ex, ey)], 1.8)
        for f, L in ((.4, .3), (.68, .24)):
            bx, by = cx + r * f * math.cos(a), cy + r * f * math.sin(a)
            for s in (-1, 1):
                b = a + s * math.radians(50)
                line([(bx, by), (bx + r * L * math.cos(b), by + r * L * math.sin(b))], 1.4)
    d.ellipse([P(cx - 3, cy - 3), P(cx + 3, cy + 3)], fill=0)

for cx, cy, r in [(110, 230, 34), (880, 170, 42), (150, 600, 24), (905, 520, 30), (85, 930, 32),
                  (935, 880, 26), (255, 115, 18), (760, 330, 18), (230, 400, 14), (835, 720, 16)]:
    snowflake(cx, cy, r)

# ================================================================ 2027
try:
    font = ImageFont.truetype("georgiab.ttf", 150 * S)
except OSError:
    font = ImageFont.load_default(150 * S)
txt = "2027"
tw = d.textlength(txt, font=font)
d.text(((W * S - tw) / 2, 1225 * S), txt, font=font, fill=0)
line([(CX - 230, 1215), (CX - 40, 1215)], 1.6)
line([(CX + 40, 1215), (CX + 230, 1215)], 1.6)
for s in (-1, 1):
    d.polygon([P(CX + s * 20, 1207), P(CX + s * 20 + 8, 1215), P(CX + s * 20, 1223), P(CX + s * 20 - 8, 1215)], fill=0)

img.resize((W, H), Image.LANCZOS).save("tree.png")
print("saved tree.png")
