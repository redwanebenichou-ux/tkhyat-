#!/usr/bin/env python3
"""Build the TEKHYAT N11 Dacia Sandero Stepway (Mk III) model.

The model is procedural and made for this game: metres, +Y up, +Z forward,
ground at Y=0, and the node/material names the game expects
(body / glass / headlights / brake_lights / plate_front / plate_rear /
trim / wheel_FL / wheel_FR / wheel_RL / wheel_RR, paint recoloured by
the garage).
"""

import base64
import json
import math
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "models" / "cars" / "dacia-sandero-stepway.glb"

WHEEL_Y = 0.326
WHEEL_X = 0.76
WHEEL_FRONT_Z = 1.24
WHEEL_REAR_Z = -1.36


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def norm(a):
    length = math.sqrt(sum(v * v for v in a)) or 1.0
    return tuple(v / length for v in a)


def rotate(p, rot=(0.0, 0.0, 0.0)):
    x, y, z = p
    rx, ry, rz = rot
    if rx:
        c, s = math.cos(rx), math.sin(rx)
        y, z = y * c - z * s, y * s + z * c
    if ry:
        c, s = math.cos(ry), math.sin(ry)
        x, z = x * c + z * s, -x * s + z * c
    if rz:
        c, s = math.cos(rz), math.sin(rz)
        x, y = x * c - y * s, x * s + y * c
    return (x, y, z)


class Geom:
    def __init__(self):
        self.verts = []
        self.normals = []
        self.uvs = []
        self.indices = []

    def vertex(self, p, n=(0.0, 1.0, 0.0), uv=(0.0, 0.0)):
        self.verts.append(tuple(float(v) for v in p))
        self.normals.append(norm(n))
        self.uvs.append(tuple(float(v) for v in uv))
        return len(self.verts) - 1

    def tri(self, a, b, c):
        self.indices.extend((a, b, c))

    def polygon(self, points, uvs=None):
        # Newell normal, then a fan. Points must be ordered around the face.
        n = [0.0, 0.0, 0.0]
        for i, p in enumerate(points):
            q = points[(i + 1) % len(points)]
            n[0] += (p[1] - q[1]) * (p[2] + q[2])
            n[1] += (p[2] - q[2]) * (p[0] + q[0])
            n[2] += (p[0] - q[0]) * (p[1] + q[1])
        normal = norm(n)
        ids = [
            self.vertex(p, normal, uvs[i] if uvs else (0.0, 0.0))
            for i, p in enumerate(points)
        ]
        for i in range(1, len(ids) - 1):
            self.tri(ids[0], ids[i], ids[i + 1])
        return ids

    def quad(self, a, b, c, d):
        self.polygon([a, b, c, d])

    def box(self, center, size, rot=(0.0, 0.0, 0.0)):
        hx, hy, hz = (size[0] / 2, size[1] / 2, size[2] / 2)
        corners = [
            (-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
            (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz),
        ]
        pts = []
        for p in corners:
            r = rotate(p, rot)
            pts.append((center[0] + r[0], center[1] + r[1], center[2] + r[2]))
        for face in (
            (0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
            (3, 7, 6, 2), (1, 2, 6, 5), (0, 4, 7, 3),
        ):
            self.polygon([pts[i] for i in face])

    def prism_xy(self, points, z0, z1):
        """Extrude an XY polygon between two Z planes."""
        front = [(x, y, z1) for x, y in points]
        back = [(x, y, z0) for x, y in points]
        self.polygon(front)
        self.polygon(list(reversed(back)))
        for i in range(len(points)):
            j = (i + 1) % len(points)
            self.quad(back[i], back[j], front[j], front[i])

    def prism_zy(self, points, x0, x1):
        """Extrude a ZY polygon between two X planes."""
        outer = [(x1, y, z) for z, y in points]
        inner = [(x0, y, z) for z, y in points]
        if x1 > x0:
            self.polygon(outer)
            self.polygon(list(reversed(inner)))
        else:
            self.polygon(list(reversed(outer)))
            self.polygon(inner)
        for i in range(len(points)):
            j = (i + 1) % len(points)
            self.quad(inner[i], inner[j], outer[j], outer[i])

    def cylinder_between(self, p1, p2, radius, segments=14, caps=True):
        axis = norm(sub(p2, p1))
        helper = (0.0, 1.0, 0.0) if abs(axis[1]) < 0.9 else (1.0, 0.0, 0.0)
        u = norm(cross(axis, helper))
        v = norm(cross(axis, u))
        rings = []
        for p in (p1, p2):
            ring = []
            for i in range(segments):
                a = 2 * math.pi * i / segments
                d = tuple(u[k] * math.cos(a) + v[k] * math.sin(a) for k in range(3))
                ring.append(self.vertex(
                    tuple(p[k] + d[k] * radius for k in range(3)), d))
            rings.append(ring)
        for i in range(segments):
            j = (i + 1) % segments
            self.tri(rings[0][i], rings[1][i], rings[1][j])
            self.tri(rings[0][i], rings[1][j], rings[0][j])
        if caps:
            for p, ring, flip in ((p1, rings[0], True), (p2, rings[1], False)):
                c = self.vertex(p, tuple(-a for a in axis) if flip else axis)
                for i in range(segments):
                    j = (i + 1) % segments
                    if flip:
                        self.tri(c, ring[j], ring[i])
                    else:
                        self.tri(c, ring[i], ring[j])

    def torus_arc_x(self, center, radius, tube, arc_segments=22, tube_segments=10):
        rings = []
        for i in range(arc_segments + 1):
            theta = math.pi * i / arc_segments  # +Z -> top -> -Z
            radial = (0.0, math.sin(theta), math.cos(theta))
            c = (
                center[0],
                center[1] + radius * radial[1],
                center[2] + radius * radial[2],
            )
            ring = []
            for j in range(tube_segments):
                phi = 2 * math.pi * j / tube_segments
                d = (
                    math.cos(phi),
                    radial[1] * math.sin(phi),
                    radial[2] * math.sin(phi),
                )
                ring.append(self.vertex(
                    tuple(c[k] + d[k] * tube for k in range(3)), d))
            rings.append(ring)
        for i in range(arc_segments):
            for j in range(tube_segments):
                k = (j + 1) % tube_segments
                self.tri(rings[i][j], rings[i + 1][j], rings[i + 1][k])
                self.tri(rings[i][j], rings[i + 1][k], rings[i][k])

    def disc_x(self, center, radius, segments=28):
        sign = 1 if center[0] >= 0 else -1
        c = self.vertex(center, (sign, 0.0, 0.0))
        ring = []
        for i in range(segments):
            a = 2 * math.pi * i / segments
            ring.append(self.vertex(
                (center[0], center[1] + radius * math.sin(a),
                 center[2] + radius * math.cos(a)),
                (sign, 0.0, 0.0)))
        for i in range(segments):
            j = (i + 1) % segments
            if sign > 0:
                self.tri(c, ring[j], ring[i])
            else:
                self.tri(c, ring[i], ring[j])

    def loft(self, profiles):
        """Loft closed profiles (same point count), with end caps."""
        rings = []
        for profile in profiles:
            rings.append([self.vertex(p) for p in profile])
        count = len(profiles[0])
        for i in range(len(profiles) - 1):
            for j in range(count):
                k = (j + 1) % count
                self.tri(rings[i][j], rings[i][k], rings[i + 1][k])
                self.tri(rings[i][j], rings[i + 1][k], rings[i + 1][j])
        for profile, ring, flip in (
            (profiles[0], rings[0], True),
            (profiles[-1], rings[-1], False),
        ):
            center = tuple(sum(p[k] for p in profile) / count for k in range(3))
            c = self.vertex(center)
            for j in range(count):
                k = (j + 1) % count
                if flip:
                    self.tri(c, ring[k], ring[j])
                else:
                    self.tri(c, ring[j], ring[k])
        self.smooth_normals()

    def lathe_x(self, profile, segments=40):
        """Revolve an (x, radius) profile around the X axis."""
        rings = []
        for x, r in profile:
            ring = []
            for i in range(segments + 1):
                a = 2 * math.pi * i / segments
                ring.append(self.vertex((x, r * math.sin(a), r * math.cos(a))))
            rings.append(ring)
        for i in range(len(profile) - 1):
            for j in range(segments):
                self.tri(rings[i][j], rings[i + 1][j], rings[i + 1][j + 1])
                self.tri(rings[i][j], rings[i + 1][j + 1], rings[i][j + 1])
        self.smooth_normals()

    def smooth_normals(self):
        acc = [[0.0, 0.0, 0.0] for _ in self.verts]
        for i in range(0, len(self.indices), 3):
            a, b, c = self.indices[i:i + 3]
            n = cross(sub(self.verts[b], self.verts[a]),
                      sub(self.verts[c], self.verts[a]))
            for idx in (a, b, c):
                for k in range(3):
                    acc[idx][k] += n[k]
        self.normals = [norm(tuple(v)) for v in acc]

    def merged(self, other):
        offset = len(self.verts)
        self.verts.extend(other.verts)
        self.normals.extend(other.normals)
        self.uvs.extend(other.uvs)
        self.indices.extend(i + offset for i in other.indices)
        return self

    def mirrored_x(self):
        out = Geom()
        out.verts = [(-x, y, z) for x, y, z in self.verts]
        out.normals = [(-x, y, z) for x, y, z in self.normals]
        out.uvs = list(self.uvs)
        for i in range(0, len(self.indices), 3):
            a, b, c = self.indices[i:i + 3]
            out.indices.extend((a, c, b))
        return out


def interp(keys, z):
    if z <= keys[0][0]:
        return keys[0][1:]
    for a, b in zip(keys, keys[1:]):
        if z <= b[0]:
            t = (z - a[0]) / (b[0] - a[0])
            return tuple(a[i] + (b[i] - a[i]) * t for i in range(1, len(a)))
    return keys[-1][1:]


def arch_height(z):
    best = 0.0
    for centre in (WHEEL_FRONT_Z, WHEEL_REAR_Z):
        dz = abs(z - centre)
        if dz < 0.405:
            best = max(best, WHEEL_Y + math.sqrt(0.405 ** 2 - dz ** 2))
    return best


PROFILE_X = [0, .42, .74, .92, 1, 1, .985, .90, .62, .30, 0,
             -.30, -.62, -.90, -.985, -1, -1, -.92, -.74, -.42]


def body_profile(z, half_w, bottom, shoulder, top):
    arch = arch_height(z)
    side_bottom = max(bottom + 0.02, arch - 0.11)
    arch_low = max(0.40, arch - 0.02)
    mid_low = max(0.62, arch + 0.03)
    ys = [
        bottom, bottom, side_bottom, arch_low, mid_low, shoulder - 0.13,
        shoulder, top - 0.035, top - 0.008, top - 0.002, top,
        top - 0.002, top - 0.008, top - 0.035, shoulder, shoulder - 0.13,
        mid_low, arch_low, side_bottom, bottom,
    ]
    return [(f * half_w, y, z) for f, y in zip(PROFILE_X, ys)]


def cabin_profile(z, half_w, bottom, shoulder, top):
    ys = [
        bottom, bottom, bottom + 0.03, bottom + 0.16, shoulder - 0.16,
        shoulder - 0.05, shoulder, top - 0.045, top - 0.010, top - 0.002, top,
        top - 0.002, top - 0.010, top - 0.045, shoulder, shoulder - 0.05,
        shoulder - 0.16, bottom + 0.16, bottom + 0.03, bottom,
    ]
    return [(f * half_w, y, z) for f, y in zip(PROFILE_X, ys)]


def build_body():
    # z, half width, bottom, shoulder, top
    keys = [
        (-2.04, .76, .36, .92, 1.00),
        (-1.99, .855, .29, .97, 1.045),
        (-1.88, .885, .24, 1.00, 1.06),
        (-1.70, .89, .22, 1.01, 1.06),
        (-1.00, .89, .22, 1.015, 1.055),
        (-0.30, .885, .22, 1.02, 1.05),
        (0.35, .885, .22, 1.015, 1.04),
        (0.78, .89, .22, 1.00, 1.015),
        (1.05, .89, .22, .97, .995),
        (1.45, .89, .22, .94, .965),
        (1.78, .885, .24, .915, .94),
        (1.95, .855, .29, .875, .915),
        (2.04, .77, .37, .83, .885),
    ]
    zs = [k[0] for k in keys]
    for centre in (WHEEL_REAR_Z, WHEEL_FRONT_Z):
        zs.extend(centre + d for d in
                  (-.405, -.35, -.27, -.18, -.09, 0, .09, .18, .27, .35, .405))
    zs = sorted(set(round(z, 3) for z in zs))
    lower = Geom()
    lower.loft([body_profile(z, *interp(keys, z)) for z in zs])

    cabin_keys = [
        (-1.82, .68, .97, 1.08, 1.10),
        (-1.70, .725, .97, 1.20, 1.25),
        (-1.52, .75, .97, 1.40, 1.50),
        (-1.30, .755, .97, 1.425, 1.545),
        (-0.40, .75, .97, 1.435, 1.552),
        (0.18, .74, .97, 1.43, 1.548),
        (0.44, .72, .97, 1.40, 1.50),
        (0.74, .705, .97, 1.16, 1.26),
        (1.04, .69, .97, 1.03, 1.075),
    ]
    cabin = Geom()
    cabin.loft([cabin_profile(z, *interp(cabin_keys, z))
                for z in [k[0] for k in cabin_keys]])
    return lower.merged(cabin)


def build_glass():
    g = Geom()
    # Windshield and rear window.
    g.quad((-0.64, 1.055, 1.015), (0.64, 1.055, 1.015),
           (0.585, 1.49, 0.465), (-0.585, 1.49, 0.465))
    g.quad((0.62, 1.10, -1.805), (-0.62, 1.10, -1.805),
           (-0.575, 1.485, -1.545), (0.575, 1.485, -1.545))
    for sign in (1, -1):
        x = sign * 0.763
        front = [(x, 1.075, 0.72), (x, 1.425, 0.40),
                 (x, 1.445, -0.04), (x, 1.075, -0.04)]
        rear = [(x, 1.075, -0.13), (x, 1.44, -0.13),
                (x, 1.43, -0.94), (x, 1.19, -1.34), (x, 1.075, -1.24)]
        if sign < 0:
            front.reverse()
            rear.reverse()
        g.polygon(front)
        g.polygon(rear)
    return g


def build_trim():
    """Returns {material_name: Geom} for the trim node."""
    black = Geom()       # black_plastic
    gloss = Geom()       # black_gloss
    chrome = Geom()      # chrome
    silver = Geom()      # silver_trim
    copper = Geom()      # accent_copper

    # Underbody and dark wheel-well backs.
    black.box((0, 0.20, 0), (1.52, 0.10, 3.72))
    for sign in (1, -1):
        for z in (WHEEL_FRONT_Z, WHEEL_REAR_Z):
            black.disc_x((sign * 0.63, WHEEL_Y, z), 0.40)
            black.torus_arc_x((sign * 0.892, WHEEL_Y, z), 0.402, 0.044)
        # Rocker cladding between the arches.
        black.box((sign * 0.895, 0.315, -0.06), (0.045, 0.20, 1.78))
        # Stepway side moulding with a copper pinstripe.
        x0, x1 = sign * 0.888, sign * 0.912
        black.prism_zy(
            [(0.74, 0.50), (0.66, 0.62), (-0.72, 0.58), (-0.80, 0.47)], x0, x1)
        copper.box((sign * 0.914, 0.575, -0.03), (0.012, 0.018, 1.34),
                   rot=(0.018 * sign, 0, 0))
        # Door seams, beltline and handles.
        for z in (0.64, -0.16, -1.00):
            gloss.box((sign * 0.892, 0.72, z), (0.014, 0.58, 0.016))
        gloss.box((sign * 0.892, 1.015, -0.18), (0.014, 0.022, 1.72))
        for z in (0.36, -0.44):
            chrome.box((sign * 0.900, 0.925, z), (0.030, 0.035, 0.17))
        # B and C pillars over the glass.
        gloss.box((sign * 0.766, 1.26, -0.085), (0.018, 0.39, 0.075))
        gloss.box((sign * 0.766, 1.25, -1.08), (0.018, 0.36, 0.10),
                  rot=(-0.42, 0, 0))
        # Mirrors.
        black.box((sign * 0.875, 1.06, 0.70), (0.16, 0.035, 0.05))
        black.box((sign * 0.955, 1.10, 0.68), (0.075, 0.15, 0.23))
        gloss.box((sign * 0.955, 1.10, 0.562), (0.065, 0.125, 0.012))
        copper.box((sign * 0.995, 1.045, 0.68), (0.012, 0.025, 0.18))
        # Roof rails and feet.
        silver.cylinder_between(
            (sign * 0.52, 1.588, 0.28), (sign * 0.52, 1.588, -1.18), 0.026, 12)
        for z in (0.22, -0.45, -1.10):
            black.box((sign * 0.52, 1.562, z), (0.07, 0.045, 0.13))
        # Headlight / taillight housings.
        gloss.prism_xy(
            [(sign * x, y) for x, y in
             ((.32, .755), (.79, .775), (.845, .875), (.69, .935), (.36, .915))],
            2.012, 2.048)
        gloss.prism_xy(
            [(sign * x, y) for x, y in
             ((.34, .905), (.80, .915), (.845, 1.005), (.68, 1.055), (.38, 1.035))],
            -2.048, -2.012)
        # Fog lamp bezels and rear reflectors.
        black.cylinder_between(
            (sign * 0.63, 0.475, 2.015), (sign * 0.63, 0.475, 2.055), 0.075, 18)
        copper.box((sign * 0.68, 0.42, -2.052), (0.20, 0.035, 0.018))

    # Front grille, chrome bars and the Dacia link badge (abstracted).
    gloss.prism_xy([(-.50, .665), (.50, .665), (.46, .885), (-.46, .885)],
                   2.018, 2.052)
    for y in (0.735, 0.805):
        chrome.box((0, y, 2.056), (0.88, 0.026, 0.016))
    for dx, dy, rz in ((-.055, .045, .72), (.055, .045, -.72),
                       (-.055, -.045, -.72), (.055, -.045, .72)):
        chrome.box((dx, 0.775 + dy, 2.066), (0.105, 0.026, 0.016), rot=(0, 0, rz))
    # Front bumper, intake and skid plate.
    black.prism_xy([(-.82, .30), (.82, .30), (.78, .625), (-.78, .625)],
                   1.995, 2.045)
    gloss.box((0, 0.405, 2.052), (0.92, 0.13, 0.018))
    silver.prism_xy([(-.46, .235), (.46, .235), (.38, .385), (-.38, .385)],
                    2.020, 2.058)
    # Rear bumper, skid plate, tailgate strip and exhaust.
    black.prism_xy([(-.82, .29), (.82, .29), (.78, .60), (-.78, .60)],
                   -2.045, -1.995)
    silver.prism_xy([(-.44, .225), (.44, .225), (.37, .37), (-.37, .37)],
                    -2.058, -2.020)
    chrome.box((0, 0.885, -2.052), (0.78, 0.035, 0.018))
    chrome.cylinder_between((-0.50, 0.235, -1.94), (-0.50, 0.235, -2.06),
                            0.037, 14)
    # Shark-fin antenna and wipers.
    black.prism_zy([(-1.28, 1.545), (-1.12, 1.545), (-1.20, 1.625)],
                   -0.018, 0.018)
    for sign in (1, -1):
        black.box((sign * 0.30, 1.085, 0.995), (0.52, 0.018, 0.028),
                  rot=(-0.72, 0, sign * 0.10))
    return {
        "black_plastic": black,
        "black_gloss": gloss,
        "chrome": chrome,
        "silver_trim": silver,
        "accent_copper": copper,
    }


def build_headlights():
    g = Geom()
    for sign in (1, -1):
        # Y-shaped daytime running light.
        g.box((sign * 0.60, 0.882, 2.056), (0.44, 0.038, 0.020),
              rot=(0, 0, sign * -0.05))
        g.box((sign * 0.475, 0.815, 2.056), (0.038, 0.155, 0.020),
              rot=(0, 0, sign * 0.52))
        g.cylinder_between((sign * 0.63, 0.475, 2.052),
                           (sign * 0.63, 0.475, 2.062), 0.052, 18)
    return g


def build_brake_lights():
    g = Geom()
    for sign in (1, -1):
        g.box((sign * 0.60, 1.005, -2.056), (0.42, 0.042, 0.020),
              rot=(0, 0, sign * 0.04))
        g.box((sign * 0.485, 0.945, -2.056), (0.040, 0.14, 0.020),
              rot=(0, 0, sign * -0.50))
    return g


def build_lens():
    g = Geom()
    for sign in (1, -1):
        g.prism_xy(
            [(sign * x, y) for x, y in
             ((.34, .765), (.78, .785), (.83, .87), (.68, .925), (.38, .905))],
            2.052, 2.060)
        g.prism_xy(
            [(sign * x, y) for x, y in
             ((.36, .915), (.79, .925), (.83, 1.0), (.67, 1.045), (.40, 1.025))],
            -2.060, -2.052)
    return g


def build_plate(front=True):
    g = Geom()
    w, h = 0.26, 0.055
    if front:
        pts = [(-w, -h, 0), (w, -h, 0), (w, h, 0), (-w, h, 0)]
    else:
        pts = [(w, -h, 0), (-w, -h, 0), (-w, h, 0), (w, h, 0)]
    g.polygon(pts, uvs=[(0, 0), (1, 0), (1, 1), (0, 1)])
    return g


def build_wheel():
    """Left wheel (outer face towards +X); mirror for the right side."""
    tire = Geom()
    tire.lathe_x([
        (-0.085, 0.205), (-0.104, 0.252), (-0.108, 0.298),
        (-0.092, 0.324), (0.0, 0.330), (0.092, 0.324),
        (0.108, 0.298), (0.104, 0.252), (0.085, 0.205),
        (-0.085, 0.205),
    ], segments=44)
    # Sidewall rings.
    for x in (0.106, -0.106):
        ring = Geom()
        ring.torus_arc_x((x, 0, 0), 0.272, 0.006, arc_segments=36,
                         tube_segments=6)
        # torus_arc_x only draws the top half; mirror it for the bottom.
        bottom = Geom()
        bottom.verts = [(vx, -vy, vz) for vx, vy, vz in ring.verts]
        bottom.normals = [(nx, -ny, nz) for nx, ny, nz in ring.normals]
        bottom.uvs = list(ring.uvs)
        for i in range(0, len(ring.indices), 3):
            a, b, c = ring.indices[i:i + 3]
            bottom.indices.extend((a, c, b))
        tire.merged(ring).merged(bottom)

    dark = Geom()
    dark.lathe_x([(-0.085, 0.207), (0.085, 0.207)], segments=36)
    dark.disc_x((0.062, 0, 0), 0.205, segments=36)

    rim = Geom()
    rim.torus_arc_x((0.088, 0, 0), 0.196, 0.016, arc_segments=36,
                    tube_segments=8)
    bottom = Geom()
    src = rim
    bottom.verts = [(vx, -vy, vz) for vx, vy, vz in src.verts]
    bottom.normals = [(nx, -ny, nz) for nx, ny, nz in src.normals]
    bottom.uvs = list(src.uvs)
    for i in range(0, len(src.indices), 3):
        a, b, c = src.indices[i:i + 3]
        bottom.indices.extend((a, c, b))
    rim.merged(bottom)
    for i in range(5):
        a = 2 * math.pi * i / 5 + 0.35
        centre = (0.082, 0.105 * math.sin(a), 0.105 * math.cos(a))
        rim.box(centre, (0.040, 0.185, 0.062), rot=(a + math.pi / 2, 0, 0))
    rim.cylinder_between((0.045, 0, 0), (0.105, 0, 0), 0.058, 20)

    disc = Geom()
    disc.cylinder_between((0.010, 0, 0), (0.045, 0, 0), 0.145, 28)
    return {
        "tire_rubber": tire,
        "black_plastic": dark,
        "rim_alloy": rim,
        "brake_disc": disc,
    }


MATERIALS = [
    ("paint", [0.72, 0.30, 0.10, 1.0], 0.35, 0.32, None),
    ("brakelight_emissive", [0.42, 0.006, 0.008, 1.0], 0.0, 0.18,
     [0.12, 0.0024, 0.0012]),
    ("glass_tint", [0.012, 0.016, 0.020, 1.0], 0.0, 0.05, None),
    ("headlight_emissive", [0.85, 0.88, 0.92, 1.0], 0.1, 0.15,
     [0.25, 0.2425, 0.225]),
    ("lens_clear", [0.90, 0.93, 0.95, 0.18], 0.0, 0.03, None),
    ("plate_mount", [0.90, 0.90, 0.90, 1.0], 0.0, 0.45, None),
    ("black_plastic", [0.018, 0.018, 0.020, 1.0], 0.0, 0.62, None),
    ("black_gloss", [0.008, 0.008, 0.009, 1.0], 0.0, 0.12, None),
    ("chrome", [0.72, 0.73, 0.75, 1.0], 1.0, 0.18, None),
    ("silver_trim", [0.55, 0.57, 0.59, 1.0], 0.85, 0.32, None),
    ("accent_copper", [0.55, 0.26, 0.13, 1.0], 0.65, 0.34, None),
    ("tire_rubber", [0.014, 0.014, 0.015, 1.0], 0.0, 0.85, None),
    ("rim_alloy", [0.55, 0.56, 0.58, 1.0], 0.9, 0.28, None),
    ("brake_disc", [0.42, 0.43, 0.44, 1.0], 0.9, 0.38, None),
]
MAT_INDEX = {name: i for i, (name, *_rest) in enumerate(MATERIALS)}


def build_meshes():
    trim = build_trim()
    wheel_l = build_wheel()
    wheel_r = {name: geom.mirrored_x() for name, geom in wheel_l.items()}
    return [
        ("body", [("paint", build_body())], None),
        ("brake_lights", [("brakelight_emissive", build_brake_lights())], None),
        ("glass", [("glass_tint", build_glass())], None),
        ("headlights", [("headlight_emissive", build_headlights())], None),
        ("lens", [("lens_clear", build_lens())], None),
        ("plate_front", [("plate_mount", build_plate(True))],
         [0, 0.525, 2.064]),
        ("plate_rear", [("plate_mount", build_plate(False))],
         [0, 0.725, -2.064]),
        ("trim", [(name, trim[name]) for name in
                  ("black_plastic", "black_gloss", "chrome",
                   "silver_trim", "accent_copper")], None),
        ("wheel_FL", list(wheel_l.items()), [WHEEL_X, WHEEL_Y, WHEEL_FRONT_Z]),
        ("wheel_FR", list(wheel_r.items()), [-WHEEL_X, WHEEL_Y, WHEEL_FRONT_Z]),
        ("wheel_RL", list(wheel_l.items()), [WHEEL_X, WHEEL_Y, WHEEL_REAR_Z]),
        ("wheel_RR", list(wheel_r.items()), [-WHEEL_X, WHEEL_Y, WHEEL_REAR_Z]),
    ]


def write_glb(meshes, path):
    binary = bytearray()
    buffer_views = []
    accessors = []

    def add_buffer(data, target):
        while len(binary) % 4:
            binary.append(0)
        offset = len(binary)
        binary.extend(data)
        buffer_views.append({
            "buffer": 0, "byteOffset": offset, "byteLength": len(data),
            "target": target,
        })
        return len(buffer_views) - 1

    def add_accessor(view, comp_type, count, acc_type, min_max=None):
        acc = {
            "bufferView": view, "componentType": comp_type,
            "count": count, "type": acc_type,
        }
        if min_max:
            acc["min"], acc["max"] = min_max
        accessors.append(acc)
        return len(accessors) - 1

    gltf_meshes = []
    nodes = []
    mesh_cache = {}
    for name, primitives, translation in meshes:
        cache_key = tuple(id(geom) for _mat, geom in primitives)
        if cache_key in mesh_cache:
            node = {"name": name, "mesh": mesh_cache[cache_key]}
            if translation:
                node["translation"] = translation
            nodes.append(node)
            continue
        gltf_prims = []
        for mat_name, geom in primitives:
            pos = b"".join(struct.pack("<3f", *v) for v in geom.verts)
            nrm = b"".join(struct.pack("<3f", *v) for v in geom.normals)
            uv = b"".join(struct.pack("<2f", *v) for v in geom.uvs)
            if len(geom.verts) > 65535:
                idx = b"".join(struct.pack("<I", i) for i in geom.indices)
                idx_type = 5125
            else:
                idx = b"".join(struct.pack("<H", i) for i in geom.indices)
                idx_type = 5123
            mins = [min(v[k] for v in geom.verts) for k in range(3)]
            maxs = [max(v[k] for v in geom.verts) for k in range(3)]
            gltf_prims.append({
                "attributes": {
                    "POSITION": add_accessor(
                        add_buffer(pos, 34962), 5126, len(geom.verts),
                        "VEC3", (mins, maxs)),
                    "NORMAL": add_accessor(
                        add_buffer(nrm, 34962), 5126, len(geom.normals), "VEC3"),
                    "TEXCOORD_0": add_accessor(
                        add_buffer(uv, 34962), 5126, len(geom.uvs), "VEC2"),
                },
                "indices": add_accessor(
                    add_buffer(idx, 34963), idx_type, len(geom.indices),
                    "SCALAR"),
                "material": MAT_INDEX[mat_name],
            })
        gltf_meshes.append({"name": name, "primitives": gltf_prims})
        mesh_cache[cache_key] = len(gltf_meshes) - 1
        node = {"name": name, "mesh": len(gltf_meshes) - 1}
        if translation:
            node["translation"] = translation
        nodes.append(node)

    root = len(nodes)
    nodes.append({
        "name": "dacia-sandero-stepway",
        "children": list(range(root)),
    })
    materials = []
    for name, color, metallic, roughness, emissive in MATERIALS:
        mat = {
            "name": name,
            "doubleSided": True,
            "pbrMetallicRoughness": {
                "baseColorFactor": color,
                "metallicFactor": metallic,
                "roughnessFactor": roughness,
            },
        }
        if emissive:
            mat["emissiveFactor"] = emissive
        if name == "lens_clear":
            mat["alphaMode"] = "BLEND"
        materials.append(mat)

    gltf = {
        "asset": {
            "version": "2.0",
            "generator": "TEKHYAT N11 procedural car builder",
            "extras": {
                "car": "Dacia Sandero Stepway Mk III 1.0 TCe 90",
                "source": "Modelled for TEKHYAT N11",
            },
        },
        "scene": 0,
        "scenes": [{"nodes": [root]}],
        "nodes": nodes,
        "meshes": gltf_meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(binary)}],
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode()
    json_bytes += b" " * ((4 - len(json_bytes) % 4) % 4)
    bin_bytes = bytes(binary)
    bin_bytes += b"\0" * ((4 - len(bin_bytes) % 4) % 4)
    total = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, total))
        fh.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
        fh.write(json_bytes)
        fh.write(struct.pack("<II", len(bin_bytes), 0x004E4942))
        fh.write(bin_bytes)
    return total


def main():
    meshes = build_meshes()
    tris = sum(len(g.indices) // 3 for _n, prims, _t in meshes for _m, g in prims)
    size = write_glb(meshes, OUT)
    # The game loads the .b64 copy: it is the same GLB, base64-encoded so
    # it can be committed through text-only file pushes.
    OUT.with_suffix(".glb.b64").write_bytes(base64.encodebytes(OUT.read_bytes()))
    print(f"{OUT}  {size / 1024:.0f} KB  {tris} triangles")


if __name__ == "__main__":
    main()
