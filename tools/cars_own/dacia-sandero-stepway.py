#!/usr/bin/env python3
"""Build the TEKHYAT N11 Dacia Sandero Stepway II (2015) model.

The model is procedural and made for this game: metres, +Y up, +Z forward,
ground at Y=0, and the node/material names the game expects
(body / glass / headlights / brake_lights / plate_front / plate_rear /
trim / wheel_FL / wheel_FR / wheel_RL / wheel_RR, paint recoloured by
the garage).
"""

import base64
import io
import json
import math
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "models" / "cars" / "dacia-sandero-stepway.glb"

WHEEL_Y = 0.316
WHEEL_X = 0.745
WHEEL_FRONT_Z = 1.205
WHEEL_REAR_Z = -1.384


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
        if dz < 0.395:
            best = max(best, WHEEL_Y + math.sqrt(0.395 ** 2 - dz ** 2))
    return best


PROFILE_X = [0, .42, .74, .92, 1, 1, .985, .90, .62, .30, 0,
             -.30, -.62, -.90, -.985, -1, -1, -.92, -.74, -.42]


def catmull_rom_closed(points, samples_per_span=3):
    """Smooth closed spline through 2D control points."""
    out = []
    n = len(points)
    for i in range(n):
        p0, p1, p2, p3 = (points[(i - 1) % n], points[i],
                          points[(i + 1) % n], points[(i + 2) % n])
        for j in range(samples_per_span):
            t = j / samples_per_span
            t2, t3 = t * t, t * t * t
            out.append(tuple(
                0.5 * ((2 * p1[k]) + (-p0[k] + p2[k]) * t
                       + (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t2
                       + (-p0[k] + 3 * p1[k] - 3 * p2[k] + p3[k]) * t3)
                for k in range(2)))
    return out


def smooth_interp(keys, z):
    """Smoothstep interpolation between keyframes (no creases at keys)."""
    if z <= keys[0][0]:
        return keys[0][1:]
    for a, b in zip(keys, keys[1:]):
        if z <= b[0]:
            t = (z - a[0]) / (b[0] - a[0])
            t = t * t * (3 - 2 * t)
            return tuple(a[i] + (b[i] - a[i]) * t for i in range(1, len(a)))
    return keys[-1][1:]


def body_profile(z, half_w, bottom, shoulder, top):
    arch = arch_height(z)
    side_bottom = max(bottom + 0.02, arch - 0.10)
    arch_low = max(0.40, arch - 0.02)
    mid_low = max(0.62, arch + 0.03)
    # Control points (x fraction, y): bulging flank, tumblehome shoulder,
    # crowned top panel. Spline-smoothed to 60 points per section.
    ctrl = [
        (0, bottom), (.45, bottom), (.78, side_bottom), (.94, arch_low),
        (1.0, mid_low), (1.0, shoulder - 0.14), (.975, shoulder),
        (.88, top - 0.030), (.60, top - 0.006), (.30, top - 0.001),
        (0, top), (-.30, top - 0.001), (-.60, top - 0.006),
        (-.88, top - 0.030), (-.975, shoulder), (-1.0, shoulder - 0.14),
        (-1.0, mid_low), (-.94, arch_low), (-.78, side_bottom),
        (-.45, bottom),
    ]
    return [(f * half_w, y, z) for f, y in catmull_rom_closed(ctrl, 2)]


def cabin_profile(z, half_w, bottom, shoulder, top):
    ctrl = [
        (0, bottom), (.45, bottom), (.78, bottom + 0.03),
        (.94, bottom + 0.16), (1.0, shoulder - 0.16),
        (.985, shoulder - 0.05), (.955, shoulder), (.86, top - 0.040),
        (.58, top - 0.008), (.30, top - 0.001), (0, top),
        (-.30, top - 0.001), (-.58, top - 0.008), (-.86, top - 0.040),
        (-.955, shoulder), (-.985, shoulder - 0.05),
        (-1.0, shoulder - 0.16), (-.94, bottom + 0.16),
        (-.78, bottom + 0.03), (-.45, bottom),
    ]
    pts = []
    for f, y in catmull_rom_closed(ctrl, 2):
        taper = 1.0 - 0.14 * max(0.0, (y - shoulder) / max(0.01, top - shoulder))
        pts.append((f * half_w * taper, y, z))
    return pts


def build_body():
    # z, half width, bottom, shoulder, top — 2015 Stepway II proportions:
    # short sloping bonnet, high beltline, upright tailgate.
    keys = [
        (-2.04, .72, .36, .88, .97),
        (-2.00, .835, .28, .95, 1.025),
        (-1.90, .872, .23, .99, 1.05),
        (-1.70, .878, .215, 1.005, 1.06),
        (-1.00, .878, .215, 1.01, 1.055),
        (-0.30, .875, .215, 1.015, 1.05),
        (0.35, .875, .215, 1.01, 1.04),
        (0.75, .878, .215, .995, 1.02),
        (1.05, .878, .215, .96, .99),
        (1.45, .875, .215, .915, .945),
        (1.78, .865, .23, .87, .90),
        (1.96, .83, .29, .825, .862),
        (2.04, .74, .37, .785, .828),
    ]
    zs = [round(-2.04 + 0.06 * i, 3) for i in range(69)]
    lower = Geom()
    lower.loft([body_profile(z, *smooth_interp(keys, z)) for z in zs])

    cabin_keys = [
        (-1.86, .65, .96, 1.05, 1.085),
        (-1.74, .71, .96, 1.17, 1.225),
        (-1.56, .742, .96, 1.375, 1.47),
        (-1.34, .748, .96, 1.418, 1.528),
        (-0.40, .743, .96, 1.428, 1.543),
        (0.10, .733, .96, 1.423, 1.538),
        (0.34, .713, .96, 1.388, 1.483),
        (0.66, .698, .96, 1.138, 1.233),
        (0.96, .683, .96, 1.018, 1.058),
    ]
    czs = [round(-1.86 + 0.055 * i, 3) for i in range(52)]
    cabin = Geom()
    cabin.loft([cabin_profile(z, *smooth_interp(cabin_keys, z)) for z in czs])
    return lower.merged(cabin)


def build_glass():
    g = Geom()
    # Windshield (2015: base well forward, fairly upright) and rear window.
    g.quad((-0.63, 1.035, 0.945), (0.63, 1.035, 0.945),
           (0.575, 1.475, 0.355), (-0.575, 1.475, 0.355))
    g.quad((0.61, 1.085, -1.845), (-0.61, 1.085, -1.845),
           (-0.565, 1.465, -1.575), (0.565, 1.465, -1.575))
    for sign in (1, -1):
        x = sign * 0.756
        front = [(x, 1.06, 0.66), (x, 1.40, 0.36),
                 (x, 1.43, -0.06), (x, 1.06, -0.06)]
        rear = [(x, 1.06, -0.15), (x, 1.43, -0.15),
                (x, 1.425, -0.92), (x, 1.20, -1.30), (x, 1.06, -1.22)]
        if sign < 0:
            front.reverse()
            rear.reverse()
        g.polygon(front)
        g.polygon(rear)
    return g


def shield(g, cx, cy, z, w, h):
    """Dacia shield badge outline (pre-2022 logo) as a flat prism."""
    pts = [(cx - w, cy + h * .55), (cx + w, cy + h * .55),
           (cx + w * .82, cy - h * .25), (cx, cy - h),
           (cx - w * .82, cy - h * .25)]
    g.prism_xy(pts, z - .008, z + .008)


def build_trim():
    """Returns {material_name: Geom} for the trim node (2015 Stepway II)."""
    black = Geom()       # black_plastic
    gloss = Geom()       # black_gloss
    chrome = Geom()      # chrome
    silver = Geom()      # silver_trim
    paint = Geom()       # paint (mirror caps, handles)
    amber = Geom()       # indicator
    red = Geom()         # reflector

    # Underbody and dark wheel-well backs.
    black.box((0, 0.19, 0), (1.50, 0.10, 3.70))
    for sign in (1, -1):
        for z in (WHEEL_FRONT_Z, WHEEL_REAR_Z):
            black.disc_x((sign * 0.62, WHEEL_Y, z), 0.39)
            # Wide Stepway arch cladding hugging the wheel opening.
            black.torus_arc_x((sign * 0.882, WHEEL_Y, z), 0.382, 0.042,
                              arc_segments=28, tube_segments=8)
        # Rocker cladding between the arches.
        black.box((sign * 0.882, 0.30, -0.09), (0.05, 0.19, 1.72))
        # Door seams, beltline, handles (body colour).
        for z in (0.68, -0.14, -1.02):
            gloss.box((sign * 0.880, 0.72, z), (0.014, 0.58, 0.016))
        gloss.box((sign * 0.880, 1.005, -0.17), (0.014, 0.022, 1.70))
        for z in (0.38, -0.46):
            black.cylinder_between((sign * 0.878, 0.905, z),
                                   (sign * 0.896, 0.905, z), 0.032, 14)
            gloss.box((sign * 0.898, 0.918, z), (0.018, 0.028, 0.15))
        # B and C pillars over the glass.
        gloss.box((sign * 0.760, 1.245, -0.105), (0.018, 0.39, 0.085))
        gloss.box((sign * 0.760, 1.24, -1.10), (0.018, 0.36, 0.11),
                  rot=(-0.40, 0, 0))
        # Mirrors: black arm, body-colour cap, glass facing rear.
        black.box((sign * 0.855, 1.045, 0.64), (0.15, 0.035, 0.05))
        paint.box((sign * 0.945, 1.085, 0.62), (0.075, 0.145, 0.22))
        gloss.box((sign * 0.945, 1.085, 0.505), (0.065, 0.12, 0.012))
        # Chunky roof rails: dark body, silver top strip, tapered ends.
        black.box((sign * 0.51, 1.585, -0.50), (0.075, 0.055, 1.42))
        silver.box((sign * 0.51, 1.616, -0.50), (0.078, 0.014, 1.30))
        black.box((sign * 0.51, 1.565, 0.26), (0.075, 0.05, 0.22),
                  rot=(0.35, 0, 0))
        black.box((sign * 0.51, 1.565, -1.26), (0.075, 0.05, 0.22),
                  rot=(-0.35, 0, 0))
        # Headlight housing wrapping onto the flank (2015 swept lamp).
        gloss.prism_xy(
            [(sign * x, y) for x, y in
             ((.30, .72), (.78, .74), (.845, .83), (.70, .905), (.34, .885))],
            1.985, 2.045)
        gloss.prism_zy(
            [(2.00, .76), (1.62, .80), (1.58, .875), (1.98, .885)],
            sign * 0.845, sign * 0.885)
        # Twin round reflectors + amber indicator inside the lamp.
        for cx, r in ((0.47, 0.062), (0.65, 0.075)):
            chrome.cylinder_between((sign * cx, 0.815, 2.040),
                                    (sign * cx, 0.815, 2.056), r, 20)
        amber.box((sign * 0.80, 0.80, 2.045), (0.07, 0.09, 0.02))
        chrome.box((sign * 0.55, 0.885, 2.048), (0.46, 0.022, 0.016),
                   rot=(0, 0, sign * -0.06))
        # Taillight housing at the rear corner.
        gloss.prism_xy(
            [(sign * x, y) for x, y in
             ((.36, .86), (.79, .87), (.84, .97), (.68, 1.03), (.40, 1.01))],
            -2.045, -1.985)
        gloss.prism_zy(
            [(-2.00, .885), (-1.78, .895), (-1.76, .985), (-1.98, 1.005)],
            sign * 0.845, sign * 0.885)
        # Fog lamp in a black bezel with silver surround; rear reflector.
        silver.cylinder_between((sign * 0.62, 0.455, 2.005),
                                (sign * 0.62, 0.455, 2.045), 0.082, 20)
        black.cylinder_between((sign * 0.62, 0.455, 2.040),
                               (sign * 0.62, 0.455, 2.058), 0.068, 20)
        red.box((sign * 0.66, 0.40, -2.048), (0.20, 0.035, 0.018))
        # Side indicator repeater on the front wing.
        amber.box((sign * 0.885, 0.86, 0.86), (0.014, 0.035, 0.09))

    # 2015 grille: black trapezoid, two chrome bars, shield badge.
    gloss.prism_xy([(-.52, .635), (.52, .635), (.47, .875), (-.47, .875)],
                   1.995, 2.045)
    for y in (0.705, 0.805):
        chrome.box((0, y, 2.050), (0.92, 0.030, 0.018))
    shield(chrome, 0, 0.755, 2.058, 0.075, 0.105)
    shield(gloss, 0, 0.755, 2.068, 0.048, 0.072)
    # Front bumper, intake slots and silver skid plate.
    black.prism_xy([(-.81, .285), (.81, .285), (.77, .60), (-.77, .60)],
                   1.975, 2.035)
    for y in (0.50, 0.545):
        gloss.box((0, y, 2.040), (0.86, 0.022, 0.016))
    silver.prism_xy([(-.45, .225), (.45, .225), (.37, .375), (-.37, .375)],
                    2.005, 2.048)
    # Rear bumper, skid plate, tailgate handle strip, shield, exhaust.
    black.prism_xy([(-.81, .275), (.81, .275), (.77, .58), (-.77, .58)],
                   -2.035, -1.975)
    silver.prism_xy([(-.43, .215), (.43, .215), (.36, .36), (-.36, .36)],
                    -2.048, -2.005)
    gloss.box((0, 0.845, -2.045), (0.72, 0.045, 0.018))
    black.prism_xy([(-.40, .55), (.40, .55), (.36, .80), (-.36, .80)],
                   -2.045, -2.015)
    paint.box((0, 1.505, -1.72), (1.08, 0.035, 0.24), rot=(0.18, 0, 0))
    shield(chrome, 0, 0.945, -2.052, 0.062, 0.088)
    chrome.cylinder_between((-0.48, 0.225, -1.92), (-0.48, 0.225, -2.04),
                            0.034, 14)
    # Roof antenna rod (front of roof, 2015) and wipers.
    black.cylinder_between((0, 1.545, 0.30), (0, 1.79, 0.16), 0.006, 8)
    black.cylinder_between((0, 1.535, 0.315), (0, 1.565, 0.295), 0.022, 10)
    for sign in (1, -1):
        black.box((sign * 0.29, 1.06, 0.92), (0.50, 0.016, 0.026),
                  rot=(-0.70, 0, sign * 0.10))
    black.box((0.18, 1.13, -1.83), (0.36, 0.015, 0.024), rot=(0.62, 0, -0.5))
    # Fuel flap (right rear wing), tailgate shut lines, bumper seams.
    gloss.cylinder_between((0.884, 0.92, -1.62), (0.892, 0.92, -1.62),
                           0.075, 24)
    for sign in (1, -1):
        gloss.box((sign * 0.66, 0.99, -2.038), (0.014, 0.30, 0.014))
        gloss.box((sign * 0.80, 0.62, 1.99), (0.014, 0.30, 0.05),
                  rot=(0, sign * 0.5, 0))
        gloss.box((sign * 0.80, 0.60, -1.99), (0.014, 0.30, 0.05),
                  rot=(0, -sign * 0.5, 0))
    gloss.box((0, 1.055, -1.86), (1.30, 0.014, 0.03))
    # Hood creases.
    for sign in (1, -1):
        gloss.box((sign * 0.46, 0.985, 1.42), (0.016, 0.012, 0.95),
                  rot=(0.10, 0, 0))
    return {
        "black_plastic": black,
        "black_gloss": gloss,
        "chrome": chrome,
        "silver_trim": silver,
        "paint": paint,
        "indicator_amber": amber,
        "reflector_red": red,
    }


def build_headlights():
    g = Geom()
    for sign in (1, -1):
        for cx, r in ((0.47, 0.045), (0.65, 0.058)):
            g.cylinder_between((sign * cx, 0.815, 2.052),
                               (sign * cx, 0.815, 2.062), r, 20)
        g.cylinder_between((sign * 0.62, 0.455, 2.055),
                           (sign * 0.62, 0.455, 2.066), 0.050, 18)
    return g


def build_brake_lights():
    g = Geom()
    for sign in (1, -1):
        # 2015 rear lamp: two stacked red blocks with a clear band.
        g.prism_xy([(sign * x, y) for x, y in
                    ((.40, .955), (.78, .955), (.82, 1.005), (.66, 1.025),
                     (.42, 1.005))], -2.058, -2.045)
        g.prism_xy([(sign * x, y) for x, y in
                    ((.40, .875), (.78, .875), (.80, .915), (.42, .915))],
                    -2.058, -2.045)
        g.prism_zy([(-2.01, .90), (-1.80, .905), (-1.79, .98),
                    (-1.99, .99)], sign * 0.878, sign * 0.892)
    return g


def build_lens():
    g = Geom()
    for sign in (1, -1):
        g.prism_xy(
            [(sign * x, y) for x, y in
             ((.32, .735), (.77, .755), (.835, .83), (.69, .895), (.36, .875))],
            2.045, 2.056)
        g.prism_zy([(2.00, .775), (1.63, .815), (1.60, .865), (1.98, .875)],
                   sign * 0.880, sign * 0.892)
        g.prism_xy(
            [(sign * x, y) for x, y in
             ((.38, .875), (.78, .885), (.83, .965), (.67, 1.02), (.42, 1.0))],
            -2.056, -2.045)
    return g


def build_cabin():
    """2015 interior visible through the glass: dash, wheel, seats."""
    dash = Geom()    # interior_dark
    seat = Geom()    # seat_fabric
    chrome = Geom()
    # Dashboard slab, glovebox, centre stack.
    dash.box((0, 0.98, 0.72), (1.34, 0.16, 0.34), rot=(0.18, 0, 0))
    dash.box((-0.36, 0.86, 0.62), (0.52, 0.20, 0.10))
    dash.box((0, 0.82, 0.60), (0.34, 0.42, 0.12), rot=(0.10, 0, 0))
    # Round vents with chrome rings, MediaNav screen, climate knobs.
    for x in (-0.52, -0.13, 0.13, 0.52):
        dash.cylinder_between((x, 0.99, 0.565), (x, 0.99, 0.60), 0.045, 16)
        chrome.cylinder_between((x, 0.99, 0.595), (x, 0.99, 0.605), 0.048, 16)
    gloss_screen = Geom()
    gloss_screen.box((0, 0.88, 0.545), (0.24, 0.15, 0.02), rot=(0.10, 0, 0))
    for x in (-0.11, 0, 0.11):
        chrome.cylinder_between((x, 0.70, 0.555), (x, 0.70, 0.585), 0.032, 14)
    # Instrument binnacle + three dials.
    dash.box((0.36, 1.00, 0.66), (0.42, 0.14, 0.22), rot=(0.25, 0, 0))
    for x, r in ((0.22, 0.052), (0.36, 0.062), (0.50, 0.052)):
        chrome.cylinder_between((x, 0.995, 0.575), (x, 0.995, 0.59), r, 18)
    # Steering wheel (4-spoke 2015) on a column.
    wheel = Geom()
    wheel.torus_arc_x((0, 0, 0), 0.185, 0.021, arc_segments=36, tube_segments=8)
    bottom = Geom()
    bottom.verts = [(vx, -vy, vz) for vx, vy, vz in wheel.verts]
    bottom.normals = [(nx, -ny, nz) for nx, ny, nz in wheel.normals]
    bottom.uvs = list(wheel.uvs)
    for i in range(0, len(wheel.indices), 3):
        a, b, c = wheel.indices[i:i + 3]
        bottom.indices.extend((a, c, b))
    wheel.merged(bottom)
    # Rotate torus (built in YZ plane) into the XY plane facing the driver.
    rot = Geom()
    rot.verts = [(vz, vy, vx) for vx, vy, vz in wheel.verts]
    rot.normals = [(nz, ny, nx) for nx, ny, nz in wheel.normals]
    rot.uvs = list(wheel.uvs)
    rot.indices = list(wheel.indices)
    dash.merged(rot)
    dash.box((0, 0, 0), (0.34, 0.045, 0.035))
    dash.box((0, -0.09, 0), (0.05, 0.18, 0.035))
    dash.box((0, 0, 0.01), (0.17, 0.13, 0.05))
    tilt = 0.42
    dash2 = Geom()
    dash2.verts = dash.verts[:len(dash.verts) - len(rot.verts) - 72]
    dash2.normals = dash.normals[:len(dash2.verts)]
    dash2.uvs = dash.uvs[:len(dash2.verts)]
    keep = len(dash2.verts)
    dash2.indices = [i for i in dash.indices if i < keep]
    wheel_parts = Geom()
    wheel_parts.merged(rot)
    wheel_parts.box((0, 0, 0), (0.34, 0.045, 0.035))
    wheel_parts.box((0, -0.09, 0), (0.05, 0.18, 0.035))
    wheel_parts.box((0, 0, 0.01), (0.17, 0.13, 0.05))
    placed = Geom()
    for (x, y, z), (nx, ny, nz) in zip(wheel_parts.verts, wheel_parts.normals):
        yy = y * math.cos(tilt) - z * math.sin(tilt)
        zz = y * math.sin(tilt) + z * math.cos(tilt)
        placed.verts.append((x + 0.36, yy + 0.94, zz + 0.42))
        placed.normals.append((nx, ny * math.cos(tilt) - nz * math.sin(tilt),
                               ny * math.sin(tilt) + nz * math.cos(tilt)))
    placed.uvs = list(wheel_parts.uvs)
    placed.indices = list(wheel_parts.indices)
    dash2.merged(placed)
    dash2.cylinder_between((0.36, 0.90, 0.46), (0.36, 0.97, 0.62), 0.035, 10)
    # Centre console, gear lever, handbrake.
    dash2.box((0, 0.62, 0.18), (0.30, 0.22, 0.85))
    dash2.cylinder_between((0, 0.72, 0.34), (0, 0.86, 0.30), 0.016, 8)
    dash2.box((0, 0.885, 0.295), (0.055, 0.07, 0.055))
    dash2.box((0, 0.70, -0.02), (0.05, 0.04, 0.30), rot=(-0.18, 0, 0))
    # Door cards.
    for sign in (1, -1):
        dash2.box((sign * 0.70, 0.82, 0.28), (0.06, 0.42, 0.95))
        dash2.box((sign * 0.70, 0.82, -0.62), (0.06, 0.42, 0.80))
        chrome.box((sign * 0.665, 0.94, 0.02), (0.02, 0.035, 0.16))
    # Front seats + rear bench with headrests.
    for sign in (1, -1):
        seat.box((sign * 0.36, 0.58, -0.12), (0.52, 0.14, 0.52))
        seat.box((sign * 0.36, 0.92, -0.40), (0.52, 0.62, 0.14), rot=(-0.16, 0, 0))
        seat.box((sign * 0.36, 1.30, -0.47), (0.24, 0.16, 0.09), rot=(-0.16, 0, 0))
    seat.box((0, 0.60, -0.92), (1.24, 0.16, 0.48))
    seat.box((0, 0.94, -1.18), (1.24, 0.58, 0.14), rot=(-0.14, 0, 0))
    for x in (-0.42, 0, 0.42):
        seat.box((x, 1.30, -1.24), (0.22, 0.15, 0.09), rot=(-0.14, 0, 0))
    # Rear-view mirror and sun visors.
    dash2.box((0, 1.36, 0.30), (0.26, 0.075, 0.025))
    for sign in (1, -1):
        dash2.box((sign * 0.34, 1.43, 0.26), (0.44, 0.02, 0.16), rot=(0.35, 0, 0))
    return {"interior_dark": dash2, "seat_fabric": seat,
            "chrome": chrome, "black_gloss": gloss_screen}


def build_decals():
    """STEPWAY door decals + SANDERO tailgate letters (textured quads)."""
    g = Geom()
    for sign in (1, -1):
        x = sign * 0.886
        pts = [(x, 0.882, 0.56), (x, 0.882, 0.16),
               (x, 0.922, 0.16), (x, 0.922, 0.56)]
        uvs = [(0, 0), (1, 0), (1, 0.25), (0, 0.25)]
        if sign < 0:
            pts.reverse()
            uvs = [(1, 0), (0, 0), (0, 0.25), (1, 0.25)]
        g.polygon(pts, uvs=uvs)
    # Honeycomb mesh over grille and lower intake.
    g.polygon([(-0.50, 0.645, 2.052), (0.50, 0.645, 2.052),
               (0.455, 0.865, 2.052), (-0.455, 0.865, 2.052)],
              uvs=[(0, 0.50), (1, 0.50), (1, 0.75), (0, 0.75)])
    g.polygon([(-0.72, 0.40, 2.042), (0.72, 0.40, 2.042),
               (0.70, 0.58, 2.042), (-0.70, 0.58, 2.042)],
              uvs=[(0, 0.50), (1, 0.50), (1, 0.75), (0, 0.75)])
    # SANDERO letters above the rear plate.
    g.polygon([(0.34, 0.815, -2.052), (-0.34, 0.815, -2.052),
               (-0.34, 0.875, -2.052), (0.34, 0.875, -2.052)],
              uvs=[(1, 0.30), (0, 0.30), (0, 0.50), (1, 0.50)])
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
        (-0.082, 0.198), (-0.100, 0.242), (-0.104, 0.286),
        (-0.088, 0.311), (0.0, 0.316), (0.088, 0.311),
        (0.104, 0.286), (0.100, 0.242), (0.082, 0.198),
        (-0.082, 0.198),
    ], segments=48)
    # Sidewall rings.
    for x in (0.102, -0.102):
        ring = Geom()
        ring.torus_arc_x((x, 0, 0), 0.262, 0.006, arc_segments=36,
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

    # Tread blocks around the circumference.
    for i in range(28):
        a = 2 * math.pi * i / 28
        tire.box((0, 0.314 * math.sin(a), 0.314 * math.cos(a)),
                 (0.17, 0.018, 0.045), rot=(a + math.pi / 2, 0, 0.18))
    dark = Geom()
    dark.lathe_x([(-0.082, 0.200), (0.082, 0.200)], segments=36)
    dark.disc_x((0.058, 0, 0), 0.198, segments=36)

    rim = Geom()
    rim.torus_arc_x((0.084, 0, 0), 0.190, 0.015, arc_segments=36,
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
        for off in (-0.17, 0.17):
            a = 2 * math.pi * i / 5 + 0.35 + off
            centre = (0.078, 0.102 * math.sin(a), 0.102 * math.cos(a))
            rim.box(centre, (0.038, 0.185, 0.040), rot=(a + math.pi / 2, 0, 0))
    rim.cylinder_between((0.042, 0, 0), (0.100, 0, 0), 0.055, 20)

    disc = Geom()
    disc.cylinder_between((0.008, 0, 0), (0.042, 0, 0), 0.138, 28)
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
    ("glass_tint", [0.05, 0.07, 0.09, 0.42], 0.0, 0.05, None),
    ("headlight_emissive", [0.85, 0.88, 0.92, 1.0], 0.1, 0.15,
     [0.25, 0.2425, 0.225]),
    ("lens_clear", [0.90, 0.93, 0.95, 0.18], 0.0, 0.03, None),
    ("plate_mount", [0.90, 0.90, 0.90, 1.0], 0.0, 0.45, None),
    ("black_plastic", [0.018, 0.018, 0.020, 1.0], 0.0, 0.62, None),
    ("black_gloss", [0.008, 0.008, 0.009, 1.0], 0.0, 0.12, None),
    ("chrome", [0.72, 0.73, 0.75, 1.0], 1.0, 0.18, None),
    ("silver_trim", [0.55, 0.57, 0.59, 1.0], 0.85, 0.32, None),
    ("indicator_amber", [0.85, 0.42, 0.05, 1.0], 0.0, 0.25, [0.20, 0.08, 0.0]),
    ("reflector_red", [0.45, 0.01, 0.01, 1.0], 0.0, 0.25, None),
    ("interior_dark", [0.030, 0.030, 0.033, 1.0], 0.0, 0.82, None),
    ("seat_fabric", [0.055, 0.055, 0.062, 1.0], 0.0, 0.95, None),
    ("decal", [1.0, 1.0, 1.0, 1.0], 0.0, 0.5, None),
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
         [0, 0.50, 2.052]),
        ("plate_rear", [("plate_mount", build_plate(False))],
         [0, 0.70, -2.052]),
        ("trim", [(name, trim[name]) for name in
                  ("black_plastic", "black_gloss", "chrome",
                   "silver_trim", "paint", "indicator_amber",
                   "reflector_red")], None),
        ("cabin", list(build_cabin().items()), None),
        ("decals", [("decal", build_decals())], None),
        ("wheel_FL", list(wheel_l.items()), [WHEEL_X, WHEEL_Y, WHEEL_FRONT_Z]),
        ("wheel_FR", list(wheel_r.items()), [-WHEEL_X, WHEEL_Y, WHEEL_FRONT_Z]),
        ("wheel_RL", list(wheel_l.items()), [WHEEL_X, WHEEL_Y, WHEEL_REAR_Z]),
        ("wheel_RR", list(wheel_r.items()), [-WHEEL_X, WHEEL_Y, WHEEL_REAR_Z]),
    ]


def decal_atlas_png():
    """1024x512 atlas: STEPWAY (top quarter), SANDERO (second quarter)."""
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGBA", (1024, 512), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 92)
    # UV v=0 is the bottom of the image in glTF; PIL y grows downward,
    # so the STEPWAY band (v 0..0.25) is drawn at the bottom.
    d.text((512, 448), "STEPWAY", font=font, fill=(225, 228, 230, 255),
           anchor="mm")
    d.text((512, 320), "S A N D E R O", font=font,
           fill=(210, 213, 216, 255), anchor="mm")
    # Honeycomb mesh for the grille / lower intake (v 0.5..0.75).
    d.rectangle((0, 128, 1024, 256), fill=(14, 15, 17, 255))
    for row in range(6):
        for col in range(42):
            cx = col * 25 + (12 if row % 2 else 0)
            cy = 140 + row * 20
            d.regular_polygon((cx, cy, 10), 6, rotation=30,
                              outline=(72, 76, 82, 255), width=3)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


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
            attrs = {
                "POSITION": add_accessor(
                    add_buffer(pos, 34962), 5126, len(geom.verts),
                    "VEC3", (mins, maxs)),
                "NORMAL": add_accessor(
                    add_buffer(nrm, 34962), 5126, len(geom.normals), "VEC3"),
            }
            if mat_name in ("decal", "plate_mount"):
                attrs["TEXCOORD_0"] = add_accessor(
                    add_buffer(uv, 34962), 5126, len(geom.uvs), "VEC2")
            gltf_prims.append({
                "attributes": attrs,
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
        if name in ("lens_clear", "glass_tint"):
            mat["alphaMode"] = "BLEND"
        if name == "paint":
            mat["extensions"] = {"KHR_materials_clearcoat": {
                "clearcoatFactor": 1.0, "clearcoatRoughnessFactor": 0.06}}
        if name == "decal":
            mat["alphaMode"] = "BLEND"
            mat["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0}
        materials.append(mat)

    png = decal_atlas_png()
    png_view = add_buffer(png, None)
    buffer_views[png_view].pop("target", None)
    gltf = {
        "images": [{"bufferView": png_view, "mimeType": "image/png"}],
        "textures": [{"source": 0}], "extensionsUsed": ["KHR_materials_clearcoat"],
        "asset": {
            "version": "2.0",
            "generator": "TEKHYAT N11 procedural car builder",
            "extras": {
                "car": "Dacia Sandero Stepway II 1.5 dCi 90 (2015)",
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
