#!/usr/bin/env python3
"""Procedural player models for cars whose GLB was missing from the repo.

Kia Picanto, Peugeot 208, Volkswagen Polo, MG 5 and Renault Master had no
model file anywhere in tkhyat-, so the garage always showed
"Voiture non chargée". These stylised-but-recognisable models are built
from each car's real dimensions in the game spec, with the node/material
names the game expects. Output: models/cars/<id>.glb (+ .glb.b64).
"""

import base64
import importlib.util
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "stepway", HERE / "dacia-sandero-stepway.py")
sw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sw)
Geom = sw.Geom
ROOT = HERE.parents[1]

PROFILE_X = sw.PROFILE_X


def profile(z, half_w, bottom, shoulder, top, arch_y):
    side_bottom = max(bottom + 0.02, arch_y - 0.10)
    arch_low = max(bottom + 0.18, arch_y - 0.02)
    mid_low = max(shoulder - 0.34, arch_y + 0.03)
    ys = [bottom, bottom, side_bottom, arch_low, mid_low, shoulder - 0.13,
          shoulder, top - 0.035, top - 0.008, top - 0.002, top,
          top - 0.002, top - 0.008, top - 0.035, shoulder, shoulder - 0.13,
          mid_low, arch_low, side_bottom, bottom]
    return [(f * half_w, y, z) for f, y in zip(PROFILE_X, ys)]


def arch_height(z, centres, wheel_y, radius):
    best = 0.0
    for centre in centres:
        dz = abs(z - centre)
        if dz < radius:
            best = max(best, wheel_y + math.sqrt(radius ** 2 - dz ** 2))
    return best


def loft(keys, centres, wheel_y, arch_r):
    zs = [k[0] for k in keys]
    for centre in centres:
        zs.extend(centre + d for d in
                  (-arch_r, -.26, -.17, -.085, 0, .085, .17, .26, arch_r))
    zs = sorted(set(round(z, 3) for z in zs))
    g = Geom()
    g.loft([profile(z, *sw.interp(keys, z),
                    arch_height(z, centres, wheel_y, arch_r)) for z in zs])
    return g


def cabin_loft(keys):
    g = Geom()
    profiles = []
    for z in [k[0] for k in keys]:
        half_w, bottom, shoulder, top = sw.interp(keys, z)
        ys = [bottom, bottom, bottom + 0.03, bottom + 0.16, shoulder - 0.16,
              shoulder - 0.05, shoulder, top - 0.045, top - 0.010,
              top - 0.002, top, top - 0.002, top - 0.010, top - 0.045,
              shoulder, shoulder - 0.05, shoulder - 0.16, bottom + 0.16,
              bottom + 0.03, bottom]
        pts = []
        for f, y in zip(PROFILE_X, ys):
            taper = 1.0 - 0.15 * max(
                0.0, (y - shoulder) / max(0.01, top - shoulder))
            pts.append((f * half_w * taper, y, z))
        profiles.append(pts)
    g.loft(profiles)
    return g


def wheel(radius, width, spokes=5):
    tire = Geom()
    w = width / 2
    tire.lathe_x([(-w * .8, radius * .63), (-w, radius * .80),
                  (-w, radius * .92), (-w * .85, radius * .985),
                  (0, radius), (w * .85, radius * .985),
                  (w, radius * .92), (w, radius * .80),
                  (w * .8, radius * .63), (-w * .8, radius * .63)],
                 segments=44)
    dark = Geom()
    dark.lathe_x([(-w * .8, radius * .635), (w * .8, radius * .635)],
                 segments=36)
    dark.disc_x((w * .55, 0, 0), radius * .63, segments=36)
    rim = Geom()
    rim.torus_arc_x((w * .82, 0, 0), radius * .60, radius * .05,
                    arc_segments=36, tube_segments=8)
    bottom = Geom()
    bottom.verts = [(x, -y, z) for x, y, z in rim.verts]
    bottom.normals = [(x, -y, z) for x, y, z in rim.normals]
    bottom.uvs = list(rim.uvs)
    for i in range(0, len(rim.indices), 3):
        a, b, c = rim.indices[i:i + 3]
        bottom.indices.extend((a, c, b))
    rim.merged(bottom)
    for i in range(spokes):
        a = 2 * math.pi * i / spokes + 0.35
        rim.box((w * .78, radius * .32 * math.sin(a),
                 radius * .32 * math.cos(a)),
                (width * .2, radius * .58, radius * .20),
                rot=(a + math.pi / 2, 0, 0))
    rim.cylinder_between((w * .4, 0, 0), (w * .95, 0, 0), radius * .17, 18)
    disc = Geom()
    disc.cylinder_between((0, 0, 0), (w * .4, 0, 0), radius * .44, 24)
    return {"tire_rubber": tire, "black_plastic": dark,
            "rim_alloy": rim, "brake_disc": disc}


CARS = {
    # length, width, height, wheelbase, wheel radius, style
    "picanto-gtline": dict(L=3.60, W=1.60, H=1.49, wb=2.40, wr=0.29,
                           belt=0.98, style="hatch", grille="tiger"),
    "peugeot-208-gtline": dict(L=4.06, W=1.75, H=1.43, wb=2.54, wr=0.315,
                               belt=0.94, style="hatch", grille="peugeot"),
    "polo-mk6": dict(L=4.07, W=1.75, H=1.44, wb=2.55, wr=0.315,
                     belt=0.95, style="hatch", grille="vw"),
    "mg5": dict(L=4.68, W=1.84, H=1.47, wb=2.68, wr=0.33,
                belt=0.97, style="sedan", grille="mg"),
    "renault-master": dict(L=5.55, W=2.07, H=2.49, wb=3.68, wr=0.36,
                           belt=1.30, style="van", grille="master"),
}


def build(car_id, c):
    L, W, H, wb, wr = c["L"], c["W"], c["H"], c["wb"], c["wr"]
    half_l, half_w = L / 2, W / 2
    front_z = wb / 2 - 0.12
    rear_z = front_z - wb
    wheel_y = wr
    wheel_x = half_w - 0.13
    belt = c["belt"]
    van = c["style"] == "van"
    sedan = c["style"] == "sedan"
    bottom = 0.30 if van else 0.20
    keys = [
        (-half_l, half_w * .84, bottom + .14, belt - .08, belt),
        (-half_l + .06, half_w * .97, bottom + .05, belt - .02, belt + .03),
        (-half_l + .25, half_w, bottom, belt, belt + .04),
        (rear_z, half_w, bottom, belt, belt + .04),
        (0, half_w * .995, bottom, belt + .01, belt + .04),
        (front_z, half_w, bottom, belt - .02, belt + .02),
        (half_l - .55, half_w, bottom, belt - .07, belt - .03),
        (half_l - .22, half_w * .97, bottom + .03, belt - .13, belt - .09),
        (half_l - .04, half_w * .88, bottom + .10, belt - .20, belt - .16),
        (half_l, half_w * .78, bottom + .18, belt - .26, belt - .22),
    ]
    body = loft(keys, (front_z, rear_z), wheel_y, wr + 0.075)
    if van:
        cabin_keys = [
            (-half_l + .02, half_w * .94, belt - .05, H - .35, H - .30),
            (-half_l + .30, half_w * .97, belt - .05, H - .12, H - .06),
            (0.4, half_w * .97, belt - .05, H - .10, H - .05),
            (1.15, half_w * .95, belt - .05, H - .55, H - .48),
            (1.75, half_w * .90, belt - .05, belt + .18, belt + .24),
        ]
    elif sedan:
        cabin_keys = [
            (-half_l + .55, half_w * .80, belt - .04, belt + .10, belt + .16),
            (-half_l + .95, half_w * .84, belt - .04, H - .14, H - .06),
            (-0.5, half_w * .85, belt - .04, H - .08, H - .02),
            (0.35, half_w * .84, belt - .04, H - .10, H - .04),
            (0.85, half_w * .80, belt - .04, belt + .22, belt + .30),
            (1.25, half_w * .76, belt - .04, belt + .04, belt + .08),
        ]
    else:
        cabin_keys = [
            (-half_l + .18, half_w * .78, belt - .04, belt + .08, belt + .13),
            (-half_l + .42, half_w * .84, belt - .04, H - .16, H - .08),
            (-half_l + .75, half_w * .86, belt - .04, H - .07, H - .02),
            (0.25, half_w * .85, belt - .04, H - .07, H - .02),
            (0.62, half_w * .82, belt - .04, H - .20, H - .12),
            (1.02, half_w * .78, belt - .04, belt + .10, belt + .16),
        ]
    body.merged(cabin_loft(cabin_keys))

    glass = Geom()
    # Windshield + rear window from the cabin keys' ends.
    zr, zf = cabin_keys[0][0], cabin_keys[-1][0]
    glass.quad((-half_w * .72, belt + .02, zf - .02),
               (half_w * .72, belt + .02, zf - .02),
               (half_w * .64, H - .16, cabin_keys[-2][0] + .05),
               (-half_w * .64, H - .16, cabin_keys[-2][0] + .05))
    if not van:
        glass.quad((half_w * .70, belt + .04, zr + .02),
                   (-half_w * .70, belt + .04, zr + .02),
                   (-half_w * .62, H - .18, cabin_keys[1][0]),
                   (half_w * .62, H - .18, cabin_keys[1][0]))
    for sign in (1, -1):
        x = sign * half_w * .875
        if van:
            pts = [(x, belt + .06, 1.62), (x, H - .62, 1.08),
                   (x, H - .58, 0.55), (x, belt + .06, 0.55)]
        else:
            pts = [(x, belt + .03, 0.72), (x, H - .17, 0.38),
                   (x, H - .14, -0.55), (x, belt + .16, -half_l + .55),
                   (x, belt + .03, -half_l + .62)]
        if sign < 0:
            pts.reverse()
        glass.polygon(pts)

    black, gloss, chrome, silver, paint, amber, red = (
        Geom(), Geom(), Geom(), Geom(), Geom(), Geom(), Geom())
    black.box((0, bottom - .02, 0), (W * .86, .10, L * .92))
    for sign in (1, -1):
        for z in (front_z, rear_z):
            black.disc_x((sign * (wheel_x - .10), wheel_y, z), wr + .07)
            black.torus_arc_x((sign * (half_w - .005), wheel_y, z),
                              wr + .065, .032, arc_segments=26, tube_segments=8)
        black.box((sign * (half_w - .002), bottom + .10, (front_z + rear_z) / 2),
                  (.04, .16, wb - .75))
        for z in (0.62, -0.28):
            gloss.box((sign * (half_w + .002), belt - .28, z),
                      (.014, .52, .016))
        for z in (0.30, -0.60):
            paint.box((sign * (half_w + .012), belt - .10, z),
                      (.035, .04, .16))
        gloss.box((sign * half_w * .88, (belt + H) / 2, -0.02),
                  (.018, H - belt - .12, .08))
        black.box((sign * (half_w - .03), belt + .06, 0.70), (.14, .035, .05))
        paint.box((sign * (half_w + .06), belt + .10, 0.68), (.075, .14, .22))
        gloss.box((sign * (half_w + .06), belt + .10, 0.565), (.065, .115, .012))
        # Headlight + taillight housings.
        gloss.prism_xy([(sign * x, y) for x, y in
                        ((half_w * .36, belt - .24), (half_w * .88, belt - .22),
                         (half_w * .94, belt - .13), (half_w * .72, belt - .07),
                         (half_w * .40, belt - .09))],
                       half_l - .055, half_l + .005)
        gloss.prism_xy([(sign * x, y) for x, y in
                        ((half_w * .40, belt - .10), (half_w * .88, belt - .09),
                         (half_w * .93, belt - .01), (half_w * .70, belt + .03),
                         (half_w * .44, belt + .01))],
                       -half_l - .005, -half_l + .055)
        amber.box((sign * half_w * .90, belt - .17, half_l - .01),
                  (.06, .07, .02))
        red.box((sign * half_w * .72, bottom + .16, -half_l - .005),
                (.18, .035, .018))
    # Grille variants.
    gy = belt - .30
    if c["grille"] == "tiger":
        gloss.prism_xy([(-half_w * .52, gy), (half_w * .52, gy),
                        (half_w * .44, gy + .17), (-half_w * .44, gy + .17)],
                       half_l - .04, half_l + .01)
        chrome.box((0, gy + .155, half_l + .012), (half_w * .92, .025, .016))
    elif c["grille"] == "peugeot":
        gloss.prism_xy([(-half_w * .58, gy - .06), (half_w * .58, gy - .06),
                        (half_w * .50, gy + .16), (-half_w * .50, gy + .16)],
                       half_l - .04, half_l + .01)
        for i in range(5):
            chrome.box((0, gy - .02 + i * .04, half_l + .012),
                       (half_w * 1.02, .014, .014))
    elif c["grille"] == "vw":
        gloss.box((0, gy + .10, half_l - .01), (half_w * 1.55, .11, .05))
        for dy in (.045, -.045):
            chrome.box((0, gy + .10 + dy, half_l + .018),
                       (half_w * 1.55, .022, .016))
        chrome.cylinder_between((0, gy + .10, half_l + .01),
                                (0, gy + .10, half_l + .035), .062, 20)
    elif c["grille"] == "mg":
        gloss.prism_xy([(-half_w * .62, gy - .10), (half_w * .62, gy - .10),
                        (half_w * .54, gy + .15), (-half_w * .54, gy + .15)],
                       half_l - .04, half_l + .01)
        chrome.cylinder_between((0, gy + .03, half_l + .005),
                                (0, gy + .03, half_l + .03), .07, 8)
    else:  # master
        gloss.box((0, gy + .02, half_l - .01), (half_w * 1.30, .30, .05))
        for i in range(3):
            chrome.box((0, gy - .08 + i * .10, half_l + .018),
                       (half_w * 1.24, .03, .016))
        chrome.cylinder_between((0, gy + .02, half_l + .01),
                                (0, gy + .02, half_l + .04), .085, 4)
    # Bumpers + intake.
    black.prism_xy([(-half_w * .92, bottom + .06), (half_w * .92, bottom + .06),
                    (half_w * .87, gy - .02), (-half_w * .87, gy - .02)],
                   half_l - .06, half_l + .005)
    black.prism_xy([(-half_w * .92, bottom + .05), (half_w * .92, bottom + .05),
                    (half_w * .87, belt - .38), (-half_w * .87, belt - .38)],
                   -half_l - .005, -half_l + .06)
    if van:  # rear doors seam + handles
        gloss.box((0, (belt + H) / 2, -half_l - .008), (.018, H - belt, .014))
        for sign in (1, -1):
            black.box((sign * .14, belt + .05, -half_l - .012),
                      (.16, .04, .02))

    head = Geom()
    brake = Geom()
    lens = Geom()
    for sign in (1, -1):
        head.box((sign * half_w * .62, belt - .155, half_l + .008),
                 (half_w * .42, .035, .018), rot=(0, 0, sign * -.04))
        brake.box((sign * half_w * .64, belt - .035, -half_l - .008),
                  (half_w * .44, .04, .018))
        lens.prism_xy([(sign * x, y) for x, y in
                       ((half_w * .38, belt - .225), (half_w * .87, belt - .205),
                        (half_w * .92, belt - .135), (half_w * .71, belt - .085),
                        (half_w * .42, belt - .105))],
                      half_l + .005, half_l + .016)
        lens.prism_xy([(sign * x, y) for x, y in
                       ((half_w * .42, belt - .09), (half_w * .87, belt - .08),
                        (half_w * .91, belt - .015), (half_w * .69, belt + .02),
                        (half_w * .46, belt))],
                      -half_l - .016, -half_l - .005)

    wl = wheel(wr, 0.20 if not van else 0.225,
               spokes=6 if van else 5)
    wr_ = {name: g.mirrored_x() for name, g in wl.items()}
    trim = {"black_plastic": black, "black_gloss": gloss, "chrome": chrome,
            "silver_trim": silver, "paint": paint, "indicator_amber": amber,
            "reflector_red": red}
    return [
        ("body", [("paint", body)], None),
        ("brake_lights", [("brakelight_emissive", brake)], None),
        ("glass", [("glass_tint", glass)], None),
        ("headlights", [("headlight_emissive", head)], None),
        ("lens", [("lens_clear", lens)], None),
        ("plate_front", [("plate_mount", sw.build_plate(True))],
         [0, bottom + .22, half_l + .012]),
        ("plate_rear", [("plate_mount", sw.build_plate(False))],
         [0, belt - .24, -half_l - .012]),
        ("trim", [(n, g) for n, g in trim.items() if g.verts], None),
        ("wheel_FL", list(wl.items()), [wheel_x, wheel_y, front_z]),
        ("wheel_FR", list(wr_.items()), [-wheel_x, wheel_y, front_z]),
        ("wheel_RL", list(wl.items()), [wheel_x, wheel_y, rear_z]),
        ("wheel_RR", list(wr_.items()), [-wheel_x, wheel_y, rear_z]),
    ]


def main():
    for car_id, c in CARS.items():
        out = ROOT / "models" / "cars" / f"{car_id}.glb"
        size = sw.write_glb(build(car_id, c), out)
        out.with_suffix(".glb.b64").write_bytes(
            base64.encodebytes(out.read_bytes()))
        print(car_id, f"{size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
