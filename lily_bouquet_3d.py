#!/usr/bin/env python3
"""
LILIUM ORIENTALIS - animated 3D point-cloud lily bouquet.

Stage 01: stems and lanceolate leaves grow
Stage 02: buds open (petal kinematics)
Stage 03: finished bouquet, rotating

Needs:  pip install numpy matplotlib   (pillow for GIF, ffmpeg for MP4)

Usage:
  python lily_bouquet_3d.py                    # live window
  python lily_bouquet_3d.py --save lily.mp4    # or lily.gif
  python lily_bouquet_3d.py --still lily.png   # single frame (use --t 0..1)
  python lily_bouquet_3d.py --stems 3 --seed 4
"""
import argparse
import numpy as np


DETAIL = 1.0      # point density multiplier (--detail); higher = smoother, slower
RING = 8          # dots around each stem
NS = 260          # samples along each stem


# ----------------------------------------------------------------- helpers
def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def rot_to(axis):
    """Rotation matrix taking +z onto `axis`."""
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(z, axis)
    c = float(axis @ z)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def tube(center, radius, ring=5):
    """Dotted cylinder around a polyline."""
    T = np.gradient(center, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9
    ref = np.where(np.abs(T[:, 2:3]) < 0.9, np.array([[0, 0, 1.0]]),
                   np.array([[1.0, 0, 0]]))
    N = np.cross(T, ref)
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    B = np.cross(T, N)
    th = np.linspace(0, 2 * np.pi, ring, endpoint=False)
    P = center[:, None, :] + radius[:, None, None] * (
        np.cos(th)[None, :, None] * N[:, None, :]
        + np.sin(th)[None, :, None] * B[:, None, :])
    return P.reshape(-1, 3)


# ------------------------------------------------------------------ sheets
class Sheet:
    """A lanceolate surface (tepal or leaf) as a jittered cloud of dots.

    Local frame: z is the organ axis, `phi` is its azimuth around that axis.
    The centre line leaves the axis at angle a0 and bends outward by a1*o,
    where o in [0,1] is the opening amount.
    """

    def __init__(self, phi, length, width, a0, a1, power=1.6, fold=0.6,
                 ruffle=0.0, nu=26, nv=13):
        rng = np.random.default_rng(int(abs(phi) * 1e6) % (2 ** 32))
        nu, nv = int(nu * DETAIL), int(nv * DETAIL)
        U, V = np.meshgrid(np.linspace(0.03, 1, nu), np.linspace(-1, 1, nv),
                           indexing="ij")
        # jitter by up to half a cell so the grid never beats against the pixels
        U = np.clip(U + rng.uniform(-0.5, 0.5, U.shape) * 0.97 / nu, 0.03, 1)
        V = np.clip(V + rng.uniform(-0.5, 0.5, V.shape) * 2.0 / nv, -1, 1)
        self.U, self.V = U, V
        self.phi, self.L = phi, length
        self.a0, self.a1, self.power = a0, a1, power
        self.fold, self.ruffle = fold, ruffle
        self.W = width * U ** 0.65 * (1 - U) ** 0.9 / 0.348    # half width at each dot
        self.uu = np.linspace(0.03, 1, 160)                    # centre-line samples
        self.du = np.gradient(self.uu)

    def positions(self, o=1.0, scale=1.0):
        uu = self.uu
        a_c = self.a0 + self.a1 * o * uu ** self.power
        rc = np.cumsum(np.sin(a_c) * self.du) * self.L
        zc = np.cumsum(np.cos(a_c) * self.du) * self.L
        U, V, W = self.U, self.V, self.W
        a = self.a0 + self.a1 * o * U ** self.power
        lift = (self.fold * V ** 2 * W
                + self.ruffle * np.sin(11 * U + 3 * self.phi) * V ** 4 * W * 0.3)
        r = np.interp(U, uu, rc) + (-np.cos(a)) * lift
        z = np.interp(U, uu, zc) + np.sin(a) * lift
        tang = V * W
        c, s = np.cos(self.phi), np.sin(self.phi)
        P = np.stack([r * c - tang * s, r * s + tang * c, z], axis=-1)
        return P.reshape(-1, 3) * scale


def tepal_colors(sh, rng):
    U, V = sh.U.ravel(), sh.V.ravel()
    base = np.array([1.0, 0.97, 0.98])
    band = (smooth((U - 0.10) / 0.25) * (1 - smooth((U - 0.78) / 0.22))
            * np.clip(1 - np.abs(V) ** 1.6, 0, 1))
    p = np.clip(band * (0.7 + 0.3 * np.cos(V * 8.0)) * 0.95, 0, 1)[:, None]
    pink = (np.array([1.0, 0.62, 0.78]) * (1 - p) + np.array([0.88, 0.18, 0.50]) * p)
    col = base * (1 - p) + pink * p
    spk = (rng.random(len(U)) < 0.05) & (p[:, 0] > 0.4)
    col[spk] = [0.72, 0.12, 0.40]
    col[U < 0.14] = [0.80, 0.95, 0.55]
    return col


def leaf_colors(sh):
    U, V = sh.U.ravel(), sh.V.ravel()
    t = U[:, None]
    col = np.array([0.06, 0.50, 0.16]) * (1 - t) + np.array([0.40, 0.88, 0.32]) * t
    col += 0.22 * (np.abs(V) < 0.12)[:, None]
    return np.clip(col, 0, 1)


# ------------------------------------------------------------------ flower
class Flower:
    def __init__(self, rng, size, o_final, bud=False):
        self.size, self.o_final, self.bud = size, o_final, bud
        roll = rng.uniform(0, 2 * np.pi)
        self.sheets = []
        for k in range(3):   # outer tepals
            self.sheets.append(Sheet(roll + np.deg2rad(90 + 120 * k), 1.15, 0.22,
                                     0.28, 1.75, power=1.3, fold=0.30,
                                     ruffle=0.06, nu=54, nv=20))
        for k in range(3):   # inner tepals, wider
            self.sheets.append(Sheet(roll + np.deg2rad(30 + 120 * k), 1.10, 0.30,
                                     0.22, 1.60, power=1.3, fold=0.30,
                                     ruffle=0.06, nu=54, nv=20))
        self.cols = np.vstack([tepal_colors(s, rng) for s in self.sheets])
        # stamens + pistil
        self.stamen_psi = roll + np.deg2rad([20, 80, 140, 200, 260, 320])
        self.blob = rng.normal(size=(6, 30, 3)) * [0.022, 0.022, 0.06]
        self.pistil_psi = roll + 0.5
        self.pblob = rng.normal(size=(26, 3)) * 0.03
        self.s = np.linspace(0, 1, 26)

    @staticmethod
    def _filament(s, length, psi, b0, b1, o):
        b = b0 + b1 * o * s
        ds = np.gradient(s)
        r = np.cumsum(np.sin(b) * ds) * length
        z = np.cumsum(np.cos(b) * ds) * length
        return np.stack([r * np.cos(psi), r * np.sin(psi), z], axis=1)

    def local(self, o, scale):
        """Points, colours, sizes in the flower's local frame."""
        P = [sh.positions(o, scale) for sh in self.sheets]
        C = [self.cols]
        S = [np.full(len(self.cols), 5.0)]
        if not self.bud:
            for psi, bl in zip(self.stamen_psi, self.blob):
                f = self._filament(self.s, 0.62, psi, 0.18, 0.55, o) * scale
                P.append(f)
                C.append(np.tile([0.80, 0.90, 0.60], (len(f), 1)))
                S.append(np.full(len(f), 3.5))
                P.append(f[-1] + bl * scale)
                C.append(np.tile([0.55, 0.25, 0.10], (len(bl), 1)))
                S.append(np.full(len(bl), 6.0))
            f = self._filament(self.s, 0.85, self.pistil_psi, 0.05, 0.25, o) * scale
            P.append(f)
            C.append(np.tile([0.75, 0.95, 0.65], (len(f), 1)))
            S.append(np.full(len(f), 3.5))
            P.append(f[-1] + self.pblob * scale)
            C.append(np.tile([0.90, 1.00, 0.70], (len(self.pblob), 1)))
            S.append(np.full(len(self.pblob), 6.0))
        return np.vstack(P), np.vstack(C), np.concatenate(S)


# ---------------------------------------------------------------- bouquet
class Bouquet:
    def __init__(self, n_stems=5, seed=7):
        rng = np.random.default_rng(seed)
        self.stems, self.leaves, self.flowers, self.pedicels = [], [], [], []
        S = np.linspace(0, 1, NS)
        teal = np.array([0.18, 0.78, 0.58])

        for i in range(n_stems):
            if i == 0:
                psi, R, H = 0.0, 0.0, 7.0
            else:
                psi = 2 * np.pi * (i - 1) / max(n_stems - 1, 1) + rng.uniform(-0.2, 0.2)
                R, H = rng.uniform(1.4, 2.0), rng.uniform(5.4, 6.4)
            out = np.array([np.cos(psi), np.sin(psi), 0])
            per = np.array([-np.sin(psi), np.cos(psi), 0])
            base = out * 0.12
            top = out * R + [0, 0, H]
            bow = rng.uniform(-0.35, 0.35)
            C = (base + (top - base) * S[:, None]
                 + per * bow * np.sin(np.pi * S)[:, None])
            T = np.gradient(C, axis=0)
            T /= np.linalg.norm(T, axis=1, keepdims=True)
            pts = tube(C, 0.055 * (1 - 0.4 * S), RING)
            self.stems.append(dict(C=C, T=T, S=S, pts=pts, delay=0.02 * i,
                                   cols=np.tile(teal, (len(pts), 1))
                                   * rng.uniform(0.85, 1.1, (len(pts), 1))))

            def at(s, C=C, T=T):
                return (np.array([np.interp(s, S, C[:, k]) for k in range(3)]),
                        np.array([np.interp(s, S, T[:, k]) for k in range(3)]))

            # leaves
            n_leaf = 7
            for k in range(n_leaf):
                s = 0.14 + 0.52 * k / (n_leaf - 1)
                pos, tan = at(s)
                phi = k * 2.4 + rng.uniform(-0.3, 0.3)
                L = (2.3 - 1.1 * s) * rng.uniform(0.9, 1.1)
                lf = Sheet(phi, L, 0.30, 0.85, 0.9, power=1.4, fold=0.5,
                           nu=44, nv=16)
                self.leaves.append(dict(sheet=lf, pos=pos, R=rot_to(tan), s=s,
                                        stem=i, cols=leaf_colors(lf)))

            # flowers: top, two side flowers, one bud
            specs = [(1.0, None, 1.45, 1.0, 0.30), (0.76, 1, 1.3, 1.0, 0.36),
                     (0.87, -1, 1.2, 0.95, 0.42), (0.94, 1, 0.8, 0.07, 0.50)]
            for s, side, size, o_f, t0 in specs:
                pos, tan = at(s)
                if side is None:
                    axis = tan * 0.8 + out * 0.45
                    anchor, ped = pos, None
                else:
                    az = psi + side * rng.uniform(1.0, 2.0)
                    horiz = np.array([np.cos(az), np.sin(az), 0])
                    d = horiz * 0.9 + tan * 0.7
                    d /= np.linalg.norm(d)
                    ln = rng.uniform(0.8, 1.1)
                    tt = np.linspace(0, 1, 40)[:, None]
                    line = pos + d * ln * tt + [0, 0, 0.12] * np.sin(np.pi * tt)
                    anchor = line[-1]
                    axis = horiz * 0.7 + np.array([0, 0, 0.5])
                    ped = tube(line, np.full(40, 0.03), 6)
                    if o_f < 0.2:
                        axis = d + [0, 0, 0.5]
                fl = Flower(rng, size, o_f, bud=o_f < 0.2)
                self.flowers.append(dict(fl=fl, anchor=anchor, R=rot_to(axis),
                                         s=s, stem=i, t0=t0 + rng.uniform(0, 0.12),
                                         ped=ped, ped_anchor=pos))

        # ribbon
        s_r = 0.17
        ring_c = np.mean([np.array([np.interp(s_r, st["S"], st["C"][:, k])
                                    for k in range(3)]) for st in self.stems], axis=0)
        rad = max(np.linalg.norm(
            np.array([np.interp(s_r, st["S"], st["C"][:, k]) for k in range(3)])[:2]
            - ring_c[:2]) for st in self.stems) + 0.08
        th = np.linspace(0, 2 * np.pi, 260, endpoint=False)
        rb = []
        for dz in np.linspace(-0.12, 0.12, 6):
            rb.append(np.stack([ring_c[0] + rad * np.cos(th),
                                ring_c[1] + rad * np.sin(th),
                                np.full_like(th, ring_c[2] + dz)], axis=1))
        front = ring_c + [rad, 0, 0]
        e = np.linspace(0, 2 * np.pi, 90)
        for sgn in (-1, 1):
            rb.append(np.stack([front[0] + 0.12 + 0.0 * e,
                                front[1] + sgn * (0.45 + 0.45 * np.cos(e)),
                                front[2] + 0.22 * np.sin(e)], axis=1))
            tl = np.linspace(0, 1, 40)
            rb.append(np.stack([front[0] + 0.1 + 0.15 * tl,
                                front[1] + sgn * 0.25 * tl,
                                front[2] - 0.15 - 1.0 * tl], axis=1))
        self.ribbon = np.vstack(rb)
        self.ribbon_c = np.tile([0.95, 0.30, 0.55], (len(self.ribbon), 1))
        self.n_stems = n_stems

    # ---- build the point cloud for animation time t in [0, 1]
    def cloud(self, t):
        P, C, S = [], [], []
        gs = []
        for st in self.stems:
            g = smooth((t - st["delay"]) / 0.26)
            gs.append(g)
            k = int(g * (len(st["S"]) - 1)) + 1
            if g > 0:
                n = max(k, 2) * RING
                P.append(st["pts"][:n])
                C.append(st["cols"][:n])
                S.append(np.full(n, 4.0))

        for lf in self.leaves:
            sc = smooth((gs[lf["stem"]] - lf["s"]) / 0.2)
            if sc > 0.02:
                p = lf["sheet"].positions(1.0, sc) @ lf["R"].T + lf["pos"]
                P.append(p)
                C.append(lf["cols"])
                S.append(np.full(len(p), 4.5))

        for fd in self.flowers:
            if gs[fd["stem"]] < fd["s"] - 0.02:
                continue
            q = smooth((t - fd["t0"] + 0.14) / 0.12)
            if q <= 0.01:
                continue
            op = smooth((t - fd["t0"]) / 0.22)
            fl = fd["fl"]
            if fd["ped"] is not None:
                rel = fd["ped"] - fd["ped_anchor"]
                p = fd["ped_anchor"] + rel * q
                P.append(p)
                C.append(np.tile([0.22, 0.75, 0.50], (len(p), 1)))
                S.append(np.full(len(p), 3.5))
            scale = fl.size * (0.35 + 0.65 * q) * (0.75 + 0.25 * op)
            o = fl.o_final * op
            p, c, s = fl.local(o, scale)
            anchor = fd["anchor"] if fd["ped"] is None else \
                fd["ped_anchor"] + (fd["anchor"] - fd["ped_anchor"]) * q
            P.append(p @ fd["R"].T + anchor)
            C.append(c)
            S.append(s)

        if t > 0.12:
            P.append(self.ribbon)
            C.append(self.ribbon_c)
            S.append(np.full(len(self.ribbon), 5.0))
        if not P:   # nothing has grown yet
            return np.zeros((1, 3)), np.zeros((1, 3)), np.zeros(1)
        return np.vstack(P), np.vstack(C), np.concatenate(S)


# ------------------------------------------------------------------ render
STAGES = [(0.0, "STAGE 01 // VASCULAR STEMS & LANCEOLATE FOLIAGE"),
          (0.30, "STAGE 02 // PETAL KINEMATICS & MORPHOLOGY"),
          (0.82, "STAGE 03 // COMPLETE BOTANICAL SPECIMEN (FINAL)")]


def project(P, az, elev=0.22, D=26.0, zc=3.6):
    c, s = np.cos(az), np.sin(az)
    x = P[:, 0] * c + P[:, 1] * s
    y = -P[:, 0] * s + P[:, 1] * c
    z = P[:, 2] - zc
    ce, se = np.cos(elev), np.sin(elev)
    sy = z * ce + y * se
    depth = y * ce - z * se
    f = D / (D + depth)
    return x * f, sy * f + zc, depth, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stems", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--frames", type=int, default=360)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--caption", default="for the one who brings flowers")
    ap.add_argument("--detail", type=float, default=1.0,
                    help="point density; 0.6 = fast preview, 1.5 = extra smooth")
    ap.add_argument("--dot", type=float, default=0.36,
                    help="dot size multiplier (smaller = smoother look)")
    ap.add_argument("--save", help="output .mp4 or .gif")
    ap.add_argument("--still", help="save a single PNG frame")
    ap.add_argument("--t", type=float, default=1.0, help="time for --still (0-1)")
    args = ap.parse_args()

    import matplotlib
    if args.save or args.still:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.lines import Line2D

    global DETAIL
    DETAIL = args.detail
    scene = Bouquet(args.stems, args.seed)

    fig = plt.figure(figsize=(6, 8), facecolor="black")
    ax = fig.add_axes([0, 0.08, 1, 0.86], facecolor="black")
    ax.set_xlim(-4.3, 4.3)
    ax.set_ylim(-1.2, 9.6)
    ax.set_aspect("equal")
    ax.axis("off")
    sc = ax.scatter([0], [0], s=1, linewidths=0)

    mono = dict(family="monospace", fontweight="bold")
    fig.text(0.04, 0.955, "LILIUM ORIENTALIS", color="#dff3ff", fontsize=13, **mono)
    fig.text(0.04, 0.932, f"BOUQUET // {args.stems} STEMS", color="#7f95a6",
             fontsize=8, **mono)
    cap_txt = fig.text(0.5, 0.125, args.caption, color="#ffd6e7", fontsize=17,
                       family="serif", style="italic", ha="center", alpha=0.0)
    stage_txt = fig.text(0.04, 0.062, "", color="#ffd54a", fontsize=9, **mono)
    pct_txt = fig.text(0.04, 0.025, "", color="#8a8a8a", fontsize=7, family="monospace")
    bar = Line2D([0.04, 0.04], [0.047, 0.047], color="#ffd54a", lw=2,
                 transform=fig.transFigure)
    fig.add_artist(bar)

    def draw(frame):
        t = min(frame / (args.frames * 0.92), 1.0)
        P, C, S = scene.cloud(t)
        x, y, depth, f = project(P, az=0.5 + 2 * np.pi * t)
        order = np.argsort(-depth)            # far first
        fog = 0.62 + 0.38 * (1 - (depth - depth.min()) / (np.ptp(depth) + 1e-9))
        sc.set_offsets(np.column_stack([x, y])[order])
        sc.set_facecolor(np.clip(C * fog[:, None], 0, 1)[order])
        sc.set_sizes((S * f ** 2 * args.dot / DETAIL)[order])
        cap_txt.set_alpha(float(smooth((t - 0.70) / 0.2)))   # fades in as it blooms
        stage_txt.set_text([s for th, s in STAGES if t >= th][-1])
        pct_txt.set_text(f"{int(round(t * 100)):d}% COMPILED")
        bar.set_xdata([0.04, 0.04 + 0.92 * t])
        return sc,

    if args.still:
        draw(int(args.t * args.frames * 0.92))
        fig.savefig(args.still, dpi=150, facecolor="black")
        print("saved", args.still)
        return

    anim = FuncAnimation(fig, draw, frames=args.frames, interval=1000 / args.fps,
                         blit=False)
    if args.save:
        anim.save(args.save, fps=args.fps, dpi=110,
                  savefig_kwargs={"facecolor": "black"})
        print("saved", args.save)
    else:
        plt.show()


if __name__ == "__main__":
    main()