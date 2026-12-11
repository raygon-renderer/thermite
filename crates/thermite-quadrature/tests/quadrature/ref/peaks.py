"""Peaks and near-poles: the miss-the-peak traps."""

from common import PI, P, mp, rnd, write


def cases(ty, rng):
    R = lambda x: rnd(x, ty)
    cs = []
    add = cs.append
    # K23: one peak 1/230 wide at 3/23.
    add(P("k23_peak", 0, 1, lambda x, p: 1 / (1 + (230 * x - 30) ** 2),
          exact=lambda p: (mp.atan(200) + mp.atan(30)) / 230, pts=[mp.mpf(3) / 23], grid=64))
    p = [R("0.2"), R("0.4"), R("0.6")]
    pk = [(p[0], False), (p[1], False), (p[2], False)]
    # K21, GSL/Gander-Gautschi form: peaks of width 1/20, 1/400, 1/8000 (Gonnet: routines miss the
    # third).
    add(P("k21_sech", 0, 1, lambda x, p: mp.sech(20 * (x - p[0])) + mp.sech(400 * (x - p[1])) + mp.sech(8000 * (x - p[2])),
          p=p, pts=p, grid=64, hints=pk))
    # K21, Kahaner form (Burkardt p21).
    add(P("k21_sech_pow", 0, 1,
          lambda x, p: mp.sech(10 * (x - p[0])) ** 2 + mp.sech(100 * (x - p[1])) ** 4 + mp.sech(1000 * (x - p[2])) ** 6,
          p=p, pts=p, grid=64, hints=pk))
    # Lorentzian 4^-a/((x - pi/4)^2 + 16^-a) (Burkardt p37; QAGS's silent failure at a = 16).
    # Width 4^-a against the spacing of x near pi/4, 1.1e-16 (f64) and 6e-8 (f32): at a = 16 the
    # f32 peak (2.3e-10 wide) falls between two floats; no promise there.
    for a in [5, 10, 16]:
        p = [mp.mpf(4) ** -a, mp.mpf(16) ** -a, R(PI / 4)]
        add(P("lorentz", 0, 1, lambda x, p: p[0] / ((x - p[2]) ** 2 + p[1]), p=p,
              exact=lambda p: mp.atan((1 - p[2]) / p[0]) + mp.atan(p[2] / p[0]), pts=[p[2]], grid=64,
              hints=[(p[2], False)], promise="none" if (ty == "f32" and a == 16) else "adaptive"))
    # K16: 50/(pi (2500 x^2 + 1)) on [0, 10], a peak 1/50 wide at the end.
    add(P("k16_lorentz_end", 0, 10, lambda x, p: p[0] / (2500 * x * x + 1), p=[R(50 / PI)],
          exact=lambda p: p[0] * mp.atan(500) / 50, grid=64))
    # K14: sqrt(50) e^{-50 pi x^2} on [0, 10].
    add(P("k14_gauss_end", 0, 10, lambda x, p: p[0] * mp.exp(-p[1] * x * x), p=[R(mp.sqrt(50)), R(50 * PI)],
          exact=lambda p: p[0] * mp.sqrt(PI / p[1]) / 2 * mp.erf(10 * mp.sqrt(p[1])), grid=64))
    # K15: 25 e^{-25x} on [0, 10].
    add(P("k15_exp_end", 0, 10, lambda x, p: 25 * mp.exp(-25 * x), exact=lambda p: 1 - mp.exp(-250), grid=64))
    for c in cs:
        if c.promise == "all":
            c.promise = "adaptive"
    return cs


if __name__ == "__main__":
    write("peaks", cases)
