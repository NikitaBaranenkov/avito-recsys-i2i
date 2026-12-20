"""Small independent Stage 6 oracle. Input sequences follow original pool rank.
Only for correctness tests on already eligible, unique, signed item IDs.
Call production code separately for catalog filtering and short-list completion.
"""
import numpy as np


def _scores(values, n):
    a = np.asarray(values, dtype=np.float64)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError("misaligned or nonfinite scores")
    return a


def _z(a):
    if not len(a) or np.all(a == a[0]):
        return np.zeros_like(a)
    return (a - a.mean()) / a.std(ddof=0)


def _order(ids, scores):
    return [ids[j] for j in np.argsort(-scores, kind="stable")]


def rank(k100, k300, f, q, ra1p, b2):
    """Return both FULL orders before truncation and backfill."""
    small, wide = list(k100), list(k300)
    for ids, cap in [(small, 100), (wide, 300)]:
        if len(ids) > cap or len(ids) != len(set(ids)):
            raise ValueError("bad pool")
    zf, zq, za = [_z(_scores(x, len(small))) for x in (f, q, ra1p)]
    triple = _order(small, 0.50*zf + 0.25*zq + 0.25*za)
    narrow = _order(small, 0.75*zf + 0.25*za)
    wide_order = _order(wide, _scores(b2, len(wide)))
    common = set(small).intersection(wide)
    donor = iter(x for x in narrow if x in common)
    ja = [next(donor) if x in common else x for x in wide_order]
    return {"J_A": ja, "TRIPLE": triple}


def test():
    a = [-1, 0, 17]
    def case(w, scores):
        return rank(a, w, [0, 2, 1], [1]*3, [0, 2, 1], scores)
    assert case([17, 88, 0, -1], [8, 7, 6, 5]) == {
        "J_A": [0, 88, 17, -1], "TRIPLE": [0, 17, -1]}
    assert case([17, 77, 0], [4, 3, 2])["J_A"] == [0, 77, 17]
    assert case([8, 9], [0, 2])["J_A"] == [9, 8]
    assert case(a, [9, 8, 7])["J_A"] == [0, 17, -1]
    assert rank([], [], [], [], [], []) == {"J_A": [], "TRIPLE": []}
    assert rank(a, a, [1]*3, [1]*3, [1]*3, [1]*3)["TRIPLE"] == a
    assert rank(a, a, [1]*3, [0, 0, 1], [0]*3, [1]*3)["TRIPLE"] == [17,-1,0]
    # The narrow winner starts outside the wide top ten.
    assert rank(range(12), range(12), range(12), range(12), range(12),
                range(12,0,-1))["J_A"][0] == 11
    for bad in ([], [float("nan")], [float("inf")]):
        try:
            case([5], bad)
        except ValueError:
            continue
        raise AssertionError("invalid scores accepted")
    print("Stage 6 oracle OK")


if __name__ == "__main__":
    test()
