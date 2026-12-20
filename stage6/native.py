from common import *
import ctypes as ct,ctypes
from collections import Counter,defaultdict
H=Path.cwd()
configs={'C': {'binary': 1, 'cap': 192, 'family': 'C', 'seeds': 60, 'seedtime': 14, 'smooth': 30}, 'D': {'alpha': 0.5, 'beta': 0, 'binary': 1, 'cap': 64, 'family': 'D', 'seeds': 20, 'tau': 3, 'top': 800}, 'B': {'family': 'B', 'seeds': 80, 'tau': 5}, 'V': {'alpha': 1, 'cap': 128, 'continuous': 0, 'family': 'E', 'fav': 3, 'gap': 180, 'near': 200, 'seeds': 20, 'tau': 3, 'top': 500}}
P, I = ct.c_void_p, ct.c_int
dll = ct.CDLL(str(H / "engine.so"))
dll.build.argtypes = [P, I, P, I, I, P, P]
dll.build.restype = P
dll.search.argtypes = [P, I, P, I, P, I, P, I, I, P, P]
dll.search.restype = None
dll.release.argtypes = [P]
dll.release.restype = None
base = dict(
    w=28,
    horizon=28,
    tau=3,
    decay=0.35,
    agg=0,
    alpha=0.5,
    beta=0,
    cap=32,
    exclude=0,
    fav=1,
    smooth=0,
    gap=30,
    top=0,
    near=200,
    hours=24,
    conv=0,
    fresh=0,
    local=0,
    continuous=0,
    seedtime=0,
    binary=0,
    norm=0,
    k1=1.5,
    b=0.75,
)
recent = dict(family="B")


def seeds(v, c, T):
    u, m, r, anc, ta, k, j, n, ban, f, nf, h, last, y = v
    idx = [j] + h
    times = [ta] + last
    if c.get("profile") == "fav":
        idx = [j] + list(dict.fromkeys(f[:nf] + h))
        times = [ta] + [dict(zip(h, last)).get(i, T - 28 * D) for i in idx[1:]]
    if c.get("profile") == "session":
        lim = next(
            (l for l in range(1, len(times)) if times[l - 1] - times[l] > 1800),
            len(idx),
        )
        idx = idx[:lim]
    idx = idx[: c.get("seeds", 10)]
    fav = set(f[:nf])
    return np.array(
        [idx, [i in fav for i in idx], [T - t for t in times[: len(idx)]]], np.int32
    )

def native(c, d, items, ev, qs, K, stats):
    family = c["family"]
    mode = {"B": 1, "C": 2, "D": 3, "E": 4, "F": 6 if c.get("contact") else 5}[family]
    conf = np.array([mode] + [c.get(k, v) for k, v in base.items()], np.float64)
    cnt = np.zeros(6, np.int64)
    T = d * D
    start = time.monotonic()
    ptr = dll.build(
        items.ctypes.data,
        len(items),
        ev.ctypes.data,
        len(ev),
        T,
        conf.ctypes.data,
        cnt.ctypes.data,
    )
    stats["build_sec"] += time.monotonic() - start
    start = time.monotonic()
    try:
        for t, v in qs:
            s = seeds(v, c, T)
            ban = np.array(v[8], np.int32)
            f = np.array(v[9], np.int32)
            out = np.full(K, -1, np.int32)
            score = np.zeros(K)
            dll.search(
                ptr,
                v[0],
                s.ctypes.data,
                s.shape[1],
                ban.ctypes.data,
                len(ban),
                f.ctypes.data,
                len(f),
                K,
                out.ctypes.data,
                score.ctypes.data,
            )
            yield t, out, score
    finally:
        dll.release(ptr)
    stats.update(
        dict(
            zip(
                [
                    "user_market",
                    "over_cap",
                    "unique_view_edges",
                    "sessions",
                    "pairs",
                    "seed_edges",
                ],
                map(int, cnt),
            )
        )
    )
    stats["extract_sec"] += time.monotonic() - start

def markets(d, M):
    by = defaultdict(lambda: defaultdict(list))
    for t, v in M.items():
        by[v[5]][v[1:3]].append((t, v))
    return by
def pop(v, K=100):
    ban = set(v[8])
    return [i for i in range(min(v[7], K + len(ban))) if i not in ban][:K]
fn=ct.CDLL(str(H/'edges.so')).edges
def calculate(t, h, r):
    h = np.ascontiguousarray(h, dtype=np.int32)
    r = np.ascontiguousarray(r, dtype=np.int32)
    check(
        h.shape[1] == 4
        and r.shape[1] == 8
        and h[:, 2].max() < t
        and h[:, 2].min() >= t - 8 * D
    )
    a = np.full((len(r), 19), np.nan, "f")
    fn(
        t,
        len(h),
        ctypes.c_void_p(h.ctypes.data),
        len(r),
        ctypes.c_void_p(r.ctypes.data),
        ctypes.c_void_p(a.ctypes.data),
    )
    return a
