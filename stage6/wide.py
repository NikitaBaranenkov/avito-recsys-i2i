from common import *
from reuse import combine
import pickle

channels = "CDBV"
deep = (
    ["rank_full_F", "rank_full_P"]
    + [p + s for p in ["rank_L_", "score_L_", "censored_"] for s in channels]
    + ["votes_L"]
)


def generate(d, q, meta, widths, anchors=None, pack=None):
    from native import markets, native, configs, Counter

    stats = Counter()
    rows = []
    for k, group in markets(d, {i: meta[i] for i in q["q"]}).items():
        if pack is not None:
            maps,it,ev=pack
        else:
            with open(src / str(d) / f"pack{k}", "rb") as fp:
                maps, it, ev = pickle.load(fp)
        check(
            it.dtype == ev.dtype == np.int32
            and it.flags.c_contiguous
            and ev.flags.c_contiguous
            and it[:, 2].max() < d * D
            and ev[:, 2].max() < d * D
        )
        for market, qs in group.items():
            lo, hi, l, r = maps[market]
            items = it[lo:hi]
            z = {i: {} for i, v in qs}
            for s in channels:
                for i, x, y in native(configs[s], d, items, ev[l:r], qs, 301, stats):
                    ok = x >= 0
                    z[i][s] = (x[ok].tolist(), y[ok].tolist())
            for i, v in qs:
                check(v[4] < d * D and not v[-1] and len(items) == v[7])
                f = v[9]
                ban = set(v[8])
                a = z[i]
                if anchors is not None:
                    align(i, items, a, anchors)
                pools = [combine(f, v[10], [a[s][0] for s in "CDB"], w) for w in widths]
                union = list(dict.fromkeys(j for p in pools for j in p))
                if not union:
                    continue
                check(not ban.intersection(union))
                pos = {j: u for u, j in enumerate(union)}
                mat = np.full((len(pos), len(widths) + 25), np.nan, "f")
                for j, p in enumerate(pools):
                    check(len(set(p)) == len(p))
                    mat[[pos[t] for t in p], j] = np.arange(1, len(p) + 1)
                m = mat[:, len(widths) :]
                for j, t in enumerate(f, 1):
                    if t in pos:
                        m[pos[t], 10] = j
                bans = np.sort(list(ban))
                m[:, 11] = np.asarray(union) + 1 - np.searchsorted(bans, union)
                for j, s in enumerate(channels):
                    xx, yy = a[s]
                    check(len(set(xx)) == len(xx) and not ban.intersection(xx))
                    m[:, 20 + j] = len(xx) > 300
                    for rank, t in enumerate(xx[:300], 1):
                        if t in pos:
                            u = pos[t]
                            m[u, 12 + j] = rank
                            m[u, 16 + j] = yy[rank - 1]
                            m[u, 20 + j] = 0
                m[:, 24] = np.isfinite(m[:, 12:15]).sum(1)
                m[:, :6] = np.where(m[:, 10:16] <= 100, m[:, 10:16], np.nan)
                m[:, 6:10] = np.where(m[:, 12:16] <= 100, m[:, 16:20], np.nan)
                rows.append((np.full(len(pos), i, np.uint32), items[union, 0], mat))
    print(stats, flush=True)
    names = (
        [f"r{w}" for w in widths] + list("FPCDBV") + ["s" + s for s in channels] + deep
    )
    if not rows:
        return pl.DataFrame(schema={**dict.fromkeys(names,pl.Float32),"q":pl.UInt32,"i":pl.Int32,"rank":pl.UInt32})
    raw = pl.DataFrame(
        np.concatenate([v[2] for v in rows]),
        schema=names,
        orient="row",
        nan_to_null=True,
    ).with_columns(
        q=pl.Series(np.concatenate([v[0] for v in rows])),
        i=pl.Series(np.concatenate([v[1] for v in rows])),
    )
    return raw.sort("q", maintain_order=True).with_columns(
        rank=C("i").cum_count().over("q")
    )


def project(d, q, raw):
    from projection import rebuild

    x, stats = rebuild(
        d, q, raw.select(K + list("FPCDBV") + ["s" + s for s in channels])
    )
    print(stats, flush=True)
    return x.hstack(
        raw.select(
            deep + [s for s in raw.columns if s.startswith("r") and s[1:].isdigit()]
        )
    )


def at(raw, w):
    if w == "B200":
        w = 200
    if w == "BN":
        w = read(out / "width.json")["K"]
        rank = pl.coalesce("r100", C(f"r{w}") + 100)
        return (
            raw.with_columns(_key=rank)
            .drop_nulls("_key")
            .sort("q", "_key")
            .with_columns(rank=C("i").cum_count().over("q"))
            .filter(C("rank") <= w)
        )
    k = f"r{w}"
    return raw.drop_nulls(k).with_columns(rank=C(k).cast(pl.UInt32)).sort("q", "rank")


def past(d):
    return (
        pl.read_parquet(src / str(day(d)) / "q.parquet")
        .select("q", "u", "a", "m", "r", "ta")
        .sort("q")
    )


def metadata(d):
    with open(src / str(day(d)) / "meta", "rb") as fp:
        return pickle.load(fp)


def align(i, items, a, anchors):
    # Archive contains shallow ranks only for observed K100 cards.
    # Constrain only permutations of numerically tied, present candidates.
    lookup, audit = anchors
    for s, expected in lookup[i].items():
        xx, yy = a[s]
        real_ids = items[xx,0].tolist()
        for rank, item, score in expected:
            j=rank-1
            if j<len(xx) and real_ids[j]==item:
                continue
            h=real_ids.index(item) if item in real_ids else -1
            ok=h>=0 and j<len(xx) and (
                np.float32(yy[h])==np.float32(yy[j])==np.float32(score)
                and np.isclose(yy[h],yy[j],atol=1e-15,rtol=1e-12))
            record=dict(q=i,channel=s,rank=rank,actual=h+1,item=item,expected=score,
                        window=list(zip(real_ids[max(0,j-2):j+3],yy[max(0,j-2):j+3])),
                        observed=yy[h] if h>=0 else None,accepted=bool(ok))
            with audit.open('a') as f:print(json.dumps(record),file=f)
            check(ok,'non-tie source mismatch '+str(record))
            for arr in (xx,yy,real_ids):
                arr[j],arr[h]=arr[h],arr[j]
