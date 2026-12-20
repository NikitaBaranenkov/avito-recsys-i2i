from native import *
old=src
now=time.monotonic
def join(x, y, k):
    return x.join(y, on=k, how="left", validate="m:1", maintain_order="left")

from functools import lru_cache
live=Path('/tmp/stage6')
@lru_cache(1)
def context(d):
    check(d in days or d in (-3,0))
    t=d*D
    mr=["m","r"]
    root=old if d in days else live
    path=root/str(d)
    a = pl.read_parquet(
        path / ("active.parquet" if d==0 else "items/*.parquet"), columns=["i", "m", "r", "l", "v1", "v7", "end"]
    ).drop_nulls("r")
    contacts = pl.read_parquet(path / "contacts.parquet")
    history = pl.scan_parquet(
        [str(root / f"hist/b={i}/*.parquet") for i in range(32)], hive_partitioning=False
    ).filter(C("t") < t)
    pop = pl.read_parquet([root / f"pop{d}_{i}.parquet" for i in range(32)])
    check(pop["end"].max() < t)
    b = join(a, pop.drop("end"), "i").with_columns(
        pl.col("support","wins","v6","v24","v168","f24","f168","c24","c168","views6").fill_null(0)
    )
    prior_rate=b["wins"].sum()/b["support"].sum()
    if d in (-3,0):
        q=pl.read_parquet(path/"q.parquet")
        a=a.join(q.select(mr).unique(),on=mr,how="semi")
        b=b.join(a.select("i"),on="i",how="semi")
    del pop
    ml = mr + ["l"]
    b = b.with_columns(
        pr=C("wins").sum().over(mr) / C("support").sum().over(mr),
        mp=C("v1").rank().over(mr) / pl.len().over(mr),
        mlp=C("v1").rank().over(ml) / pl.len().over(ml),
        rel=C("v1").log1p() - C("v1").median().over(ml).log1p(),
    )
    b = b.with_columns(pr=C("pr").fill_nan(prior_rate))
    b = b.with_columns(
        lpr=(C("wins").sum().over(ml) + 20 * C("pr"))
        / (C("support").sum().over(ml) + 20)
    )

    b=b.drop("m","r","l","end","v1","v7")
    if d in (-3,0):
        history=pl.scan_parquet(path/"users.parquet")
        edges=None
    else:
        edges=history
    # For fresh snapshots cache all request-user events once in this worker.
    if edges is None:history=history.collect().lazy()
    return a,b,contacts,history,edges

def rebuild(d,q,features):
    start=now()
    a,b,contacts,history,edges=context(d)
    if d in (-3,0):a,b=market_pair
    t=T=d*D
    check(a["end"].max() < t and q["ta"].max() < t)
    mr = MR = ["m", "r"]
    z = features.select(K).join(q, on="q")
    check(z.n_unique(K[:2]) == len(features) and not z.filter(C("a") == C("i")).height)
    check(
        not z.join(contacts, on=["u", "i"], how="semi").height
        and z.join(a, on=["i", "m", "r"], how="semi").height == len(z)
    )
    h = history.join(q.lazy().select("u").unique(), on="u", how="semi").collect()
    cold = now()
    hist = h.group_by("u", "i").agg(
        views=C("t").filter(C("e") == 0).n_unique(),
        lastview=C("t").filter(C("e") == 0).max(),
        lastfav=C("t").filter(C("e") == 1).max(),
    )
    times = (
        h.select("u", "t")
        .unique()
        .sort("u", "t")
        .with_columns(gap=C("t").diff().over("u"))
        .group_by("u")
        .agg(start=C("t").filter(C("gap").fill_null(1801) > 1800).max())
    )
    ctx = join(q, times, "u")
    ctx = join(ctx, contacts.group_by("u").len("prior"), "u").with_columns(
        C("prior").fill_null(0)
    )
    ctx = join(ctx, a.select(a="i", al="l"), "a")
    ctx = join(ctx, a.group_by(MR).len("market"), MR)
    ctx = join(
        ctx,
        h.join(ctx.select("q", "u", "start", "ta"), on="u")
        .group_by("q")
        .agg(session=(C("t") >= C("start")).sum(), after=(C("t") > C("ta")).sum()),
        "q",
    )

    def enrich(z):
        z = join(
            join(join(z, ctx.select("q", "u", "al", "start"), "q"), hist, ["u", "i"]),
            a.select("i", "l", "v1", "v7", "end"),
            "i",
        )
        return z.with_columns(
            views=C("views").fill_null(0),
            seen=C("lastview").is_not_null(),
            fav=C("lastfav").is_not_null(),
            view_age=T - C("lastview"),
            fav_age=T - C("lastfav"),
            local=C("l") == C("al"),
            recent=(C("lastview") >= C("start")).fill_null(False),
            age=T - C("end"),
        ).drop("u", "al", "start", "l", "lastview", "lastfav", "end")

    x = join(
        enrich(features),
        ctx.select(
            "q",
            "m",
            "r",
            "u",
            "a",
            "prior",
            "market",
            "session",
            "after",
            "al",
            anchor_age=T - C("ta"),
        ),
        "q",
    )
    m = (
        h.unique()
        .drop("m", "r", "l")
        .join(a.select("i", "m", "r"), on="i")
        .join(ctx.select("q", "u", "m", "r", "a"), on=["u", "m", "r"])
    )
    x = join(
        x,
        m.group_by("q").agg(
            breadth=C("i").filter(C("t") >= T - D).n_unique(),
            favs=C("i").filter(C("e") == 1).n_unique(),
            mv=(C("e") == 0).sum(),
        ),
        "q",
    )
    x = join(x, h.unique().group_by("u").agg(total=(C("e") == 0).sum()), "u")
    x = join(x,b,"i")
    s = [C(k) for k in "CDBV"]
    w = C("v1").log1p()
    x = x.with_columns(
        head=pl.sum_horizontal([(k <= 10).fill_null(False).cast(pl.Int8) for k in s]),
        votes=pl.sum_horizontal([k.is_not_null().cast(pl.Int8) for k in s[:3]]),
        fresh=C("age").log1p(),
        lp=C("prior").log1p(),
        lm=C("market").log1p(),
        share=C("mv") / C("total"),
        per=C("v1") / C("v24"),
        trend=w - ((C("v7") - C("v1")) / 6).log1p(),
        fraction=C("views6") / C("v1"),
        lastF=T - C("lf"),
        lastC=T - C("lc"),
        lifetime=(T - C("first")) / D,
        conv=(C("wins") + 20 * C("pr")) / (C("support") + 20),
        localconv=(C("wins") + 20 * C("lpr")) / (C("support") + 20),
    ).with_columns(dev=C("conv") - C("pr"))
    del b, a
    v = (
        m.filter((C("e") == 0) & (C("i") != C("a")))
        .group_by("q", "i")
        .agg(t=C("t").max())
        .sort("q", "t", "i", descending=[False, True, False])
        .group_by("q")
        .agg(C("i").head(6).alias("hs"), C("t").head(6))
    )
    hist = edges if edges is not None else market_edges
    x = x.join(v, on="q", how="left", maintain_order="left")

    def mat(k):
        return x.select(
            [
                C(k).list.get(j, null_on_oob=True).fill_null(-2147483648).alias(str(j))
                for j in range(6)
            ]
        ).to_numpy()

    hs = mat("hs")
    ts = mat("t")
    ix = np.argsort(hs == x["i"].to_numpy()[:, None], kind="stable")[:, :5]
    ids = np.take_along_axis(hs, ix, 1)
    age = t - np.take_along_axis(ts, ix, 1)
    r = np.column_stack([x.select("u", "i", "a").to_numpy(), ids])
    need = pl.DataFrame({"i": np.unique(r[:, 1:])})
    h = (
        hist.filter((C("t") < t) & (C("t") >= t - 8 * D))
        .select("i", "u", "t", "e")
        .join(need.lazy(), on="i", how="semi")
        .collect()
        .sort("i", "u")
    )
    a = calculate(t, h.to_numpy(), r)
    c, da, di, g, s, f, l = a[:, 12:].T
    sim = a[:, 1:6]
    prob = a[:, 7:12]
    w = np.exp2(-age / D) * np.isfinite(sim)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = pl.DataFrame(
            dict(
                common=c,
                da=da,
                di=di,
                cosine=a[:, 0],
                decay=np.nansum(w * sim, 1) / w.sum(1),
                length=(ids != -2147483648).sum(1),
            )
        )
    x = x.hstack(z.select("common", "da", "di", "cosine", "decay", "length"))
    x = x.select("q", "i", pl.col(W).cast(pl.Float32)).with_columns(
        C("seen").cast(pl.Boolean), C("rank").cast(pl.UInt32)
    )
    check(x.select(K).equals(features.select(K)))
    built = now()
    return x, dict(
        day=d,
        n=len(q),
        rows=len(x),
        cold=cold - start,
        features=built - cold,
        rss=resource.getrusage(0).ru_maxrss,
    )


