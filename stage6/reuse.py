from core import *
W=['rank', 'seen', 'fav', 'views', 'view_age', 'fav_age', 'v1', 'local', 'F', 'P', 'C', 'D', 'B', 'V', 'sC', 'sD', 'sB', 'sV', 'votes', 'head', 'fresh', 'lp', 'lm', 'session', 'after', 'anchor_age', 'breadth', 'share', 'favs', 'views6', 'v6', 'v24', 'v168', 'v7', 'f24', 'f168', 'c24', 'c168', 'per', 'trend', 'fraction', 'lastF', 'lastC', 'lifetime', 'conv', 'support', 'dev', 'mp', 'mlp', 'rel', 'localconv', 'common', 'da', 'di', 'cosine', 'decay', 'length']
B=['opp_conv_gap', 'opp_fresh_gap', 'opp_cos_gap', 'opp_size', 'opp_empty', 'new_personal_pressure']
def digest(z):
    h = hashlib.sha256(str((z.schema, z.height)).encode())
    for s in z:
        check(not s.null_count())
        v = s.to_numpy()
        h.update(v.astype(v.dtype.newbyteorder("<")).tobytes())
    return h.hexdigest()

def opposite(x):
    check(
        not x["seen"].null_count()
        and x["fav"].is_in([0.0, 1.0]).all()
        and not x["fav"].null_count()
    )
    p = C("seen") | C("fav").cast(pl.Boolean)
    v = [
        C("conv").cast(pl.Float64),
        -C("fresh").cast(pl.Float64),
        C("cosine").cast(pl.Float64),
    ]
    top = x.filter(C("rank") <= 10).with_columns(personal=p)
    mx = (
        top.group_by("q", "personal")
        .agg(
            pl.len().alias("size"),
            *[s.filter(s.is_finite()).max().alias(k) for s, k in zip(v, B)],
        )
        .with_columns(personal=~C("personal"))
    )
    z = (
        x.with_columns(personal=p)
        .join(
            mx, on=["q", "personal"], how="left", validate="m:1", maintain_order="left"
        )
        .join(
            top.group_by("q").agg(a=C("personal").mean()),
            on="q",
            how="left",
            validate="m:1",
            maintain_order="left",
        )
    )
    return z.select(
        *[(s - C(k)).fill_null(float("nan")).alias(k) for s, k in zip(v, B)],
        opp_size=C("size").fill_null(0),
        opp_empty=C("size").is_null(),
        new_personal_pressure=C("a") * (~p),
    )
def blend(x, a, b, z):
    def norm(v):
        y = pl.DataFrame({"q": x["q"], "v": v})
        c = C("v")
        return y.select(
            (
                ((c - c.mean().over("q")) / c.std(ddof=0).over("q")).fill_nan(0)
                if z
                else c.rank().over("q")
            ).alias("v")
        )["v"].to_numpy()

    return 0.5 * (norm(a) + norm(b))
def combine(f,n,src,K=100,protect=True):
    keep=f[:min(K,max(20,n))] if protect else []
    ban=set(keep)
    scores={}
    for x in [f[len(keep):K]]+[[i for i in z[:K] if i not in ban] for z in src]:
        for j,i in enumerate(x,1):scores[i]=scores.get(i,0.)+1/(60+j)
    return keep+sorted(scores,key=lambda i:(-scores[i],i))[:K-len(keep)]
