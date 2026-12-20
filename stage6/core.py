import json, hashlib, os, time, sys
from pathlib import Path
import numpy as np
import polars as pl

C = pl.col
T = [-4, -8, -7, -15]
D = 86400
days = list(range(-16, -3))


def check(ok, msg="contract"):
    if not ok:
        raise ValueError(msg)


def day(d):
    check(d in days, "forbidden cutoff")
    return d


def sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as s:
        for b in iter(lambda: s.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def key(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def read(f):
    return json.loads(Path(f).read_text())


def save(f, x):
    f = Path(f)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(x, sort_keys=True, indent=1, default=str))
    tmp.replace(f)


blocks = dict(
    B="rank seen fav views view_age fav_age v1 local F P C D B V sC sD sB sV votes head",
    AGE="fresh",
    Q1="pct gap med",
    U1="recent rv rs back",
    U2="firstV span interval returns vf tie missing",
    U3="lp lm session after anchor_age breadth share favs",
    I1="views6 v6 v24 v168 v7 f24 f168 c24 c168 per",
    I2="trend fraction lastF lastC lifetime",
    I3="conv support dev",
    L1="pref near modal diff",
    L2="mp mlp rel localconv",
    S4="best worst spread h3 h30 rrf",
    S5="personal protected share10 free shift",
    Q2=" ".join(
        k + s
        for s in ["sC", "sD", "sB", "sV", "fresh"]
        for k in ["pct", "gap", "known"]
    ),
    N1="N500 sN500 hasN",
    N2="G0 sG0 hasG",
    G1="common da di cosine",
    G2="vc src rate",
    G3="fc vfwd",
    G4="jac penalty logvc",
    H1="mx top3 links",
    H2="decay length",
    H3="maxct avgct",
    QA="zv",
    IA="conv5",
    IB="conv100",
)


def cols(mask):
    return [c for k in blocks if k in mask for c in blocks[k].split()]


ideal = np.r_[0, np.cumsum(1 / np.log2(np.arange(2, 12)))]


def evaluate(x, q, score):
    check(np.isfinite(np.asarray(score)).all(), "score")
    z = (
        x.select("q", "i", "rank", "label", "seen")
        .with_columns(score=pl.Series(score))
        .sort(["q", "score", "rank", "i"], descending=[False, True, False, False])
        .with_columns(pos=C("i").cum_count().over("q"))
    )
    h = z.filter(C("label") == 1).with_columns(
        g=pl.when(C("pos") <= 10).then(1 / (1 + C("pos")).log(2)).otherwise(0)
    )
    a = (
        q.join(
            h.group_by("q").agg(
                hits=pl.len(),
                raw100=(C("rank") <= 100).sum(),
                reduced100=(C("pos") <= 100).sum(),
                first=C("pos").min(),
                dcg=C("g").sum(),
                old=C("g").filter(C("seen")).sum(),
                top=C("i").filter(C("pos") <= 10),
            ),
            on="q",
            how="left",
        )
        .sort("q")
        .with_columns(
            pl.col("hits", "dcg", "old", "first").fill_null(0), C("top").fill_null([])
        )
    )
    den = ideal[a["nrel"].clip(0, 10).to_numpy()]
    return a.with_columns(
        ndcg=C("dcg") / pl.Series(den),
        seen_gain=C("old") / pl.Series(den),
        oracle=pl.Series(ideal[a["hits"].clip(0, 10).to_numpy()] / den),
        recall=C("hits") / C("nrel"),
        raw100=C("raw100").fill_null(0) / C("nrel"),
        reduced100=C("reduced100").fill_null(0) / C("nrel"),
    )
