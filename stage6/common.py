from core import *
from reuse import W, B, opposite, digest, blend
import shutil, resource

src = Path(os.environ["INPUT5"])
out = Path("results")
cache = Path("cache")
K = ["q", "i", "rank"]
main = sorted(T)


def load(d, n, columns=None):
    return pl.read_parquet(src / f"{n}{day(d)}.parquet", columns=columns)


def reg(d):
    return load(d, "decode").sort("qid")


def ids(d):
    return np.load(src / f"ids{day(d)}.npy")


def base(d, features=False):
    x = load(
        d,
        "x",
        K
        + ["label", "seen"]
        + ([k for k in W[:-6] if k not in K + ["seen"]] if features else []),
    )
    if features:
        g = load(d, "graph", K[:2] + W[-6:])
        check(g.select(K[:2]).equals(x.select(K[:2])))
        x = x.hstack(g.select(W[-6:]))
    return x


def real(d, x):
    return x.with_columns(i=pl.Series(ids(d)[x["i"].to_numpy()]))


def valid(x):
    check(
        x["q"].is_sorted()
        and x.n_unique(K[:2]) == len(x)
        and (x["rank"] == x.select(C("i").cum_count().over("q")).to_series()).all()
    )



root=Path('/tmp/stage6')
export=Path('/kaggle/working/final')
weights=export/'replay'
audit=Path('/tmp/s6audit')
recipe=read('recipe.json')
models=recipe['models']
def raw(name):
    return Path(read(weights/'paths.json')[name])

def commit(path,write,token=''):
    tmp=path.with_name(path.name+'.part')
    write(tmp)
    h=sha(tmp)
    tmp.replace(path)
    save(str(path)+'.ok',dict(hash=h,token=token,build=os.environ['BUILD6']))
    return h

def ready(path,token=''):
    mark=Path(str(path)+'.ok')
    return path.is_file() and mark.is_file() and read(mark)==dict(hash=sha(path),token=token,build=os.environ['BUILD6'])

def frame(path,x):
    def write(p):
        x.write_parquet(p)
        check(pl.read_parquet(p).equals(x),str(path))
    commit(path,write)

def eligible(x):
    n=C('label').sum().over('q')
    return x.filter((n>0)&(n<pl.len().over('q')))
