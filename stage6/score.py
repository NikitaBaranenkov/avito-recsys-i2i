from common import *
import wide
from fit import tensors
from functools import lru_cache

branches={'J_A':['F','RA1P','B2'],'TRIPLE':['F','RA1P','Q']}
def normalized(v):
    v=np.asarray(v,dtype=np.float64)
    check(np.isfinite(v).all())
    if not len(v) or np.all(v==v[0]):return v*0
    return (v-v.mean())/v.std(ddof=0)

def order(ids,v):
    check(len(ids)==len(set(ids))==len(v) and np.isfinite(v).all())
    return [ids[j] for j in np.argsort(-np.asarray(v),kind='stable')]

def rank(s,w,f,a,q=None,b=None):
    check(len(s)<=100 and len(w)<=300 and len(f)==len(a)==len(s))
    z,r=normalized(f),normalized(a)
    m=order(s,.75*z+.25*r)
    result={'MRA1P':m}
    if q is not None:
        check(len(q)==len(s))
        result['TRIPLE']=order(s,.5*z+.25*normalized(q)+.25*r)
    if b is not None:
        v=order(w,b)
        shared=set(s)&set(w)
        donor=iter(i for i in m if i in shared)
        result.update(B2=v,J_A=[next(donor) if i in shared else i for i in v])
    return result

def align(keys,values):
    check(len(keys)==len(values) and keys.n_unique()==len(keys))
    if keys.equals(values.select(K)):return values['score'].to_numpy()
    x=keys.join(values,on=K,how='left',validate='1:1',maintain_order='left')
    check(x['score'].null_count()==0)
    return x['score'].to_numpy()

def modelpath(name,old=False):
    return (audit if old else weights)/(('RA1P_-4.pt' if old else 'RA1P.pt') if name=='RA1P' else ('B2_-4.cbm' if old and name=='B2' else name+'.cbm'))

@lru_cache(None)
def loadmodel(name,old):
    p=modelpath(name,old)
    if name=='RA1P':
        import neural
        net=neural.Net('A1P').cuda()
        net.load_state_dict(neural.t.load(p,map_location='cuda',weights_only=True))
        return net.eval(),read(p.with_suffix('.json'))['scale']
    from catboost import CatBoostRanker
    model=CatBoostRanker().load_model(str(p))
    check(model.tree_count_==models[name]['params']['iterations'])
    return model

def predict(x,name,old=False):
    if not len(x):return np.empty(0)
    m=loadmodel(name,old)
    if name=='RA1P':
        import neural
        a,_=tensors(x.with_columns(group='q'),m[1])
        v=neural.predict(m[0],a)[a[2]].cpu().numpy()
    else:
        spec=models[name]
        mat=x.select(pl.col(spec['features']).cast(pl.Float32)).to_numpy(order='fortran')
        check(not np.isinf(mat).any())
        v=m.predict(mat,ntree_end=spec['ntree_end'],thread_count=2)
    check(np.isfinite(v).all())
    keys=x.select(K)
    return align(keys,keys.with_columns(score=pl.Series(v)))

def index(x):
    q=x['q'].to_numpy()
    check(x['q'].is_sorted())
    i=x['i'].to_list()
    def get(j):
        l,h=np.searchsorted(q,[j,j+1])
        return i[l:h],slice(l,h)
    return get

def assemble(x,fill,names,old=False):
    small=wide.at(x,100)
    large=wide.at(x,300)
    s,w=index(small),index(large)
    scores={n:predict(large if n=='B2' else small,n,old) for n in set(sum([branches[k] for k in names],[]))}
    answer={k:{} for k in names}
    for j,tail in fill.items():
        u,l=s(int(j))
        v,h=w(int(j))
        orders=rank(u,v,scores['F'][l],scores['RA1P'][l],
            scores['Q'][l] if 'Q' in scores else None,scores['B2'][h] if 'B2' in scores else None)
        for name in names:
            answer[name][j]=list(dict.fromkeys(orders[name][:10]+tail))[:10]
    return answer

def token(name):
    return key([sha(modelpath(n)) for n in branches[name]]+[sha(weights/'RA1P.json'),name])

def score(names,repeat=False,stream=False):
    from live import blocks
    def stored():
        while stream and not (weights/'buckets0.json').exists() and not (cache/'producer.done').exists():time.sleep(2)
        for k in read(weights/'buckets0.json'):
            p=cache/f'live0_{k}.parquet'
            while stream and not Path(str(p)+'.ok').exists() and not (cache/'producer.done').exists():time.sleep(2)
            check(ready(p) and ready(p.with_suffix('.json')))
            yield k,pl.read_parquet(p),read(p.with_suffix('.json'))
    tokens={n:token(n) for n in names}
    for k,x,fill in blocks(0,True) if repeat else stored():
        paths={n:weights/f'{n}_{k}.json' for n in names}
        todo=[n for n in names if repeat or os.getenv('REPLAY6') or not ready(paths[n],tokens[n])]
        if not todo:continue
        for n,rows in assemble(x,fill,todo).items():
            if repeat:check(ready(paths[n],tokens[n]) and read(paths[n])==rows,'control replay '+n)
            else:commit(paths[n],lambda p:p.write_text(json.dumps(rows)),tokens[n])
        print('scored',k,todo,len(fill),flush=True)
    if repeat:
        for n in names:save(weights/f'{n}.control.json',dict(token=tokens[n],ok=True))
