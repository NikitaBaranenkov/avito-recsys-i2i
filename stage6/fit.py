from common import *
import wide

train_days=days+[-3]
def files(d,width):
    if d==-3:
        return [cache/f'live-3_{k}.parquet' for k in read(weights/'buckets-3.json')]
    return [cache/f'{width}_{d}.parquet']

def matrix(d,width):
    if d in days and width==100:
        x=base(d,True)
    elif d==-3:
        x=wide.at(pl.read_parquet(files(d,width)),width)
    else:
        x=pl.read_parquet(files(d,width)[0])
    valid(x)
    x=eligible(x)
    check(len(x)>0 and x['q'].max()<10**7)
    return x

def historical(d):
    import prepare
    dest=files(d,300)[0]
    if ready(dest):return
    if d==-4 and ready(cache/"control.parquet"):shutil.copyfile(cache/"control.parquet",cache/"raw-4.parquet")
    else:prepare.generate(d,300)
    prepare.project(d,300,int(os.getenv('HIST_BLOCK','3000')))
    spec=read(out/f'matrix{d}.json')
    paths=[cache/n for n in spec['300']['files']]
    x=pl.read_parquet(paths).sort('q','rank')
    frame(dest,eligible(x))
    for m in spec.values():
        for n in m['files']:(cache/n).unlink()
    (cache/f'raw{d}.parquet').unlink()

def manifest(width):
    rows={}
    for d in train_days:
        x=matrix(d,width)
        rows[str(d)]=dict(start=d*D,end=(d+1)*D,rows=len(x),groups=x['q'].n_unique())
    save(weights/f'train{width}.json',rows)

class Timer:
    def __init__(self):
        self.n=0
        self.last=time.time()
    def after_iteration(self,info):
        i=info.iteration
        if i in [100,300,600,1200] or (i>1200 and i%300==0):
            now=time.time()
            eta=(now-self.last)*(3000-i)/(i-self.n)
            self.last,self.n=now,i
            print('F trees',i,'remaining seconds',eta,flush=True)
            save(weights/'cpu.json',dict(i=i,finish=now+eta))
        return True

def fit(name):
    from catboost import CatBoostRanker,Pool
    spec=models[name]
    fields=spec['features']
    width=spec['width']
    counts=read(weights/f'train{width}.json')
    n=sum(v['rows'] for v in counts.values())
    a=np.empty((n,len(fields)),np.float32,order='F')
    y=np.empty(n,'f')
    g=np.empty(n,'int64')
    off=0
    for d in train_days:
        x=matrix(d,width)
        end=off+len(x)
        for j,k in enumerate(fields):a[off:end,j]=x[k].to_numpy()
        y[off:end]=x['label'].to_numpy()
        g[off:end]=x['q'].to_numpy().astype('int64')+(d+16)*10**7
        off=end
        del x
    check(off==n and (np.diff(g)>=0).all() and all(not np.isinf(v).any() for v in a.T))
    p=spec['params'].copy()
    p['thread_count']=int(os.environ['THREADS'])
    pool=Pool(a,label=y,group_id=g,feature_names=fields,thread_count=p['thread_count'])
    model=CatBoostRanker(**p)
    model.fit(pool,**({'callbacks':[Timer()]} if name=='F' else {}))
    check(model.tree_count_==p['iterations'])
    save(weights/f'{name}.json',dict(params=p,effective=model.get_all_params(),trees=spec['ntree_end']))
    commit(weights/f'{name}.cbm',lambda f:model.save_model(str(f)))

def tensors(x,stats=None):
    import neural as nn
    import torch as t
    n=x.group_by('group',maintain_order=True).len()['len'].to_numpy().astype(np.int64)
    a,f=nn.scale(x,n.cumsum()-n,stats)
    def gpu(v):return t.as_tensor(v,device='cuda')
    j=t.arange(100,device='cuda')
    mask=gpu(n)[:,None]>j
    ix=(gpu(n.cumsum()-n)[:,None]+j).masked_fill(~mask,0)
    y=None if stats is not None else gpu(x['label'].to_numpy().astype('f'))[ix]*mask
    return (gpu(a),ix,mask,y,None),f

def train_net():
    from neural import Net,loss,t,nn,math
    name='RA1P'
    seed,peak,arch,micro=193,0.0003,'A1P',128
    def part(d):
        df=matrix(d,100)
        return df.select(pl.col(W+['label']).cast(pl.Float32),group=C('q').cast(pl.Int64)+(d+16)*10**7)
    a,f=tensors(pl.concat([part(d) for d in train_days]))
    x,i,m,y,_=a
    net=Net(arch,seed).cuda()
    opt = t.optim.AdamW(
        [
            dict(
                params=[p for p in net.parameters() if (p.ndim == 2) == matrix],
                weight_decay=0.01 if matrix else 0.0,
            )
            for matrix in [True, False]
        ],
        lr=0.001,
    )
    amp = os.getenv("FP32") != "1"
    scaler = t.cuda.amp.GradScaler(enabled=amp)
    rng = np.random.default_rng(seed)
    steps = math.ceil(len(m) / 128)
    for epoch in range(1,10):
        net.train()
        skips=streak=0
        grads=[]
        batches=np.array_split(rng.permutation(len(m)),[128*k for k in range(1,steps)])
        for j, batch in enumerate(batches, 1):
            tick = time.time()
            p = epoch - 1 + j / steps
            for group in opt.param_groups:
                group["lr"] = peak * min(p, 1, max(0.1, math.sqrt(8 / p)))
            opt.zero_grad(set_to_none=True)
            for z in t.as_tensor(batch, device="cuda").split(micro):
                with t.autocast("cuda", enabled=amp):
                    s = net(x[i[z]], m[z])
                l = loss(s, m[z], y[z])
                scaler.scale(l.sum() / len(batch)).backward()
            scaler.unscale_(opt)
            grads.append(nn.utils.clip_grad_norm_(net.parameters(), 1.0).item())
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            skip = scaler.get_scale() < before
            skips += skip
            streak = streak + 1 if skip else 0
            check(streak < 3 and (amp or np.isfinite(grads[-1])), "AMP unstable")
        check(epoch==1 or skips<=steps*.01,'AMP unstable')
        print('RA1P',epoch,skips,flush=True)
    check(all(t.isfinite(p).all().item() for p in net.parameters()),'AMP unstable')
    save(weights/'RA1P.json',dict(scale=f,epochs=9,amp=amp))
    commit(weights/'RA1P.pt',lambda path:t.save(net.state_dict(),path),sha(weights/'RA1P.json'))
