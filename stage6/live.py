from common import *
import wide, projection, gc
MR=['m','r']
G=['u',*MR]
UI=['u','i']
t=C('t')

def history():
    dest=root/'hist'
    if (dest/'done').exists():return
    if dest.exists():shutil.rmtree(dest)
    h=pl.scan_parquet(raw('history')).select(u='user_id',i='item_id',m='microcat_id',r='region_id',l='location_id',
        t='event_time_offset_us',e=C('event_type').replace_strict({'view':0,'favorite':1,'first_text_message':2},return_dtype=pl.Int8))
    check(h.select(((t%1000000==0)&(t<0)).all()).collect().item())
    h.with_columns((t//1000000).cast(pl.Int32),b=C('i').hash(193)%32).sink_parquet(
        partition(dest,key='b',include_key=False),mkdir=True,maintain_order=True)
    (dest/'done').touch()

def snapshot(d):
    check(d in [-3,0])
    path=root/str(d)
    T=d*D
    (path/'items').mkdir(parents=True,exist_ok=True)
    if ready(path/'q.parquet'):return
    history()
    for b in range(32):
        z=pl.read_parquet(root/f'hist/b={b}/*.parquet',hive_partitioning=False).filter(t<T)
        v=z.filter(C('e')==0)
        item=z.group_by('i').agg([C(k).get(t.arg_max()) for k in 'mrl']+
            [t.max().alias('end')]+[((C('e')==0)&(t>=T-w*D)).sum().alias(f'v{w}') for w in [1,7]])
        item.write_parquet(path/f'items/{b}.parquet')
        a = z.group_by("i").agg(
            first=C("t").min(),
            lf=C("t").filter(C("e") == 1).max(),
            lc=C("t").filter(C("e") == 2).max(),
            end=C("t").max(),
            **{
                k + str(w): C("u")
                .filter((C("e") == e) & (C("t") >= T - w * 3600))
                .n_unique()
                for e, k in enumerate("vfc")
                for w in [24, 168]
            },
            v6=C("u").filter((C("e") == 0) & (C("t") >= T - 21600)).n_unique(),
            views6=((C("e") == 0) & (C("t") >= T - 21600)).sum(),
        )
        assert a["end"].max() < T
        obs = (
            v.filter(C("t").is_between(T - 8 * D, T - D, closed="left"))
            .group_by("u", "i")
            .agg(t=C("t").min())
            .join(
                z.filter(C("e") == 2).group_by("u", "i").agg(ct=C("t").min()),
                on=["u", "i"],
                how="left",
            )
            .filter(C("ct").is_null() | (C("ct") > C("t")))
            .group_by("i")
            .agg(support=pl.len(), wins=(C("ct") <= C("t") + D).sum())
        )
        a.join(obs, on="i", how="left").write_parquet(root / f"pop{d}_{b}.parquet")
    h=pl.scan_parquet(root/'hist/b=*/*.parquet',hive_partitioning=False)
    past=h.filter(t<T)
    contacts=past.filter(C('e')==2).select(UI).unique().collect()
    contacts.write_parquet(path/'contacts.parquet')
    a=pl.read_parquet(path/'items/*.parquet')
    if d==0:
        a=pl.read_parquet(raw('catalog')).select(i='item_id',m='microcat_id',r='region_id',l='location_id').join(
            a.select('i','end','v1','v7'),on='i',how='left',validate='1:1').with_columns(
            C('end').fill_null(-28*D-1),pl.col('v1','v7').fill_null(0))
        a.write_parquet(path/'active.parquet')
        r=pl.read_parquet(raw('requests'))
        check((r['anchor_view_offset_us']%1000000==0).all())
        q=r.select(u='user_id',a='anchor_item_id',ta=(C('anchor_view_offset_us')//1000000).cast(pl.Int32)).with_row_index('q')
        q=q.join(a.select(a='i',m='m',r='r'),on='a',maintain_order='left').drop_nulls()
        check(len(q)==len(r))
    else:
        lookup=a.drop_nulls('r').select('i',*MR)
        q=past.filter(t>=T-21600,C('e')==0).select('u','i','t').collect().join(lookup,on='i')
        q=q.filter(t==t.max().over(G)).group_by(G).agg(a=C('i').max(),ta=t.max()).sort(G).with_row_index('q')
        y=h.filter(t>=T,t<T+D,C('e')==2).select(UI).unique().collect().join(contacts,on=UI,how='anti').join(
            lookup,on='i').join(q,on=G).filter(C('i')!=C('a')).select('q','i').sort('q','i')
        y.write_parquet(path/'y.parquet')
        q=q.join(y,on='q',how='semi').sort('q')
    past.join(q.lazy().select('u').unique(),on='u',how='semi').sink_parquet(path/'users.parquet')

    q=q.with_columns(bucket=(pl.struct(MR).hash(193)%48).cast(pl.Int32))
    index=a.select('i',*MR).join(q.select(*MR,'bucket').unique(),on=MR).select('i','bucket')
    dest=path/'events'
    if dest.exists():shutil.rmtree(dest)
    past.select('i','u','t','e').join(index.lazy(),on='i').sink_parquet(partition(dest,key='bucket',include_key=False),mkdir=True)
    frame(path/'q.parquet',q)

def pack(a,ev,q,contacts):
    a=a.sort([*MR,'v1','v7','end','i'],descending=[False,False,True,True,True,False]).with_columns(
        j=C('i').cum_count().over(MR)-1).with_columns(g=(C('j')==0).cum_sum())
    idx=a.select('i','j',*MR)
    e=ev.join(a.select('i','j','g'),on='i').sort(['g','u','t','j','e'],descending=[False,False,True,False,False])
    def spans(x):
        g=x['g'].to_numpy()
        cuts=np.r_[0,np.flatnonzero(np.diff(g))+1,len(g)]
        return {g[l]:(int(l),int(r)) for l,r in zip(cuts,cuts[1:])}
    eg=spans(e)
    keys=a.select(MR)
    maps={keys.row(l):(l,r,*eg.get(g,(0,0))) for g,(l,r) in spans(a).items()}
    items=np.ascontiguousarray(a.select('i',C('l').fill_null(-1),'end','v1','v7').to_numpy(),np.int32)
    events=np.ascontiguousarray(e.select('u','j','t','e').to_numpy(),np.int32)
    prior=contacts.join(idx,on='i').join(q,on=G).select('q','i')
    bans=pl.concat([q.select('q',i='a'),prior]).unique()
    x=ev.join(q.select('u').unique(),on='u',how='semi').group_by(UI).agg(last=t.max(),fav=t.filter(C('e')==1).max())
    x=x.join(idx,on='i').join(q,on=G).join(bans,on=['q','i'],how='anti')
    def lists(z):return dict(z.group_by('q').agg('j').iter_rows())
    ban=lists(bans.join(idx,on='i'))
    f=lists(x.sort(['fav','last','i'],descending=True,nulls_last=True))
    nf=dict(x.drop_nulls('fav').group_by('q').len().iter_rows())
    hist={i:(j,v) for i,j,v in x.sort(['last','i'],descending=True).group_by('q').agg(C('j').head(79),C('last').head(79)).iter_rows()}
    meta={}
    for i,u,m,r,anc,ta,k,j in q.join(idx.select(a='i',j='j'),on='a').select('q','u','m','r','a','ta','bucket','j').iter_rows():
        l,end,*_=maps[m,r]
        meta[i]=(u,m,r,anc,ta,k,j,end-l,sorted(ban[i]),f.get(i,[]),nf.get(i,0),*hist.get(i,([],[])),[])
    check(len(meta)==len(q))
    return meta,(maps,items,events)

def blocks(d,repeat=False):
    path=root/str(d)
    q=pl.read_parquet(path/'q.parquet')
    a,b,contacts,_,_=projection.context(d)
    if d:y=pl.read_parquet(path/'y.parquet').with_columns(label=pl.lit(1))
    groups=q.group_by('bucket').len().sort(['len','bucket'],descending=[True,False])['bucket'].to_list()
    save(weights/f'buckets{d}.json',groups)
    order=q.select(*MR,'bucket').unique()
    a=a.join(order,on=MR,validate='m:1')
    plan=q.join(a.group_by(MR).len('market'),on=MR).group_by('bucket').agg(pl.len().alias('n'),C('market').max())
    save(weights/f'plan{d}.json',{str(k):dict(n=n,market=m) for k,n,m in plan.select('bucket','n','market').iter_rows()})
    initial=resource.getrusage(0).ru_maxrss
    count=0
    for num,k in enumerate(groups):
        if repeat and num not in (0,len(groups)-1):continue
        dest=cache/f'live{d}_{k}.parquet'
        if not repeat and ready(dest) and ready(dest.with_suffix('.json')):continue
        begin=time.time()
        part=q.filter(C('bucket')==k)
        sub=a.filter(C('bucket')==k).drop('bucket')
        projection.market_pair=(sub,b.join(sub.select('i'),on='i',how='semi'))
        ev=pl.read_parquet(path/f'events/bucket={k}/*.parquet',hive_partitioning=False)
        meta,p=pack(sub,ev,part,contacts)
        projection.market_edges=ev.lazy()
        del ev
        pieces=[]
        # All requests of a market share its four native indexes.
        block=int(os.getenv('BLOCK','1000'))
        raw_rows=wide.generate(d,part,meta,[100,300],pack=p)
        for batch in part.iter_slices(block):
            z=raw_rows.join(batch.select('q'),on='q',how='semi',maintain_order='left')
            if len(z):
                x=wide.project(d,batch,z)
                if d:x=x.join(y,on=['q','i'],how='left',maintain_order='left').with_columns(C('label').fill_null(0))
                pieces.append(x)
        if pieces:
            x=pl.concat(pieces).sort(['q','rank'])
        else:
            x=pl.DataFrame(schema={'q':pl.UInt32,'i':pl.Int32,**dict.fromkeys(W+wide.deep+['r100','r300'],pl.Float32)})
        fill={}
        for i,v in meta.items():
            l=p[0][v[1:3]][0]
            fill[str(i)]=[int(p[1][l+j,0]) for j in projection.pop(v,10)]
        if repeat:yield k,x,fill
        else:
            commit(dest.with_suffix('.json'),lambda f:f.write_text(json.dumps(fill)))
            frame(dest,x)
            delta=time.time()-begin
            save(cache/f'time{d}_{k}.json',dict(n=len(part),seconds=delta,market=max(v[7] for v in meta.values())))
            print('block',d,k,len(part),len(x),delta,flush=True)
        del pieces,p,x,sub,meta,raw_rows
        projection.market_edges=projection.market_pair=None
        gc.collect()
        count+=1
        if not repeat and count>=6 and resource.getrusage(0).ru_maxrss>initial+5*1024**2:
            # Restart after committed buckets only. A new process reloads the immutable context.
            sys.exit(75)

def partition(dest,key,include_key=False):
    dest.mkdir(parents=True,exist_ok=True)
    if hasattr(pl,'PartitionByKey'):
        return pl.PartitionByKey(dest,by=key,include_key=include_key)
    return pl.PartitionBy(dest,key=key,include_key=include_key)
