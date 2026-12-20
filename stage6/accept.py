from score import *
import reference,zipfile

def tests():
    for n in [0,1,3,12,100]:
        s=list(range(-1,n-1))
        for w in [[],s,s[::-1]+[999],list(range(500,800)),list(range(50))]:
            for v in [np.ones(n),np.arange(n),np.arange(n)%3]:
                b=-np.arange(len(w))
                ans=rank(s,w,v,v,v[::-1],b)
                check({k:ans[k] for k in branches}==reference.rank(s,w,v,v[::-1],v,b))
    k=pl.DataFrame(dict(q=[0,0],i=[-1,0],rank=[1,2]))
    v=k.with_columns(score=pl.Series([7,9]))
    check(align(k,v.reverse()).tolist()==[7,9])
    for bad in [v.head(1),pl.concat([v.head(1)]*2)]:
        try:align(k,bad)
        except Exception:continue
        raise ValueError('key test')
    from verify import negative
    negative()

def prior():
    source=Path(read(weights/'paths.json')['recovery'])
    z=zipfile.ZipFile(source) if source.is_file() else None
    def get(n):return z.read(n) if z else (source/n).read_bytes()
    manifest=json.loads(get('manifest.json'))
    files=['final/selection.json','F.cbm','Q.cbm','RA1P_-4.pt','B2_-4.cbm','F-4.json','Q-4.json','B2_-4.json']
    for d in main:
        files.extend([f'{k}{d}{ext}' for k,ext in [('keys','.parquet'),('truth','.parquet'),('B2_','.parquet'),
            ('F','.npy'),('Q','.npy'),('RA1P_','.npy'),('RA1P_','.json'),('B2_','.2400.npy')]])
    for n in files:
        p=audit/Path(n).name
        p.write_bytes(get(n))
        check(sha(p)==manifest[n],n)
    sel=read(audit/'selection.json')
    check(sel['leader']=='J_A' and sel['menu']['J_A']==['MRA1P','B2'])
    for k in ['TRIPLE','MRA1P']:check(sel['menu'][k]==recipe[k])
    for k in ['F','Q','B2']:
        spec=read(audit/(k+('_' if k=='B2' else '')+'-4.json'))
        spec=spec.get('spec',spec)
        check(spec['names']==models[k]['features'] and spec['params']==models[k]['params'],k)
    ra=read(audit/'RA1P_-4.json')
    check(all(ra[k]==models['RA1P'][k] for k in ['features','arch','seed','peak_lr']))
    check([read(audit/f'RA1P_{d}.json')['epochs'] for d in main]==[8,10,8,10])
    check(W==models['F']['features'] and W[:55]+wide.deep==models['B2']['features'])

def oof():
    totals={k:[] for k in ['J_A','TRIPLE','MRA1P','B2']}
    discount=1/np.log2(np.arange(2,12))
    for d in main:
        def frame(k):return pl.read_parquet(audit/f'{k}{d}.parquet')
        a,b=frame('keys'),frame('B2_')
        valid(a);valid(b)
        check(a.select(K).equals(real(d,base(d)).select(K)))
        s,w=index(a),index(b)
        truth=dict(frame('truth').group_by('q').agg('i').iter_rows())
        f,q,r,h=[np.load(audit/f'{k}{d}{ext}.npy') for k,ext in [('F',''),('Q',''),('RA1P_',''),('B2_','.2400')]]
        check(len(f)==len(q)==len(r)==len(a) and len(h)==len(b))
        sample={}
        for j,n in enumerate(reg(d)['nrel']):
            u,l=s(j)
            v,g=w(j)
            ans=rank(u,v,f[l],r[l],q[l],h[g])
            check(reference.rank(u,v,f[l],q[l],r[l],h[g])=={k:ans[k] for k in branches})
            y=set(truth[j])
            check(len(y)==n)
            for k in totals:totals[k].append(sum(discount[i] for i,x in enumerate(ans[k][:10]) if x in y)/ideal[min(n,10)])
            if d==-4:sample[str(j)]={k:ans[k][:10] for k in branches}
        if d==-4:save(audit/'top.json',sample)
    report={k:float(np.mean(v)) for k,v in totals.items()}
    save(weights/'oof.json',dict(n=len(totals['J_A']),metrics=report))
    print(report)
    check(len(totals['J_A'])==27874 and all(abs(v-recipe['main_ref'][k])<=1e-7 for k,v in report.items()),'OOF mismatch')

def smoke():
    import prepare
    d=-4
    prepare.generate(d,300)
    mat=cache/'raw-4.parquet'
    commit(cache/'control.parquet',lambda p:shutil.copyfile(mat,p))
    z=pl.read_parquet(mat)
    m=wide.metadata(d)
    ids=sorted(set(sorted(z['q'].unique(),key=lambda i:(m[i][7],i))[:32]+sorted(z['q'].unique(),key=lambda i:(-m[i][7],i))[:32]))
    z=z.filter(C('q').is_in(ids))
    q=wide.past(d).filter(C('q').is_in(ids))
    x=wide.project(d,q,z).with_columns(q=z['qid'])
    ref=real(d,base(d,True)).filter(C('q').is_in(z['qid'].unique().to_list()))
    prepare.verify(wide.at(x,100),ref,W,out/'sample.json')
    expected=read(audit/'top.json')
    got=assemble(x,{str(j):[] for j in z['qid'].unique()},list(branches),True)
    diff={k:[i for i,row in got[k].items() if row!=expected[i][k]] for k in branches}
    commit(weights/'smoke.json',lambda p:p.write_text(json.dumps(dict(n=len(ids),differences=diff))))
    check(not any(diff.values()),'old weight replay mismatch')
