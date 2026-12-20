from common import *
import wide as w

def verify(a,b,fields,path):
    valid(a)
    errors={}
    if not a.select(K).equals(b.select(K)):
        for label,left,right in [('new',a,b),('missing',b,a)]:
            delta=left.select(K).join(right.select(K),on=K,how='anti')
            errors[label]=[len(delta),delta.head(6).rows()]
    else:
        for k in fields:
            old=b[k].to_numpy()
            new=a[k].to_numpy()
            exact=k in W[:14]+['votes','head','label','common','di','da','length']
            bad=np.flatnonzero(~np.isclose(new,old,rtol=0 if exact else 1e-6,
                                         atol=0 if exact else 1e-7,equal_nan=True))
            if len(bad):
                errors[k]=[len(bad),[(a.row(int(j),named=True)['q'],int(a['i'][int(j)]),
                                  float(old[j]),float(new[j])) for j in bad[:5]]]
    save(path,dict(rows=len(a),errors=errors))
    check(not errors,str(errors)[:1300])

def generate(d,width):
    r=reg(d)
    q=w.past(d).join(r.select('q'),on='q',how='semi').sort('q')
    check(len(q)==len(r))
    x=real(d,base(d,True))
    lookup={i:{s:[] for s in w.channels} for i in q['q']}
    ids_by_q=dict(r.select('qid','q').iter_rows())
    for s in w.channels:
        for j,item,rank,score in x.select('q','i',s,'s'+s).filter(C(s).is_finite()).sort('q',s).iter_rows():
            lookup[ids_by_q[j]][s].append((int(rank),item,score))
    audit=out/f'ties{d}.jsonl'
    audit.write_text('')
    raw=w.generate(d,q,w.metadata(d),[100,300],(lookup,audit))
    raw=raw.join(r.select('q','qid'),on='q',validate='m:1',maintain_order='left')
    verify(w.at(raw.drop('q').rename({'qid':'q'}),100),x,W[8:18],out/f'channels{d}.json')
    raw.write_parquet(cache/f'raw{d}.parquet')

def project(d,width,size):
    raw=pl.read_parquet(cache/f'raw{d}.parquet')
    check(f'r{width}' in raw.columns)
    raw=raw.filter(C('r100').is_not_null()|C(f'r{width}').is_not_null())
    r=reg(d)
    q=w.past(d).join(r.select('q'),on='q',how='semi').sort('q')
    x=real(d,base(d,True))
    y=real(d,load(d,'y'))
    stats={}
    for j,part in enumerate(q.iter_slices(size)):
        sub=raw.join(part.select('q'),on='q',how='semi',maintain_order='left')
        if not len(sub):continue
        z=w.project(d,part,sub).with_columns(q=sub['qid'])
        a=w.at(z,100)
        ref=x.join(r.join(part.select('q'),on='q',how='semi').select(q='qid'),on='q',how='semi',maintain_order='left')
        verify(a,ref,W,out/f'projection{d}_{j}.json')
        check(not np.isinf(z.select(pl.col(W+w.deep).cast(pl.Float32)).to_numpy()).any())
        for s in w.channels:
            check(not z.filter(C('rank_L_'+s).is_not_null()!=C('score_L_'+s).is_not_null()).height)
        check(np.isfinite(z.select('common','di','da').to_numpy()).all())
        z=z.join(y.with_columns(label=pl.lit(1)),on=K[:2],how='left',validate='1:1',maintain_order='left').with_columns(C('label').fill_null(0))
        for k in (100,width):
            b=w.at(z,k).select(K+W[1:55]+w.deep+['label'])
            valid(b)
            if k==100:
                check(b['label'].equals(ref['label']))
            check(b['rank'].max()<=k)
            dest=cache/f'{k}_{d}_{j}.parquet'
            b.write_parquet(dest)
            stats.setdefault(str(k),[]).append(dest.name)
        del z,sub,a,b
    for k,files in stats.items():
        scan=pl.scan_parquet([cache/f for f in files])
        counts=scan.group_by('q').agg(n=pl.len(),h=C('label').sum()).collect()
        eligible=counts.filter((C('h')>0)&(C('h')<C('n')))
        stats[k]=dict(files=files,rows=counts['n'].sum(),groups=len(eligible),train=eligible['n'].sum())
    check(stats['100']['rows']==len(x))
    save(out/f'matrix{d}.json',stats)
