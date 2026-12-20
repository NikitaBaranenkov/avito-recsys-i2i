from common import *
import csv,io,re,zipfile
from collections import Counter

def parse(buf,requests,market,sizes,bans):
    check(buf.startswith(b'request_id,item_ids\n') and buf.endswith(b'\n') and b'\r' not in buf)
    rows=csv.reader(io.StringIO(buf.decode('utf8')),strict=True)
    check(next(rows)==['request_id','item_ids'])
    result=[]
    for rid,u,a in requests:
        row=next(rows,None)
        check(row and len(row)==2 and row[0]==rid,'request order')
        s=row[1]
        check(not s or re.fullmatch(r'-?[0-9]+(?: -?[0-9]+)*',s))
        ids=list(map(int,s.split()))
        m=market[a]
        deny=bans.get((u,m),set())|{a}
        check(len(set(ids))==len(ids)==min(10,sizes[m]-len(deny)),'length or duplicate')
        check(all(i not in deny and market.get(i)==m for i in ids),'ineligible')
        result.append(ids)
    check(next(rows,None) is None)
    return result

def negative():
    def test(s):
        return parse(s.encode(),[('01',4,7),('02',5,8)],{7:1,-1:1,0:1,9:1,8:2},{1:4,2:1},{(4,1):{9}})
    h='request_id,item_ids\n'
    ok=h+'01,-1 0\n02,\n'
    check(test(ok)==[[-1,0],[]])
    for bad in [ok[1:],ok[:-4],ok.replace('01','03')]+[ok.replace('-1 0',x) for x in ['0 0','8 0','7 0','9 0','0','61 0','0  -1','-1.0 0']]:
        try:test(bad)
        except ValueError:continue
        raise ValueError('validator failed')

def validate(path):
    req=pl.read_parquet(raw('requests')).select('request_id','user_id','anchor_item_id')
    check(req['request_id'].n_unique()==len(req)==31038)
    buf=path.read_bytes()
    check(len(buf)<=5000000,'Stepik size')
    cat=pl.read_parquet(raw('catalog'),columns=['item_id','microcat_id','region_id']).drop_nulls()
    keys=['microcat_id','region_id']
    markets=cat.group_by(keys).len().with_row_index('market')
    sizes=dict(markets.select('market','len').iter_rows())
    users=req.select('user_id').unique()
    prior=pl.scan_parquet(raw('history')).filter((C('event_type')=='first_text_message')&(C('event_time_offset_us')<0)).select(
        'user_id','item_id').join(users.lazy(),on='user_id',how='semi').unique().collect()
    targets=set(req['anchor_item_id'])|set(prior['item_id'])
    for row in list(csv.reader(io.StringIO(buf.decode())))[1:]:targets.update(map(int,row[1].split()))
    lut=cat.join(pl.DataFrame({'item_id':list(targets)},schema={'item_id':pl.Int32}),on='item_id',how='semi').join(markets,on=keys)
    market=dict(lut.select('item_id','market').iter_rows())
    bans={}
    for u,i in prior.iter_rows():
        if i in market:bans.setdefault((u,market[i]),set()).add(i)
    return parse(buf,req.iter_rows(),market,sizes,bans)

def recover(name):
    from score import token
    h=token(name)
    check(read(weights/f'{name}.control.json')==dict(token=h,ok=True))
    rows={}
    for k in read(weights/'buckets0.json'):
        p=weights/f'{name}_{k}.json'
        check(ready(p,h))
        values=read(p)
        check(rows.keys().isdisjoint(values))
        rows.update(values)
    check(len(rows)==31038)
    return [rows[str(j)] for j in range(len(rows))]

def publish(name,verify_only=False):
    folder=export/name
    folder.mkdir(exist_ok=True)
    dest=folder/'answer.csv'
    keys=pl.read_parquet(raw('requests'))['request_id'].to_list()
    rows=recover(name)
    if not verify_only:
        def write(path):
            with path.open('w',newline='',encoding='utf8') as f:
                w=csv.writer(f,lineterminator='\n')
                w.writerow(['request_id','item_ids'])
                w.writerows((k,' '.join(map(str,v))) for k,v in zip(keys,rows))
        commit(dest,write)
    actual=validate(dest)
    check(actual==rows)
    again=cache/f'rebuilt_{name}.csv'
    pl.DataFrame(dict(request_id=keys,item_ids=[' '.join(map(str,v)) for v in recover(name)])).write_csv(again,quote_style='necessary')
    if any(not x for x in rows):
        # Polars quotes empty strings. Emit null as an empty CSV field instead.
        pl.DataFrame(dict(request_id=keys,item_ids=[' '.join(map(str,v)) or None for v in rows])).write_csv(again)
    check(sha(again)==sha(dest))
    alias=export/('answer_'+name.replace('_','')+'.csv')
    if not verify_only:shutil.copyfile(dest,alias)
    check(sha(alias)==sha(dest))
    return dict(sha256=sha(dest),bytes=dest.stat().st_size,rows=len(rows),lengths=dict(Counter(map(len,rows))),
        distinct_items=len({i for v in rows for i in v}),short_reason='catalog minus anchor and previous contacts',path=str(dest))

def report(names,verify_only=False):
    data={}
    errors={}
    for n in names:
        try:data[n]=publish(n,verify_only)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            errors[n]=repr(exc)
    diff=None
    files=[export/n/'answer.csv' for n in data]+[export/('answer_'+n.replace('_','')+'.csv') for n in data]
    if len(data)==2:
        diff=sum(a!=b for a,b in zip(recover('J_A'),recover('TRIPLE')))
        check(diff>0)
        dest=export/'submission_pair.zip'
        def archive(p):
            with zipfile.ZipFile(p,'w',zipfile.ZIP_DEFLATED) as z:
                for n in data:z.write(export/n/'answer.csv',n+'/answer.csv')
        if not verify_only:commit(dest,archive)
        with zipfile.ZipFile(dest) as z:
            check(sorted(z.namelist())==['J_A/answer.csv','TRIPLE/answer.csv'])
            for n in data:check(sha(Path(z.extract(n+'/answer.csv',cache)))==data[n]['sha256'])
        files.append(dest)
    if os.getenv('REPLAY6') and (weights/'expected.json').exists():
        check(read(weights/'expected.json')=={n:r['sha256'] for n,r in data.items()},'frozen replay mismatch')
    status='BOTH_READY' if len(data)==2 else 'JA_ONLY' if 'J_A' in data else 'TRIPLE_ONLY' if data else 'BLOCKED'
    save(export/'validation.json',dict(status=status,files=data,different=diff,errors=errors,
        holdout='HOLDOUT_DEFERRED',elapsed_min=(time.time()-float(os.environ['START6']))/60))
    (export/'READY.md').write_text(status+'\n\nОсновной J_A/answer.csv. Альтернатива TRIPLE/answer.csv.\nПроверены на Kaggle только перечисленные файлы. Скачивание и отправка не подтверждены.\n'+json.dumps(data,indent=2))
    (export/'SHA256SUMS').write_text(''.join(sha(p)+'  '+str(p.relative_to(export))+'\n' for p in files))
    print(status,data,errors,flush=True)
    check(len(data)==len(names) and len(data)>0)
