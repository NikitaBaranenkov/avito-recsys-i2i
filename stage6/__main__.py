import os,sys,time,hashlib,subprocess as sp,json,shutil,threading,traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
import psutil
assert Path('/kaggle/input').is_dir(),'Kaggle only'
code=Path(__file__).resolve().parent
sys.path.insert(0,str(code))
from core import *
mode=sys.argv[1] if len(sys.argv)>1 else 'build'
check(mode in ['build','resume','verify','replay','prepare'])
start=float(os.getenv('START6',time.time()))
inputs=Path('/kaggle/input')
def locate(n,h=None):
    paths=[p for p in inputs.rglob(n) if p.is_file() and (h is None or sha(p)==h)]
    check(len(paths)==1,('attach exactly one',n,paths))
    return paths[0]
conf=read(code/'recipe.json')
check(sha(code/'recipe.json')=='d534f85a27466b17a4f6f20cf516b812f10f8495060ec0abcc11850b17d890ff')
sources=conf['sources']
build=key({p.name:sha(p) for p in code.iterdir() if p.suffix in ['.py','.cpp','.json']})
old=inputs if mode in ('verify','replay') else locate('input5.json',sources['stage5_input_manifest_sha256']).parent
os.environ.update(BUILD6=build,INPUT5=str(old))
if mode=='replay':os.environ['REPLAY6']='1'
os.chdir(code)
from common import *
for p in (root,cache,out,weights,audit):p.mkdir(exist_ok=True,parents=True)
clock=weights/'start.txt'
if clock.exists():start=min(start,float(clock.read_text()))
clock.write_text(str(start))
os.environ['START6']=str(start)
freeze=dict(build=build,recipe=sha('recipe.json'),train=days+[-3],test=0,holdout='HOLDOUT_DEFERRED',
            reason='protected -2, no authorization or independent weights within budget',sources=sources)
lock=weights/'freeze.json'
if lock.exists():check(read(lock)==freeze,'different code or inputs, use a clean VM')
save(lock,freeze)
for p in code.iterdir():
    if p.suffix in ['.py','.cpp','.json','.md','.txt']:
        dst=weights/'stage6'/p.name
        dst.parent.mkdir(exist_ok=True)
        if dst.resolve()!=p.resolve():shutil.copyfile(p,dst)
def cgroup(name,default):
    p=Path('/sys/fs/cgroup')/name
    return p.read_text().strip() if p.exists() else default
quota,period=cgroup('cpu.max',cgroup('cpu/cpu.cfs_quota_us','max')+' '+cgroup('cpu/cpu.cfs_period_us','100000')).split()
if quota=='-1':quota='max'
cpu=len(os.sched_getaffinity(0))
if quota!='max':cpu=min(cpu,max(1,int(quota)//int(period)))
limit=cgroup('memory.max',cgroup('memory/memory.limit_in_bytes','max'))
ram=min(psutil.virtual_memory().total,int(limit) if limit!='max' else 2**62)
def gpu():
    raw=sp.check_output(['nvidia-smi','--query-gpu=name,memory.used,memory.total','--format=csv,noheader,nounits'],text=True)
    return [(n,int(u),int(m)) for n,u,m in [r.split(',') for r in raw.splitlines()]]
check(len(gpu())==2 and all('T4' in n for n,*_ in gpu()),'need T4 x2')
save(weights/'versions.json',dict(python=sys.version,cpu=cpu,quota=quota,ram=ram,gpu=gpu(),
    packages={k:version(k) for k in ['polars','numpy','torch','catboost','psutil']}))
print(read(weights/'versions.json'),flush=True)
active={}
elapsed={}
mutex=threading.Lock()
def log(**data):
    data.update(minute=round((time.time()-start)/60,2))
    with mutex:
        print(data,flush=True)
        with (weights/'journal.jsonl').open('a') as f:print(json.dumps(data),file=f)

def memory():
    total=psutil.Process().memory_info().rss
    for child in psutil.Process().children(recursive=True):
        try:total+=child.memory_info().rss
        except psutil.Error:pass
    stat=dict(line.split() for line in cgroup('memory.stat','').splitlines())
    return max(total,int(stat.get('anon',0)))

def progress():
    stats=[read(p) for p in cache.glob('time0_*.json')]
    done=sum(r['n'] for r in stats)
    rates={}
    for tag in [True,False]:
        times=[r['seconds'] for r in stats if (r['market']>=100000)==tag]
        if times:rates['large' if tag else 'small']=np.percentile(times,[50,90]).round(2).tolist()
    counts={n:sum(len(read(p)) for p in weights.glob(n+'_*.json')) for n in ['J_A','TRIPLE']}
    hist=[s for k,s in list(elapsed.items()) if k.startswith('historical')]
    pending=sum(not (cache/f'300_{d}.parquet.ok').exists() for d in days)
    prep=pending*max(220,np.mean(hist) if hist else 250)
    def remain(n,minutes):
        if (weights/(n+'.cbm')).exists():return 0
        if n=='F' and (weights/'cpu.json').exists():return max(0,read(weights/'cpu.json')['finish']-time.time())
        return max(0,minutes*60+active.get('fit '+n,time.time())-time.time())
    flow=(31038-done)*sum(r['seconds'] for r in stats)/done if done else 1800
    warm=0 if (weights/'train100.json').exists() else 1200
    if stats:
        plan=read(weights/'plan0.json')
        observed={p.stem.split('_')[-1] for p in cache.glob('time0_*.json')}
        flow=0
        for k,row in plan.items():
            if k in observed:continue
            similar=[r for r in stats if (r['market']>=100000)==(row['market']>=100000)]
            rate=sum(v['seconds'] for v in similar)/sum(v['n'] for v in similar) if similar else .085
            flow+=row['n']*rate
    eta=warm+max(remain('F',150),remain('Q',17),prep+max(remain('B2',50),flow))+2100
    log(active=list(active),generated=done,scored=counts,block_p50_p90=rates,rssGB=round(memory()/1e9,2),
        freeGB=round(shutil.disk_usage(cache).free/1e9,1),gpu=gpu(),remaining_estimate_min=round(eta/60),
        budget_left=round((start+18000-time.time())/60),risk=time.time()+eta>start+18000)
def monitor():
    while True:
        try:progress()
        except Exception:traceback.print_exc()
        previous=len(list(cache.glob('time0_*.json')))
        for _ in range(60):
            time.sleep(5)
            count=len(list(cache.glob('time0_*.json')))
            if any(previous<mark<=count for mark in (1,3,6)):break

def run(task,device='',threads=2):
    begin=time.time()
    active[task]=begin
    log(begin=task,device=device,threads=threads)
    try:
        attempt=0
        while True:
            disk=shutil.disk_usage(cache)
            check(disk.free>disk.total*.2,'disk reserve')
            env=os.environ|dict(CUDA_VISIBLE_DEVICES=device,THREADS=str(threads),POLARS_MAX_THREADS=str(min(threads,2)),
                OMP_NUM_THREADS=str(threads),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
                BLOCK=str([1000,400][attempt]),HIST_BLOCK=str([3000,1200][attempt]))
            p=sp.Popen([sys.executable,'-Bu','worker.py',*task.split()],env=env)
            peak=0
            vram=0
            last=0
            while p.poll() is None:
                if device and time.time()-last>10:
                    last=time.time()
                    try:
                        _,u,m=gpu()[int(device)]
                        vram=max(vram,u/m)
                        if u/m>.85:log(vram_pressure=device,ratio=u/m)
                    except Exception:pass
                rss=memory()
                peak=max(peak,rss)
                if rss>ram*.80 and task.split()[0] in ['blocks','snapshot','historical','smoke','repeat']:
                    p.terminate()
                    log(pressure=task,rss=rss)
                try:p.wait(timeout=2)
                except sp.TimeoutExpired:pass
            log(end=task,code=p.returncode,seconds=time.time()-begin,peak=peak,vram=vram)
            if not p.returncode:
                elapsed[task]=time.time()-begin
                return
            if p.returncode==75 and task.startswith('blocks'):continue
            if p.returncode not in [-9,-15] or attempt:raise RuntimeError((task,p.returncode))
            attempt=1
            threads=1
            while memory()>ram*.32 and len(active)>1:time.sleep(10)
    finally:active.pop(task,None)

def fit(n):
    from score import modelpath
    scale=weights/'RA1P.json'
    if n=='RA1P' and scale.exists() and ready(modelpath(n),sha(scale)):return
    if n!='RA1P' and ready(modelpath(n)):return
    run('fit '+n,{'B2':'0','RA1P':'1','Q':'1','F':''}[n],min(6,max(1,cpu-1)) if n=='F' else 1)

def narrow():
    fit('RA1P')
    fit('Q')
def broad():
    for d in reversed(days):run('historical '+str(d),threads=max(1,min(2,cpu-3)))
    run('manifest 300')
    fit('B2')
def produce():
    for n in ('engine','edges'):
        sp.run(['g++','-O3','-std=c++17','-ffp-contract=off','-fPIC','-shared',n+'.cpp','-o',n+'.so'],check=True)
    sp.run([sys.executable,'reference.py'],check=True)
    paths={}
    for file,h in sources['raw_sha256'].items():paths[file.split('.')[0]]=str(locate(file,h))
    rec=[p.parent for p in inputs.rglob('B2_-4.json') if all((p.parent/n).is_file() for n in ('final/selection.json','manifest.json','B2_-4.cbm','F.cbm','RA1P_-4.pt'))]
    if mode not in ('verify','replay'):
        paths['recovery']=str(rec[0] if len(rec)==1 else locate('Stage5B_Recovery_v2.zip'))
    save(weights/'paths.json',paths)
    req=pl.read_parquet(paths['requests'])
    check(len(req)==req['request_id'].n_unique()==31038 and req['request_id'].dtype==pl.String)
    log(requests=len(req),deadline_utc=time.ctime(start+18000))
    if mode in ('verify','replay'):
        from score import modelpath
        for n in models:
            check(ready(modelpath(n),sha(weights/'RA1P.json') if n=='RA1P' else ''),'weight hash '+n)
    if mode=='verify':
        run('verify '+' '.join(read(export/'validation.json')['files']))
        return
    with ThreadPoolExecutor(4) as pool:
        if mode!='replay':
            hashing=pool.submit(run,'hash')
            checks=pool.submit(run,'preflight')
            run('snapshot -3')
            checks.result()
            hashing.result()
            run('blocks -3')
            run('manifest 100')
            if mode=='prepare':return
            cpu_job=pool.submit(fit,'F')
            gpu_job=pool.submit(narrow)
            if not ready(weights/'smoke.json') or any(read(weights/'smoke.json')['differences'].values()):
                run('smoke','0',1)
            wide_job=pool.submit(broad)
            # Avoid concurrent high-memory projection and snapshot.
            while not wide_job.done() and 'fit B2' not in active:time.sleep(3)
        if mode=='replay':
            # Use a clean VM for a cold replay. Never reuse earlier score blocks.
            check(not (root/'0/q.parquet').exists(),'replay requires clean scratch')
        run('snapshot 0')
        # A single disk-backed queue, at most 48 market buckets.
        marker=cache/'producer.done'
        marker.unlink(missing_ok=True)
        producer=pool.submit(run,'blocks 0')
        producer.add_done_callback(lambda f:marker.touch())
        if mode=='replay':
            producer.result()
        if mode!='replay':
            cpu_job.result()
            for f in [gpu_job,wide_job]:
                if f.done() and f.exception():log(error=str(f.exception()))
            manifest={n:read(weights/f"train{m['width']}.json") for n,m in models.items() if (weights/f"train{m['width']}.json").exists()}
            save(weights/'train_manifest.json',manifest)
        done=[]
        if mode!='replay' and not producer.done() and gpu_job.done() and not gpu_job.exception():
            early='TRIPLE J_A' if wide_job.done() and not wide_job.exception() else 'TRIPLE'
            try:run('stream '+early,'1')
            except Exception as e:log(stream_error=str(e))
        producer.result()
        wait=['TRIPLE','J_A']
        while wait:
            available=[]
            for n in wait[:]:
                if mode!='replay':
                    job=gpu_job if n=='TRIPLE' else wide_job
                    if not job.done():continue
                    if job.exception():
                        log(failed=n,error=str(job.exception()))
                        wait.remove(n)
                        continue
                available.append(n)
                wait.remove(n)
            if not available:
                if wait:time.sleep(3)
                continue
            queue=[available]
            while queue:
                names=queue.pop()
                try:
                    run('score '+' '.join(names),'1')
                    run('repeat '+' '.join(names),'1')
                    run('report '+' '.join(done+names))
                    done.extend(names)
                except Exception as exc:
                    log(error=str(exc))
                    if len(names)>1:queue.extend([[n] for n in names])
        check(done,'no valid branch')
        if len(done)<2:run('report '+done[0])
        if mode=='replay' and (weights/'expected.json').exists():
            check(read(weights/'expected.json')=={n:sha(export/n/'answer.csv') for n in done},'replay differs')
        else:save(weights/'expected.json',{n:sha(export/n/'answer.csv') for n in done})
        log(ready=done,output=str(export),budget_left=(start+18000-time.time())/60)

if __name__=='__main__':
    threading.Thread(target=monitor,daemon=True).start()
    if mode!='verify':
        (export/'READY.md').write_text('BLOCKED\n')
        save(export/'validation.json',dict(status='BLOCKED',reason='in progress'))
    try:produce()
    except BaseException as exc:
        log(failed=str(exc))
        if mode!='verify' and (mode=='replay' or read(export/'validation.json')['status']=='BLOCKED'):
            (export/'READY.md').write_text('BLOCKED\n')
            save(export/'validation.json',dict(status='BLOCKED',error=str(exc)))
        raise
