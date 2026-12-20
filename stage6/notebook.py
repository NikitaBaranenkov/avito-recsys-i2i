"""Serialize source text only. All execution and acceptance happen on Kaggle."""
import json,base64,zlib,hashlib
from pathlib import Path
code=Path(__file__).resolve().parent
files={p.name:p.read_text() for p in sorted(code.iterdir()) if p.suffix in {'.py','.cpp','.md','.txt','.json'}}
raw=json.dumps(files,sort_keys=True).encode()
payload=base64.b64encode(zlib.compress(raw,9)).decode()
def cell(name,source):
    return dict(id=name,cell_type='code',metadata={},execution_count=None,outputs=[],source=source.splitlines(True))
boot="""# Private T4 x2, Internet Off. Attach stage5_input, Recovery v2 Output and three raw parquet files.
import os,sys,time,subprocess,json,hashlib,zlib,base64,datetime
from pathlib import Path
assert Path('/kaggle/input').is_dir(), 'Kaggle only'
start=datetime.datetime.fromisoformat('2026-12-20T12:25:00+03:00').timestamp()
print('Target 17:25 MSK | remaining', round((start+18000-time.time())/60), 'min')
folder=Path('/tmp/avito6')
code=folder/'stage6'
code.mkdir(exist_ok=True,parents=True)
"""
extract="""payload='PAYLOAD'
raw=zlib.decompress(base64.b64decode(payload))
assert hashlib.sha256(raw).hexdigest()=='DIGEST'
for name,source in json.loads(raw).items():
    assert Path(name).name==name
    path=code/name
    path.write_bytes(source.encode())
    assert path.read_bytes()==source.encode()
    if name.endswith('.py'):compile(source,name,'exec')
print('Source extracted and compiled',len(json.loads(raw)))
""".replace('PAYLOAD',payload).replace('DIGEST',hashlib.sha256(raw).hexdigest())
run="""env=os.environ|dict(START6=str(start),PYTHONPATH=str(folder),POLARS_MAX_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
subprocess.run([sys.executable,'-Bu','-m','stage6','build'],cwd=folder,env=env,check=True)
out=Path('/kaggle/working/final')
print((out/'READY.md').read_text())
print((out/'SHA256SUMS').read_text())
"""
nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',language='python',display_name='Python 3')),
    cells=[cell('clock',boot),cell('source',extract),cell('build',run)])
(code.parent/'Stage6_Final.ipynb').write_text(json.dumps(nb,indent=1))
