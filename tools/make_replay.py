"""Build a standalone Kaggle notebook from the fixed inference sources."""
from pathlib import Path
import hashlib, json, zlib, base64

root = Path(__file__).resolve().parents[1]
files = {p.name:p.read_text() for p in sorted((root/'stage6').iterdir())
         if p.suffix in {'.py','.cpp','.json'} or p.name=='requirements.txt'}
digests = {k:hashlib.sha256(v.encode()).hexdigest() for k,v in files.items() if k.endswith(('.py','.cpp','.json'))}
build = hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()
if len(files)!=22 or build!='fd6cb5e1ad09271275c78fab24241650d138881411cacb67869a7dcfc883b747':
    raise ValueError('Unexpected source version. Check the original freeze.json.')
raw = json.dumps(files,sort_keys=True).encode()
payload = base64.b64encode(zlib.compress(raw,9)).decode()
cells = []
def cell(name, text, kind='code'):
    item=dict(id=name,cell_type=kind,metadata={},source=text.strip().splitlines(True))
    if kind=='code':
        item.update(execution_count=None,outputs=[])
    cells.append(item)

cell('intro','''# Avito i2i · повторный инференс
Чистая приватная сессия Kaggle, две T4, Internet Off. Подключите три исходных parquet и распакованный комплект replay от доверенного запуска. Прогнозы будут рассчитаны заново. Эталон лучшей отправки J_A встроен в ноутбук. Обе выдачи сверяются с исходным expected.json. Не публикуйте Output с весами и индивидуальными ответами.''','markdown')
cell('inputs','''
from pathlib import Path
import os, sys, hashlib, json, time, shutil, subprocess, base64, zlib

# Эталон лучшей отправки J_A независим от подключённого комплекта весов.
submitted_sha256 = "8692d36c5718b2b8b2cdceb346442fdf86b0204a05bdc7ec77ce18ee0cbb8fef"
inputs = Path("/kaggle/input")
out = Path("/kaggle/working/final")
folder = Path("/tmp/avito6")
def check(ok, why):
    if not ok:
        raise RuntimeError(why)

def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()

def read(path):
    return json.loads(path.read_text())

check(inputs.is_dir(), "Run on Kaggle")
for p in [folder, out, Path("/tmp/stage6"), Path("/tmp/s6audit")]:
    check(not p.exists(), f"Start a clean session. Existing path: {p}")
roots = [p.parent for p in inputs.rglob("freeze.json") if (p.parent/"RA1P.json").is_file()]
check(len(roots)==1, f"Expected one unpacked replay directory, found {len(roots)}")
src = roots[0]
build = "BUILD_KEY"
check(read(src/"freeze.json")["build"] == build, "Different source build")
expected = read(src/"expected.json")
check(set(expected)=={"J_A","TRIPLE"}, "Need original two-branch expected.json")
check(expected["J_A"] == submitted_sha256, "Different J_A submission")
names = ["freeze.json", "expected.json", "RA1P.json"]
for name in ["F.cbm","Q.cbm","B2.cbm","RA1P.pt"]:
    marker = name+".ok"
    token = sha(src/"RA1P.json") if name.endswith(".pt") else ""
    check(read(src/marker)==dict(hash=sha(src/name),token=token,build=build), name)
    names.extend([name,marker])
print("Verified model files and build", build)
'''.replace('BUILD_KEY',build))
cell('source','''
# Упакованы только открытые исходники из stage6/ и requirements.txt.
raw = zlib.decompress(base64.b64decode("PAYLOAD"))
check(hashlib.sha256(raw).hexdigest()=="DIGEST", "Damaged source archive")
code = folder/"stage6"
code.mkdir(parents=True)
for name, text in json.loads(raw).items():
    check(Path(name).name==name, "Unexpected source path")
    if name.endswith(".py"):
        compile(text, name, "exec")
    (code/name).write_bytes(text.encode())
# Берём только веса, метаданные и исходные контрольные суммы.
dst = out/"replay"
dst.mkdir(parents=True)
for name in names:
    shutil.copyfile(src/name,dst/name)
'''.replace('PAYLOAD',payload).replace('DIGEST',hashlib.sha256(raw).hexdigest()))
cell('run','''
env = os.environ.copy()
env.update(START6=str(time.time()), PYTHONPATH=str(folder), POLARS_MAX_THREADS="2",
           OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
subprocess.run([sys.executable,"-Bu","-m","stage6","replay"],cwd=folder,env=env,check=True)
''')
cell('verify','''
report = read(out/"validation.json")
check(report["status"]=="BOTH_READY", report["status"])
for branch, target in expected.items():
    answer = out/branch/"answer.csv"
    actual = sha(answer)
    if branch == "J_A":
        check(actual == submitted_sha256, "Different J_A submission")
    check(actual==target==report["files"][branch]["sha256"],branch)
    print(branch, target)
print("Both CSVs match the original run.")
print("J_A matches the best submission.")
print(out/"J_A"/"answer.csv")
''')
nb=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')))
(root/'Replay.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n')
