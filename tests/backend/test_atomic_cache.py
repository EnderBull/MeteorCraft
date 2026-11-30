from pathlib import Path
import tempfile
from concurrent.futures import ThreadPoolExecutor
import json,time
from meteor_align.project import save_project
temp=tempfile.TemporaryDirectory(prefix='atomic-');out=Path(temp.name)
target=out/'slot.json'
def write(k):
    for n in range(8):
        save_project(target,dict(writer=k,number=n,payload=str(k)*5000))
        for attempt in range(10):
            try:
                r=json.loads(target.read_text(encoding='utf-8'));break
            except PermissionError:
                if attempt==9:raise
                time.sleep(.01)
        assert r['payload']==str(r['writer'])*5000
with ThreadPoolExecutor(max_workers=8) as workers:list(workers.map(write,range(8)))
assert not list(out.glob('*.tmp'))
print('64 concurrent writes publish complete JSON documents without shared temporary paths')
