"""Content-keyed disposable caches, shared across task directories."""
from pathlib import Path
import hashlib,json,uuid,os,threading
import numpy as np
from .storage import CacheSpaceError, cache_file, cache_subdirectory, cache_write

def fingerprint(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,default=str).encode()).hexdigest()
def project_folder():
    from .storage import cache_dir
    identity=os.environ.get('METEOR_PROJECT_DATA','unsaved')
    p=cache_dir('projects/'+fingerprint(str(Path(identity).absolute()))[:16])
    return p

class ReuseCache:
    def __init__(self,kind,version):
        self.folder=cache_subdirectory(project_folder(),kind);self.version=version;self.hits=0;self.misses=0;self.lock=threading.Lock()
    def fetch(self,key,compute,arrays=False):
        token=fingerprint([self.version,key]);dest=cache_file(self.folder/(token+('.npz' if arrays else '.json')))
        try:
            if arrays:
                with np.load(dest,allow_pickle=False) as d:result={k:d[k].copy() for k in d.files}
            else:result=json.loads(dest.read_text(encoding='utf-8'))
            os.utime(dest, None)
            with self.lock:self.hits+=1
            return result
        except (OSError,ValueError,KeyError):pass
        result=compute();tmp=dest.with_name(dest.name+'.'+uuid.uuid4().hex+'.tmp')
        if arrays:
            size=sum(np.asarray(value).nbytes for value in result.values())
            estimated=size + size // 100 + 4096 * len(result)
        else:
            payload=json.dumps(result,ensure_ascii=False).encode('utf-8')
            estimated=len(payload)
        try:
            with cache_write(estimated):
                try:
                    if arrays:
                        with tmp.open('wb') as f:np.savez_compressed(f,**result)
                    else:
                        tmp.write_bytes(payload)
                    tmp.replace(cache_file(dest))
                finally:
                    tmp.unlink(missing_ok=True)
        except CacheSpaceError:
            pass  # Retain the computed value if the optional cache cannot be written.
        with self.lock:self.misses+=1
        return result
