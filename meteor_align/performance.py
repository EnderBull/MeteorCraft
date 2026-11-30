"""Bounded native-code parallelism, deterministic consumption and phase timings."""
import os,time,json,threading
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from pathlib import Path
from .render_resources import available_memory,process_memory

def workers(bytes_per_job=512*1024**2,limit=None):
    from .storage import config
    c=config();mode=c.get('performance_mode','auto');cpu=max(1,(os.cpu_count() or 2)-1)
    requested=1 if mode=='eco' else min(cpu,int(c.get('max_workers',4)) if mode=='custom' else min(8,max(1,(os.cpu_count() or 2)//2)))
    free=available_memory();memory=1 if free is None else max(1,int(max(0,free-max(2*1024**3,free*.25))//max(bytes_per_job,1)))
    return max(1,min(requested,memory,limit or requested))

def ordered_map(fn,items,bytes_per_job=512*1024**2,limit=None):
    count=workers(bytes_per_job,limit);iterator=iter(items)
    if count==1:
        for item in iterator:yield fn(item)
        return
    # OpenCV operations release the GIL. Do not multiply their internal threads.
    import cv2
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=count,thread_name_prefix='meteor') as pool:
        pending=deque()
        for _ in range(count):
            try:pending.append(pool.submit(fn,next(iterator)))
            except StopIteration:break
        try:
            while pending:
                value=pending.popleft().result()
                yield value
                try:pending.append(pool.submit(fn,next(iterator)))
                except StopIteration:pass
        finally:
            for future in pending:future.cancel()

class Timings:
    def __init__(self):self.started=time.perf_counter();self.rows={};self.lock=threading.Lock()
    @contextmanager
    def phase(self,name):
        start=time.perf_counter()
        try:yield
        finally:
            with self.lock:
                row=self.rows.setdefault(name,dict(seconds=0.,calls=0));row['seconds']+=time.perf_counter()-start;row['calls']+=1
    def save(self,folder,**extra):
        from .project import save_project
        save_project(Path(folder)/'performance.json',dict(wall_seconds=time.perf_counter()-self.started,phases=self.rows,memory=process_memory(),workers=workers(),scope='phase seconds may overlap under parallel execution',**extra))
