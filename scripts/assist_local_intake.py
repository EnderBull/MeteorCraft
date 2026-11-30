from pathlib import Path
import sys,argparse
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from meteor_align.local_intake import assist
from meteor_align.project import save_project
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('project');p.add_argument('output');a=p.parse_args()
    try:assist(a.project,a.output,lambda s:print(s,flush=True))
    except Exception as e:
        Path(a.output).mkdir(parents=True,exist_ok=True);save_project(Path(a.output)/'job.json',dict(status='failed',error=str(e)));raise
