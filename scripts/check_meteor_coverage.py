from pathlib import Path
import sys,argparse,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from meteor_align.astrometry import bound_model
from meteor_align.project import load_project,save_project
from meteor_align.meteor_coverage import inspect_canvas,summary
p=argparse.ArgumentParser();p.add_argument('project');p.add_argument('output');a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
try:
 project=load_project(a.project);canvas=bound_model(project['reference_astrometry'],project['reference']);report=inspect_canvas(project,canvas);save_project(out/'流星范围检查.json',report);save_project(out/'job.json',dict(status='completed',report=report));print(summary(report),flush=True)
except Exception as e:save_project(out/'job.json',dict(status='failed',error=str(e)));raise
