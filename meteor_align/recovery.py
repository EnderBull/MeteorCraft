"""独立项目恢复快照；不修改手动项目或原素材。"""
import copy
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from .project import save_project

from .storage import settings_home
RECOVERY_DIR = settings_home() / 'recovery'


class RecoveryStore:
    def __init__(self, directory=RECOVERY_DIR):
        self.directory = Path(directory)
        self.owner = None
        self.path = None

    def write(self, project, project_path=None):
        # Three rotating snapshots, independent of how often projects are switched.
        self.directory.mkdir(parents=True, exist_ok=True)
        slots=[self.directory/f'snapshot-slot-{i}.json' for i in range(3)]
        choices=[p for p in slots if p!=self.path]
        self.path=min(choices,key=lambda p:p.stat().st_mtime_ns if p.exists() else -1)
        self.owner=project
        snapshot = copy.deepcopy(project)
        snapshot['recovery'] = {
            'saved_at': datetime.now().astimezone().isoformat(),
            'original_project': str(project_path) if project_path else None,
            'scope': 'project_state_only',
        }
        self.directory.mkdir(parents=True, exist_ok=True)
        save_project(self.path, snapshot)
        return self.path
