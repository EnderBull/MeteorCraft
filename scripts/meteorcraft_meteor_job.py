"""Run the real meteor pipeline in a cancellable project subprocess."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from meteor_align.meteor_pipeline import run
from meteor_align.project import save_project
from meteor_align.storage import persistent_path


def progress(message):
    print(message, flush=True)


def main(request_path, output):
    project = json.loads(request_path.read_text(encoding="utf-8"))
    total = len(project["sources"])
    done = 0

    def on_frame(snapshot):
        nonlocal done
        if done >= total:
            return
        item = snapshot["sources"][done]
        detection = item["meteor_detection"]
        done += 1
        state = {"no_candidates": "none"}.get(detection["status"], detection["status"])
        row = dict(id=item["id"], state=state, message=detection.get("error") or detection["label"],
                   done=done, total=total)
        progress("METEOR_FRAME " + json.dumps(row, ensure_ascii=False))

    run(project, output, progress, on_frame=on_frame, write_previews=False)
    save_project(output / "job.json", {"status": "completed"})


if __name__ == "__main__":
    output = persistent_path(Path(sys.argv[2]))
    try:
        main(Path(sys.argv[1]), output)
    except Exception as error:
        save_project(output / "job.json", {"status": "failed", "error": str(error)})
        raise
