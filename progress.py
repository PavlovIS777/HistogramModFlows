"""Single snapshot of teacher/cache progress, safe to call while both jobs run."""

from pathlib import Path
import argparse
import json
import time


def snapshot(root):
    for folder in ("reflow", "bank"):
        path = root / folder / "status.json"
        if not path.exists():
            print(folder, "no progress file")
            continue
        row = json.loads(path.read_text())
        count = row.get("completed", row.get("cached"))
        age = max(0, round(time.time() - row["timestamp"]))
        text = f"{folder}  {count}/{row['count']}  {row['stage']}"
        if folder == "reflow" and row["stage"] in ("rf", "reflow"):
            text += f"  {row['updates']}/{row['updates_per_teacher']} updates"
        if row.get("eta_seconds"):
            text += f"  ETA ~{round(row['eta_seconds'] / 60)} min"
        print(text + f"  |  last update {age}s ago")
        err = root / f"{folder}.err"
        if err.exists() and err.stat().st_size:
            print(err, err.read_text(errors="replace")[-600:])
    path = root / "bank" / "manifest.json"
    if path.exists():
        print("Bank manifest available. Encoder training will verify all file hashes.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("results"))
    snapshot(p.parse_args().root)
