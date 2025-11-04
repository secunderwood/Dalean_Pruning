import os
import yaml
import wandb
import shutil
from pathlib import Path
import argparse
import sys

def create_sweep(config, project, entity, dry_run=False):
    """Create a sweep on wandb and return its (entity/project/sweep_id, url)."""
    if dry_run:
        return None, None
    sweep_id = wandb.sweep(config, project=project, entity=entity)
    full_id = f"{entity}/{project}/{sweep_id}"
    url = f"https://wandb.ai/{entity}/{project}/sweeps/{sweep_id}"
    print(f"Created sweep: {full_id}\n  {url}")
    return full_id, url

def next_archived_path(created_dir: Path, base_name: str, extension: str) -> Path:
    """Return next available archived filename like base_1.yaml, base_2.yaml, ..."""
    idx = 1
    while True:
        candidate = created_dir / f"{base_name}_{idx}{extension}"
        if not candidate.exists():
            return candidate
        idx += 1

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="sweep_configs", help="Folder containing sweep config files")
    parser.add_argument("--created-subdir", default="created", help="Subfolder to archive processed configs")
    parser.add_argument("--project", default=os.getenv("WANDB_PROJECT", "burstccn"))
    parser.add_argument("--entity", default=os.getenv("WANDB_ENTITY", "burstyboys"))
    parser.add_argument("--dry-run", action="store_true", help="Parse and plan, but do not create sweeps or move files")
    parser.add_argument("--copy-instead-of-move", action="store_true", help="Archive a copy and leave the original")
    args = parser.parse_args()

    root = Path(args.root)
    created_dir = root / args.created_subdir
    created_dir.mkdir(parents=True, exist_ok=True)

    # Only process files in root (skip subdirectories)
    for p in sorted(root.iterdir()):
        if p.is_dir():
            continue
        if p.suffix.lower() not in {".yaml", ".yml", ".json"}:
            print(f"Skipping {p.name}, not a YAML or JSON file.")
            continue

        print(f"Creating sweep for {p.name}...")
        try:
            with p.open("r") as f:
                config = yaml.safe_load(f)
            if config is None:
                raise ValueError(f"{p.name} is empty or invalid YAML.")
        except Exception as e:
            print(f"  ERROR reading {p.name}: {e}", file=sys.stderr)
            continue

        try:
            full_id, url = create_sweep(config, args.project, args.entity, dry_run=args.dry_run)
        except Exception as e:
            print(f"  ERROR creating sweep for {p.name}: {e}", file=sys.stderr)
            continue  # Do not archive/move on failure

        # Archive the config only after successful creation (unless dry-run)
        if args.dry_run:
            print(f"  DRY-RUN: would archive {p.name}")
            continue

        base_name = p.stem
        extension = p.suffix

        target = created_dir / f"{base_name}{extension}"
        if target.exists():
            target = next_archived_path(created_dir, base_name, extension)

        try:
            if args.copy_instead_of_move:
                shutil.copy2(p, target)
                print(f"  Archived COPY to {target}")
            else:
                shutil.move(str(p), str(target))
                print(f"  Archived to {target}")
        except Exception as e:
            print(f"  WARNING: sweep created but failed to archive {p.name}: {e}", file=sys.stderr)

if __name__ == "__main__":
    main()
