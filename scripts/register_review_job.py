#!/usr/bin/env python3
"""Register a finished production directory as a local Studio review job."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.studio.review_job import register_review_production
from src.studio.server import StudioJobManager


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='把已出片的当前版本登记成 Studio 审核任务，不改原目录。')
    parser.add_argument('--production', required=True, type=Path, help='当前审核版本目录（含 rig 与 preview-diagnostics）')
    parser.add_argument('--work-dir', type=Path, default=REPO_ROOT / '.studio-work')
    parser.add_argument('--character', default=None)
    args = parser.parse_args(argv)
    manager = StudioJobManager(args.work_dir)
    job = register_review_production(manager, args.production, character=args.character)
    stored = manager._jobs[job['job_id']]['review_source']
    print(f"job_id={job['job_id']}")
    print(f"character={job['character']}")
    print(f"spine_sha256={stored['spine_sha256']}")
    print(f"page=?job={job['job_id']}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
