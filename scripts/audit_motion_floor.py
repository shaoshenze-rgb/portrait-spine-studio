"""Read existing unlocked Studio revisions and emit a motion-floor report on stdout."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.gates.motion_floor import inspect_motion_floor


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def audit_batch(batch_path, numbers):
    batch_path = batch_path.resolve(strict=True)
    work = batch_path.parents[2]
    entries = []
    for item in read(batch_path)['items']:
        number = item['character']
        if number not in numbers or item.get('locked'):
            continue
        job_id = item.get('job_id')
        row = {'character': number, 'job_id': job_id, 'user_review': 'pending'}
        try:
            job_dir = (work / job_id).resolve(strict=True)
            job_dir.relative_to(work)
            job = read(job_dir / 'job-state.json')
            if job.get('locked'):
                continue
            revision = Path(job['canvas_output']).resolve(strict=True)
            revision.relative_to(job_dir)
            row['revision'] = revision.name
            preview_path = revision / 'preview-diagnostics.json'
            preview = read(preview_path)
            spec = read(revision / 'rig-spec' / 'rig-spec.json')
            parts = read(Path(preview['parts_dir']) / 'parts.json')
            snapshot = revision / 'motion-plan.json'
            plan = read(snapshot) if snapshot.is_file() else {}
            spine_file = read(revision / 'rig' / 'rig-build-report.json')['spineFile']
            result = inspect_motion_floor(revision / 'rig' / spine_file, spec, parts, plan, evidence_root=work)
            row.update(motion_floor=result, status=result['status'], preview=str(preview_path.relative_to(work)))
        except (OSError, KeyError, TypeError, ValueError) as exc:
            row.update(status='fail', motion_floor={'status': 'fail', 'categories': {}, 'substitutions': [],
                                                   'issues': [{'code': 'missing_motion_evidence', 'detail': str(exc)}]})
        entries.append(row)
    return {'report_only': True, 'scope': sorted(numbers), 'items': entries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', required=True, type=Path)
    parser.add_argument('--from-number', required=True, type=int)
    parser.add_argument('--through-number', required=True, type=int)
    args = parser.parse_args()
    if not 1 <= args.from_number <= args.through_number <= 99:
        parser.error('Expected an inclusive range in 1–99')
    numbers = {f'{number:02}' for number in range(args.from_number, args.through_number + 1)}
    print(json.dumps(audit_batch(args.batch, numbers), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
