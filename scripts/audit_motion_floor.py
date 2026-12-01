"""Read existing Studio revisions and emit a motion-floor report on stdout."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.gates.motion_floor import inspect_motion_floor
from src.gates.review_binding import resolve_evidence_path, validate_batch_lock_metadata


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def audit_batch(batch_path, numbers, *, include_locked=False):
    batch_path = batch_path.resolve(strict=True)
    work = batch_path.parents[2]
    entries = []
    for item in read(batch_path)['items']:
        number = item['character']
        if number not in numbers or (item.get('locked') and not include_locked):
            continue
        job_id = item.get('job_id')
        row = {'character': number, 'job_id': job_id, 'locked': bool(item.get('locked'))}
        try:
            job_dir = (work / job_id).resolve(strict=True)
            job_dir.relative_to(work)
            job = read(job_dir / 'job-state.json')
            if job.get('locked') and not include_locked:
                continue
            revision = Path(job['canvas_output']).resolve(strict=True)
            revision.relative_to(job_dir)
            locked_target = row['locked'] or bool(job.get('locked'))
            lock_missing = []
            if locked_target:
                legacy = validate_batch_lock_metadata(batch_path.parent.name, item, job)
                if not job.get('canvas_mode') or revision != job_dir/f"canvas-r{job['canvas_revision']}":
                    raise ValueError('locked batch item and job revision do not agree')
                if legacy:
                    lock_missing.append('batch_item_locked_revision_missing')
            row['revision'] = revision.name
            preview_path = revision / 'preview-diagnostics.json'
            preview = read(preview_path)
            spec = read(revision / 'rig-spec' / 'rig-spec.json')
            parts_path = resolve_evidence_path(Path(preview['parts_dir']) / 'parts.json', root=work)
            parts = read(parts_path)
            snapshot = revision / 'motion-plan.json'
            row['plan_snapshot'] = snapshot.is_file()
            plan = {}
            if row['plan_snapshot']:
                raw_plan = resolve_evidence_path(snapshot, root=revision).read_bytes()
                expected_sha = (preview.get('motion_evidence_sha256') or {}).get('plan')
                if expected_sha and hashlib.sha256(raw_plan).hexdigest() == expected_sha:
                    plan = json.loads(raw_plan)
                    if not isinstance(plan, dict):
                        raise ValueError('invalid archived motion plan')
                elif locked_target:
                    lock_missing.append('motion_plan_snapshot_not_bound')
            elif locked_target:
                lock_missing.append('motion_plan_snapshot_missing')
            spine_file = read(revision / 'rig' / 'rig-build-report.json')['spineFile']
            spine_path = resolve_evidence_path(revision / 'rig' / spine_file, root=revision/'rig')
            result = inspect_motion_floor(spine_path, spec, parts, plan, evidence_root=work, parts_root=parts_path.parent)
            grouping = result.get('independent_motion_groups') or {}
            from src.gates.contact_motion import exposed_overlap_pairs, select_non_transitive_pairs, inspect_contact_motion, try_sync_pair
            modules = spec.get('moduleContract', {}).get('modules', [])
            active = {part['name'] for part in parts.get('parts', []) if part.get('enabled', True)}
            modules = [module for module in modules if active.intersection(module['pieces'])]
            pressure = preview.get('exposure_stress') or {}
            pairs = exposed_overlap_pairs(pressure, parts_path.parent, parts, modules)
            protected = {bone for constraint in spec.get('ik', []) for bone in [*constraint['bones'], constraint['target']]}
            build = read(revision / 'rig' / 'rig-build-report.json')
            eligible, rejected = select_non_transitive_pairs(pairs, modules,
                {module['id'] for module in modules if module['bone'] in protected},
                ratios=spec.get('canvas_motion_ratios'), gain=build.get('gain', 1.))
            original_rig = read(spine_path)
            simulated = original_rig
            accepted = []
            for pair in eligible:
                proposal = try_sync_pair(simulated, modules, pair, spec['duration'], spec['origin'])
                if proposal is not None:
                    simulated = proposal
                    accepted.append(pair)
                else:
                    rejected.append(pair)
            after = (inspect_contact_motion(simulated, modules, spec['duration'])['count']
                     if accepted else grouping.get('count'))
            row['independent_groups_audit'] = {'before': grouping.get('count'), 'after': after,
                                               'simulated_pairs': accepted, 'blocked_pairs': rejected,
                                               'disk_written': False}
            row.update(status='unverified' if lock_missing else result['status'], preview=str(preview_path.relative_to(work)))
            if lock_missing:
                row.update(lock_evidence='incomplete', lock_evidence_missing=lock_missing, observed_motion_floor=result)
            else:
                row['motion_floor'] = result
                if locked_target:
                    row['lock_evidence'] = 'verified'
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
    parser.add_argument('--include-locked', action='store_true', help='Include locked revisions; mark legacy records without proof unverified')
    args = parser.parse_args()
    if not 1 <= args.from_number <= args.through_number <= 99:
        parser.error('Expected an inclusive range in 1–99')
    numbers = {f'{number:02}' for number in range(args.from_number, args.through_number + 1)}
    print(json.dumps(audit_batch(args.batch, numbers, include_locked=args.include_locked), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
