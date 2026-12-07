#!/usr/bin/env python3
"""Current Cindy conversation -> local HTTP job; no model invocation or plugin install."""
from __future__ import annotations

import argparse
import base64
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.gates.module_quality import RULES_VERSION


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_UNMEASURED_HUMAN_GATES = ('no_gaps', 'one_object_per_part', 'no_visible_effect_cut')


def pending_selfcheck_view(job):
    """List human gates. An unmeasured P4 preview must not look like an empty list."""
    measured = (job.get('canvas_diagnostics') or {}).get('general_rig_gates')
    if not isinstance(measured, dict) or not measured:
        return {'job_id': job.get('job_id'), 'status': 'not_computed',
                'pending_gates': list(_UNMEASURED_HUMAN_GATES)}
    return {'job_id': job.get('job_id'), 'status': 'computed',
            'pending_gates': [key for key, value in measured.items() if value is None]}


def parse_selfcheck_gates(items):
    """Each human gate is one --gate name=pass|fail. A repeated name is an error."""
    gates = {}
    for item in items or []:
        name, separator, value = str(item).partition('=')
        if not separator or not name or value not in ('pass', 'fail'):
            raise ValueError('人工门结论只能是 pass 或 fail')
        if name in gates:
            raise ValueError(f'人工门 {name} 重复了，请只保留一个结论')
        gates[name] = value == 'pass'
    return gates


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='通过当前 Cindy 对话准备立绘、提交分析并查看本机任务。应用不直接调用模型。')
    parser.add_argument('--base-url', default='http://127.0.0.1:8765', help='本机 Studio 地址；默认 http://127.0.0.1:8765')
    parser.add_argument('--timeout', type=float, default=600, help='HTTP等待秒数，不会自动重复提交')
    sub = parser.add_subparsers(dest='command', required=True)
    prepare = sub.add_parser('prepare', help='上传立绘，预处理后停在 awaiting_analysis')
    prepare.add_argument('--image', required=True, type=Path)
    prepare.add_argument('--character', help='Studio 任务和输出文件使用的角色标识')
    prepare.add_argument('--preset', choices=['agile_full', 'heavy_weapon_full', 'bust_half'], default='agile_full')
    prepare.add_argument('--max-long-edge', type=int, default=4096, help='输入长边上限（默认 4096 保留 4K 清晰度）')
    prepare.add_argument('--wait-if-busy', action='store_true', help='若 Studio 正忙则排队等待而不立即报 busy')
    prepare.add_argument('--batch', help='可选所属批次 ID')
    apply = sub.add_parser('apply-analysis', help='应用当前对话读图产出的同任务视觉JSON，停在绑定预览')
    apply.add_argument('--job', required=True)
    apply.add_argument('--analysis', required=True, type=Path, help='完整模块 V2 JSON 文件，额外含 job_id')
    canvas = sub.add_parser('apply-canvas', help='现有Canvas图层直接生成预览')
    canvas.add_argument('--job', required=True)
    canvas.add_argument('--parts-dir', required=True, type=Path)
    canvas.add_argument('--plan', required=True, type=Path)
    canvas.add_argument('--cleanup', action='store_true')
    canvas.add_argument('--wait-if-busy', action='store_true', help='若 Studio 正忙则排队等待而不立即报 busy')
    canvas.add_argument('--repair-action', choices=['local_repair', 'canvas_patch', 'resplit'])
    canvas.add_argument('--repair-note')
    selfcheck = sub.add_parser('general-rig-selfcheck', help='保存当前通用拆绑预览的实际复核记录')
    selfcheck.add_argument('--job', required=True)
    selfcheck.add_argument('--evidence', required=True, type=Path)
    record = sub.add_parser('selfcheck', help='执行方或 lead 记录当前版本的人工复核')
    record.add_argument('--job', required=True)
    record.add_argument('--list-pending', action='store_true', help='只列出当前待人工复核的门，不写入')
    record.add_argument('--role', choices=('executor', 'lead'))
    record.add_argument('--reviewer')
    record.add_argument('--frames', help='逗号分隔的帧号，至少 8 个')
    record.add_argument('--gate', action='append', default=[], help='每个人工门单独传一次，例如 --gate no_gaps=pass')
    record.add_argument('--full-loop-observed', action='store_true')
    record.add_argument('--seams-at-100', action='store_true')
    record.add_argument('--fix-note', default='')
    generate = sub.add_parser('generate', help='确认已有绑定后生成动画；仅在本次任务已授权验收时使用')
    generate.add_argument('--job', required=True)
    generate.add_argument('--module-review', required=True, type=Path, help='实际查看当前原图及每个完整模块后的观察JSON，绑定确认与语义复核一次提交')
    status = sub.add_parser('status', help='只读查询任务')
    status.add_argument('--job', required=True)
    review = sub.add_parser('review', help='为已实际观察的同版本动画记录视觉复核；机器待审或失败不可放行')
    review.add_argument('--job', required=True)
    review.add_argument('--decision', choices=['pass', 'fail', 'pending'], required=True)
    review.add_argument('--reviewer', required=True)
    review.add_argument('--notes-file', required=True, type=Path)
    review.add_argument('--binding-file', required=True, type=Path, help='观察前保存的 status JSON 或 review_binding JSON，禁止静默绑定新版本')
    review.add_argument('--observations-file', required=True, type=Path, help='五项视觉观察状态与具体依据的 JSON')
    review.add_argument('--full-loop-observed', action='store_true')
    review.add_argument('--original-and-modules-viewed', action='store_true')
    args = parser.parse_args(argv)
    url = urllib.parse.urlsplit(args.base_url)
    if (url.scheme != 'http' or url.hostname not in ('127.0.0.1', 'localhost')
            or url.username or url.password or url.path not in ('', '/') or url.query or url.fragment):
        parser.error('--base-url 只能是本机 Studio 的 HTTP 地址')
    if hasattr(args, 'job') and not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', args.job):
        parser.error('--job 无效')
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())

    def request(path, payload=None):
        data = None if payload is None else json.dumps(payload).encode('utf-8')
        req = urllib.request.Request(args.base_url.rstrip('/') + path, data=data,
                                     headers={'Content-Type': 'application/json'})
        with opener.open(req, timeout=args.timeout) as response:
            return json.load(response)

    try:
        health = request('/api/health')
        if health.get('vision_provider') != 'conversation_handoff':
            raise ValueError('当前端口不是对话交接版 Studio，请先启动本项目最新工具页；未提交输入。')
        if health.get('analysis_contract_version') != 2 or health.get('legacy_diagnostic_mode') is True:
            raise ValueError('当前端口不支持完整模块 V2 生产合同；未提交输入或默退旧几何诊断。')
        if health.get('module_qc_rules_version') != RULES_VERSION:
            raise ValueError('当前服务仍加载旧QC规则，请启动已审核的当前版本后再继续；未提交请求。')
        if args.command == 'prepare':
            payload = {
                'filename': args.image.name,
                'image_base64': base64.b64encode(args.image.read_bytes()).decode('ascii'),
                'preset': args.preset, 'character': args.character, 'pause_before_animation': True,
                'max_long_edge': args.max_long_edge, 'wait_if_busy': args.wait_if_busy,
            }
            if args.batch:
                payload['batch_id'] = args.batch
            output = request('/api/jobs', payload)
        elif args.command == 'apply-analysis':
            analysis = json.loads(args.analysis.read_text(encoding='utf-8'))
            output = request('/api/jobs/' + args.job + '/apply-analysis', {'job_id': args.job, 'analysis': analysis})
        elif args.command == 'apply-canvas':
            output = request('/api/jobs/' + args.job + '/apply-canvas-layers', {
                'parts_dir': str(args.parts_dir.resolve()), 'plan': str(args.plan.resolve()),
                'cleanup': args.cleanup, 'wait_if_busy': args.wait_if_busy,
                'repair_action': args.repair_action, 'repair_note': args.repair_note})
        elif args.command == 'general-rig-selfcheck':
            output = request('/api/jobs/' + args.job + '/general-rig-selfcheck',
                             json.loads(args.evidence.read_text(encoding='utf-8')))
        elif args.command == 'selfcheck' and args.list_pending:
            output = pending_selfcheck_view(request('/api/jobs/' + args.job))
        elif args.command == 'selfcheck':
            if not args.role or not args.reviewer or not args.frames:
                raise ValueError('记录复核需要 --role、--reviewer 和 --frames')
            current = request('/api/jobs/' + args.job)
            frames = [int(item) for item in args.frames.split(',') if item.strip()]
            gates = parse_selfcheck_gates(args.gate)
            output = request('/api/jobs/' + args.job + '/general-rig-selfcheck', {
                'expected_rig_version': current['rig_version'], 'role': args.role,
                'reviewer': args.reviewer, 'frames': frames, 'gates': gates,
                'full_loop_observed': args.full_loop_observed, 'seams_at_100_percent': args.seams_at_100,
                'fix_note': args.fix_note})
        elif args.command == 'generate':
            output = request('/api/jobs/' + args.job + '/confirm-rig',
                             {'module_review': json.loads(args.module_review.read_text(encoding='utf-8'))})
        elif args.command == 'review':
            saved = json.loads(args.binding_file.read_text(encoding='utf-8'))
            binding = saved.get('review_binding', saved)
            output = request('/api/jobs/' + args.job + '/review', {
                'decision': args.decision, 'source': 'current_cindy_conversation',
                'reviewer': args.reviewer, 'notes': args.notes_file.read_text(encoding='utf-8'),
                'full_loop_observed': args.full_loop_observed, 'review_binding': binding,
                'original_and_modules_viewed': args.original_and_modules_viewed,
                'observations': json.loads(args.observations_file.read_text(encoding='utf-8')),
            })
        else:
            output = request('/api/jobs/' + args.job)
        output['page_url'] = args.base_url.rstrip('/') + '/?job=' + output['job_id']
        from src.gates.human_preview import review_ready_label
        output['review_label'] = review_ready_label(output['page_url'])
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 1 if output.get('status') == 'failed' else 0
    except urllib.error.HTTPError as exc:
        try:
            error = json.loads(exc.read())
        except (ValueError, UnicodeError):
            error = {'message': f'本机 Studio HTTP {exc.code}'}
        print(json.dumps({'ok': False, 'http_status': exc.code, 'error': error}, ensure_ascii=False, indent=2))
        return 1
    except (OSError, ValueError, urllib.error.URLError) as exc:
        print(json.dumps({'ok': False, 'message': str(exc), 'submitted_again': False}, ensure_ascii=False, indent=2))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
