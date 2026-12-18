"""Bind explicit visual acceptance to current files; no Host identity is fabricated."""
from __future__ import annotations

import hashlib
from contextlib import nullcontext
from datetime import datetime
import io
import json
import os
from pathlib import Path
from typing import Any, Dict, Union

from PIL import Image


class ExportApprovalError(ValueError):
    code = "EXPORT_APPROVAL_REQUIRED"
    retryable = False


def legacy_p4_batch_lock(batch_id, item):
    from .motion_floor import motion_floor_batch_id
    return (batch_id == motion_floor_batch_id() and item.get('locked') is True
            and str(item.get('character')) in {f'{number:02d}' for number in range(1, 10)}
            and item.get('locked_revision') is None)


def validate_batch_lock_metadata(batch_id, item, job):
    legacy = legacy_p4_batch_lock(batch_id, item)
    rig_versions = (item.get('locked_rig_version'), job.get('locked_rig_version'), job.get('rig_build_count'))
    revisions = (item.get('locked_revision'), job.get('locked_revision'), job.get('canvas_revision'))
    if (item.get('locked') is not True or job.get('locked') is not True or not item.get('job_id')
            or item['job_id'] != job.get('job_id') or any(type(value) is not int or value <= 0 for value in rig_versions)
            or len(set(rig_versions)) != 1):
        raise ValueError('locked batch item and job rig version do not agree')
    if job.get('batch_lock_owner') is not None and job['batch_lock_owner'] != [batch_id, item.get('item_id')]:
        raise ValueError('lock belongs to a different batch item')
    if job.get('canvas_mode'):
        checked_revisions = revisions[1:] if legacy else revisions
        if any(type(value) is not int or value <= 0 for value in checked_revisions) or len(set(checked_revisions)) != 1:
            raise ValueError('locked Canvas revisions do not agree')
    elif legacy or any(value is not None for value in revisions):
        raise ValueError('non-Canvas lock has an unexpected Canvas revision')
    batch_time = datetime.fromisoformat(item['locked_at'])
    job_time = datetime.fromisoformat(job['locked_at'])
    if batch_time.utcoffset() is None or job_time.utcoffset() is None:
        raise ValueError('lock timestamp lacks a timezone')
    if batch_time != job_time and (not legacy or abs((batch_time-job_time).total_seconds()) > 1):
        raise ValueError('batch item and job refer to different lock events')
    return legacy


def _reference_profile(name):
    from .motion_floor import REFERENCE
    return json.loads(REFERENCE.read_text(encoding='utf-8'))['profiles'][name]


def _comparison_binding(revision):
    root = revision/'rig'
    build = resolve_evidence_path('rig-build-report.json', root=root)
    build_data = build.read_bytes()
    spine = resolve_evidence_path(json.loads(build_data)['spineFile'], root=root)
    spine_data = spine.read_bytes()
    images = sorted({slot['attachment'] for slot in json.loads(spine_data)['slots']})
    return {'job': revision.parent.name, 'revision': revision.name,
            'build': hashlib.sha256(build_data).hexdigest(), 'rig': hashlib.sha256(spine_data).hexdigest(),
            'textures': {name: hashlib.sha256(resolve_evidence_path('images/'+name+'.png', root=root).read_bytes()).hexdigest()
                         for name in images}}


def verify_reference_comparison(revision):
    revision = Path(revision).resolve()
    try:
        record = json.loads(resolve_evidence_path('reference-comparison.json', root=revision).read_bytes())
        movie = resolve_evidence_path('reference-comparison.mp4', root=revision)
        build = json.loads(resolve_evidence_path('rig/rig-build-report.json', root=revision).read_bytes())
        preview = resolve_evidence_path(build['character']+'-preview-dark.mp4', root=revision)
        if (record['contract_sha256'] != _reference_profile(record['reference'])['source_sha256']
                or record['binding'] != _comparison_binding(revision)
                or record['preview_sha256'] != hashlib.sha256(preview.read_bytes()).hexdigest()
                or record['movie_sha256'] != hashlib.sha256(movie.read_bytes()).hexdigest()
                or movie.stat().st_size == 0):
            raise ValueError('comparison revision or file mismatch')
        return movie
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ExportApprovalError('缺少绑定当前版本的官网并排对比视频，请先生成并观看。') from exc


def verified_comparison_record(revision):
    """Return the verified comparison as a package-inclusion record, or None.

    The record anchors the exact verified bytes (path + sha + reference name);
    the exporter re-hashes before copying, so a swapped file can never ride
    along under a stale receipt.
    """
    try:
        movie = verify_reference_comparison(revision)
    except ExportApprovalError:
        return None
    receipt = json.loads((Path(revision).resolve() / 'reference-comparison.json').read_bytes())
    return {'path': str(movie), 'sha256': hashlib.sha256(movie.read_bytes()).hexdigest(),
            'reference': receipt.get('reference')}


def rebind_reference_comparison(source, destination):
    """Re-issue a copied comparison receipt against its new revision identity.

    The receipt binds the exact job/revision directory it was created in, so
    copying it verbatim into a registered review job can never verify. When
    the source receipt still validates at the source — same binding, same
    bytes — the comparison content is proven untampered and the re-issued
    receipt simply re-anchors those exact digests to the copy's own identity.
    A source receipt that no longer verifies is not re-issued at all: the
    registration then carries no comparison, and the reviewer must generate
    and watch a fresh one. Returns True when a valid receipt was re-issued.
    """
    source = Path(source).resolve()
    destination = Path(destination).resolve()
    movie = destination / 'reference-comparison.mp4'
    receipt = destination / 'reference-comparison.json'
    try:
        verify_reference_comparison(source)
    except ExportApprovalError:
        movie.unlink(missing_ok=True)
        receipt.unlink(missing_ok=True)
        return False
    try:
        record = json.loads((source / 'reference-comparison.json').read_bytes())
        build = json.loads((destination / 'rig' / 'rig-build-report.json').read_bytes())
        preview = destination / (build['character'] + '-preview-dark.mp4')
        # The copy must be byte-identical to what the source receipt bound:
        # the reviewer watched exactly those bytes. A re-issued receipt may
        # only update the job/revision identity — never re-anchor different
        # content, or a corrupted copy would silently inherit the approval.
        if (hashlib.sha256(movie.read_bytes()).hexdigest() != record['movie_sha256']
                or hashlib.sha256(preview.read_bytes()).hexdigest() != record['preview_sha256']):
            raise ValueError('comparison content differs from the source receipt')
        binding = _comparison_binding(destination)
        source_binding = record['binding']
        for key in ('build', 'rig'):
            if binding.get(key) != source_binding.get(key):
                raise ValueError('rig content differs from the source receipt')
        if binding.get('textures') != source_binding.get('textures'):
            raise ValueError('texture content differs from the source receipt')
        payload = {'binding': binding,
                   'reference': record['reference'],
                   'contract_sha256': record['contract_sha256'],
                   'preview_sha256': record['preview_sha256'],
                   'movie_sha256': record['movie_sha256']}
        pending = receipt.with_suffix('.tmp')
        pending.write_text(json.dumps(payload), encoding='utf-8')
        os.replace(pending, receipt)
        verify_reference_comparison(destination)
        return True
    except (OSError, KeyError, TypeError, ValueError, ExportApprovalError):
        receipt.unlink(missing_ok=True)
        movie.unlink(missing_ok=True)
        return False


def create_reference_comparison(revision, reference, *, publish_guard=None):
    import os
    import subprocess
    from src.render.renderer import find_ffmpeg
    from .motion_floor import REFERENCE
    revision = Path(revision).resolve()
    root = REFERENCE.parents[2]
    profile = _reference_profile(reference)
    official = resolve_evidence_path(profile['file'], root=root)
    if hashlib.sha256(official.read_bytes()).hexdigest() != profile['source_sha256']:
        raise ExportApprovalError('官网参考视频字节不符，请恢复合同对应的原始文件。')
    binding = _comparison_binding(revision)
    build = json.loads((revision/'rig/rig-build-report.json').read_text(encoding='utf-8'))
    preview = resolve_evidence_path(build['character']+'-preview-dark.mp4', root=revision)
    preview_digest = hashlib.sha256(preview.read_bytes()).hexdigest()
    preview_report = json.loads((revision/'preview-diagnostics.json').read_bytes())
    if (preview_report.get('motion_evidence_sha256') or {}).get('preview_dark') != preview_digest:
        raise ExportApprovalError('当前预览没有匹配的生成摘要，请重新生成后再制作并排视频。')
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise ExportApprovalError('找不到用于生成并排预览的 FFmpeg。')
    movie = revision/'reference-comparison.mp4'
    temporary = revision/'reference-comparison.tmp.mp4'
    receipt = revision/'reference-comparison.json'
    pending = revision/'reference-comparison.tmp.json'
    panel = 'scale=480:640:force_original_aspect_ratio=decrease,pad=480:640:(ow-iw)/2:(oh-ih)/2:color=0x111111,setsar=1,fps=30,setpts=PTS-STARTPTS'
    try:
        subprocess.run([ffmpeg, '-v', 'error', '-y', '-i', str(preview), '-i', str(official),
                        '-filter_complex', f'[0:v]{panel}[ours];[1:v]crop=iw/2:ih:0:0,{panel}[ref];[ours][ref]hstack=shortest=1',
                        '-t', '8', '-an', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(temporary)],
                       check=True, capture_output=True, timeout=120)
        if binding != _comparison_binding(revision) or preview_digest != hashlib.sha256(preview.read_bytes()).hexdigest():
            raise ExportApprovalError('生成对比时动画版本已变化。')
        pending.write_text(json.dumps({'binding': binding, 'reference': reference, 'contract_sha256': profile['source_sha256'],
                                       'preview_sha256': preview_digest,
                                       'movie_sha256': hashlib.sha256(temporary.read_bytes()).hexdigest()}), encoding='utf-8')
        with publish_guard() if publish_guard else nullcontext():
            os.replace(temporary, movie)
            os.replace(pending, receipt)
            return verify_reference_comparison(revision)
    finally:
        temporary.unlink(missing_ok=True)
        pending.unlink(missing_ok=True)


VISUAL_DIMENSIONS = ("semanticCompleteness", "rigidShape", "softDeformation", "contactsOcclusion", "loopAppearance")


def resolve_evidence_path(value: Union[str, Path], *, root: Union[str, Path],
                          base: Union[str, Path, None] = None) -> Path:
    """Resolve before reading; absolute in-task paths are valid, escapes are not."""
    boundary=Path(root).resolve()
    if not isinstance(value,(str,Path)) or not str(value).strip():
        raise ExportApprovalError('验收证据路径缺失。')
    path=Path(value)
    if '..' in path.parts:
        raise ExportApprovalError('验收证据路径不能包含父目录跳转。')
    candidate=path if path.is_absolute() else Path(base or boundary)/path
    try:
        resolved=candidate.resolve(strict=True)
        resolved.relative_to(boundary)
    except (OSError,ValueError,RuntimeError) as exc:
        raise ExportApprovalError('验收证据缺失或越过当前任务证据根。') from exc
    if not resolved.is_file():raise ExportApprovalError('验收证据不是文件。')
    return resolved


def read_evidence_mask(value, expected_sha, size, *, root, base=None):
    """Hash and decode the same bounded PNG bytes, never silently resize."""
    import numpy as np
    path=resolve_evidence_path(value,root=root,base=base)
    with path.open('rb') as stream:raw=stream.read(12*1024*1024+1)
    actual=hashlib.sha256(raw).hexdigest()
    if not expected_sha or actual!=expected_sha:
        raise ExportApprovalError('验收证据掩码摘要变化，请重新审计与复核。')
    if len(raw)>12*1024*1024 or not raw.startswith(bytes([137,80,78,71,13,10,26,10])):
        raise ExportApprovalError('验收证据必须是有界PNG。')
    try:
        with Image.open(io.BytesIO(raw)) as image:
            if image.format!='PNG' or image.mode not in ('L','1') or image.size!=tuple(size):
                raise ExportApprovalError('验收证据格式或尺寸与当前画布不一致。')
            array=np.asarray(image.convert('L'))
            if not np.isin(array,[0,255]).all():raise ExportApprovalError('验收证据不是二值掩码。')
    except (OSError,ValueError) as exc:
        raise ExportApprovalError('无法读取当前验收证据PNG。') from exc
    return path,actual,array>0


def read_evidence_rgba(value, expected_sha, size, *, root, base=None):
    import numpy as np
    path=resolve_evidence_path(value,root=root,base=base)
    with path.open('rb') as stream:raw=stream.read(24*1024*1024+1)
    sha=hashlib.sha256(raw).hexdigest()
    if len(raw)>24*1024*1024 or not expected_sha or sha!=expected_sha:
        raise ExportApprovalError('Canvas材质字节或摘要变化。')
    with Image.open(io.BytesIO(raw)) as image:
        if image.format!='PNG' or image.mode!='RGBA' or image.size!=tuple(size):
            raise ExportApprovalError('Canvas材质格式/尺寸变化。')
        array=np.asarray(image,dtype=np.uint8).copy()
    return path,sha,array


def _bind_contract_evidence(rdir, build, normalized, source_alpha=None):
    """Bind and recheck external masks inside the caller's job, not a report path."""
    import numpy as np
    from src.studio.vision_schema import rasterize_polygons
    contract=build['moduleContract'];size=tuple(normalized['image_size'])
    if tuple(contract.get('canvas',()))!=size:raise ExportApprovalError('验收画布不匹配。')
    root=rdir.parent;hashes={};visible={};hidden={}
    def read(value,sha):
        path,actual,mask=read_evidence_mask(value,sha,size,root=root,base=root)
        hashes['task-evidence/'+path.relative_to(root).as_posix()]=actual
        return mask
    for module in contract.get('modules',[]):
        names=module.get('pieces') or [];paths=module.get('visibleMasks') or []
        if len(names)!=len(paths):raise ExportApprovalError('可见证据清单不完整。')
        for name,path in zip(names,paths):
            visible[name]=read(path,contract.get('visibleMaskSHA256',{}).get(name))
    occlusions=contract.get('occlusions') or []
    provided_backs={'piece_'+oc['back'] for oc in normalized['occlusions'] if oc['completion']=='provided'}
    for oc in occlusions:
        if oc.get('hiddenMask'):
            back=oc['back'];mask=read(oc['hiddenMask'],contract.get('hiddenMaskSHA256',{}).get(back))
            hidden[back]=hidden.get(back,np.zeros(mask.shape,bool))|mask
        if oc.get('providedImage'):
            if oc['back'] not in provided_backs:raise ExportApprovalError('Canvas材质没有原合同声明。')
            path,sha,_=read_evidence_rgba(oc['providedImage'],oc.get('providedImageSHA256'),size,root=root,base=root)
            hashes['task-evidence/'+path.relative_to(root).as_posix()]=sha
    source_pieces={'piece_'+p['id']:p for m in normalized['modules'] for p in m['pieces']}
    source_pairs={('piece_'+o['front'],'piece_'+o['back']):o for o in normalized['occlusions']}
    seen=set()
    expected_provided={}
    for oc in occlusions:
        if oc.get('autoSeamUnderlap'):continue
        pair=(oc.get('front'),oc.get('back'))
        if pair not in source_pairs or pair in seen:raise ExportApprovalError('遮挡证据与原合同引用不一致。')
        seen.add(pair);front,back=pair;original=source_pairs[pair]
        if oc.get('completionMode')!=original['completion']:raise ExportApprovalError('补全类型与原合同不一致。')
        if front not in visible or back not in visible:raise ExportApprovalError('遮挡可见证据缺失。')
        expected=rasterize_polygons(original['polygons'],*size)&visible[front]&~visible[back]
        piece=source_pieces[back]
        if not piece.get('mask_png_base64'):
            expected &= rasterize_polygons(piece['polygons'],*size)
        if original['completion']=='provided':
            from src.mivo.canvas_assets import decode_canvas_completion
            supplied=decode_canvas_completion(original['provided'],image_size=size,input_sha256=normalized['input_sha256'])
            if source_alpha is None:raise ExportApprovalError('Canvas材质缺少原图alpha核对。')
            fill_zone=rasterize_polygons(original.get('completion_polygons') or original['polygons'],*size)
            take=expected&fill_zone&(source_alpha==255)&(supplied[...,3]>0)
            expected_provided.setdefault(back,np.zeros_like(supplied))[take]=supplied[take]
        target=read(oc.get('sourceHiddenTargetMask',''),oc.get('sourceHiddenTargetMaskSHA256'))
        remaining=read(oc.get('remainingHiddenMask',''),oc.get('remainingHiddenMaskSHA256'))
        expected_remaining=target&~hidden.get(back,np.zeros(target.shape,bool))
        if (oc.get('sourceHiddenTargetRegistration')!='original-back-claim-and-occlusion-and-visible-front'
                or not np.array_equal(target,expected) or not np.array_equal(remaining,expected_remaining)
                or oc.get('remainingHiddenPixels')!=int(remaining.sum())):
            raise ExportApprovalError('当前遮挡掩码内容与合同目标/剩余域不一致，旧审核失效。')
    if seen!=set(source_pairs):raise ExportApprovalError('原合同遮挡证据未完整登记。')
    for back,expected in expected_provided.items():
        refs=[o for o in occlusions if o['back']==back and o.get('providedImage')]
        if not refs:raise ExportApprovalError('Canvas材质未进入构建证据。')
        for oc in refs:
            _,_,actual=read_evidence_rgba(oc['providedImage'],oc.get('providedImageSHA256'),size,root=root,base=root)
            if not np.array_equal(actual,expected):raise ExportApprovalError('Canvas回接材质与原合同不一致。')
    return hashes


def module_review_binding(job_dir: Union[str, Path], contract: Dict[str, Any]) -> Dict[str, str]:
    """Bind the existing pre-animation confirmation to actual inspection images."""
    from src.studio.module_contract import contract_fingerprint
    directory = Path(job_dir).resolve()
    source_path = resolve_evidence_path('matted.png',root=directory)
    analysis_path = resolve_evidence_path('vision/vision.json',root=directory)
    source_sha = hashlib.sha256(source_path.read_bytes()).hexdigest()
    analysis_sha = hashlib.sha256(analysis_path.read_bytes()).hexdigest()
    manifest_path = resolve_evidence_path('review-modules/module-review.json',root=directory)
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    contract_sha = contract_fingerprint(contract)
    if (manifest.get('source_sha256') != source_sha or source_sha != contract.get('input_sha256')
            or manifest.get('analysis_sha256') != analysis_sha or manifest.get('contract_sha256') != contract_sha):
        raise ExportApprovalError('模块对照与当前输入或规划不一致，请重新生成对照并检查。')
    hashes = {}
    for module in contract['modules']:
        for suffix in ('-visible.png', '-comparison.jpg'):
            path = resolve_evidence_path(manifest_path.parent / (module['id'] + suffix),root=directory)
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    hashes[manifest_path.name] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    return {'input_sha256': source_sha, 'analysis_sha256': analysis_sha,
            'contract_sha256': contract_sha, 'inspection_sha256': _digest(hashes)}


def validate_module_review(evidence: Dict[str, Any], binding: Dict[str, str], contract: Dict[str, Any]) -> None:
    if (not isinstance(evidence, dict) or evidence.get('binding') != binding
            or evidence.get('source') not in ('current_cindy_conversation', 'user_ui')
            or not isinstance(evidence.get('reviewer'), str) or not evidence['reviewer'].strip()
            or evidence.get('original_and_modules_viewed') is not True):
        raise ExportApprovalError('生成前请在同一次绑定确认中记录当前原图和完整模块对照的实际观察。')
    observations = evidence.get('modules')
    if not isinstance(observations, dict) or set(observations) != {m['id'] for m in contract['modules']}:
        raise ExportApprovalError('每个完整模块都需要实际观察记录，不能以零漏覆盖替代。')
    for item in observations.values():
        if (not isinstance(item, dict) or item.get('status') != 'pass'
                or not isinstance(item.get('notes'), str) or not item['notes'].strip()):
            raise ExportApprovalError('模块仍有缺失、失败或待审观察，请先修正完整归属再生成动画。')


def validate_visual_evidence(evidence: Dict[str, Any], contract: Dict[str, Any], *, decision: str) -> None:
    """Validate explicit observation scope, not an assertion that software watched the image."""
    observations = evidence.get("observations")
    if not isinstance(observations, dict) or set(observations) != set(VISUAL_DIMENSIONS):
        raise ExportApprovalError("视觉复核需要完整的五项观察：语义边缘、保形、柔性、接触补全、循环观感。")
    soft_present = any(m.get("motion_type") == "soft" for m in contract.get("modules", []))
    contacts_present = bool(contract.get("connections") or contract.get("occlusions"))
    for key in VISUAL_DIMENSIONS:
        item = observations[key]
        if (not isinstance(item, dict) or item.get("status") not in ("pass", "fail", "pending", "not_applicable")
                or not isinstance(item.get("notes"), str) or not item["notes"].strip()):
            raise ExportApprovalError("每项视觉观察都需要状态和具体依据。")
        if item["status"] == "not_applicable" and not (
                key == "softDeformation" and not soft_present
                or key == "contactsOcclusion" and not contacts_present):
            raise ExportApprovalError("适用的视觉项目不能标记为不适用。")
        if decision == "pass" and item["status"] not in ("pass", "not_applicable"):
            raise ExportApprovalError("仍有失败或待审的视觉子项，不能记录整体通过。")
    if decision == "pass" and (evidence.get("original_and_modules_viewed") is not True
                                or evidence.get("full_loop_observed") is not True):
        raise ExportApprovalError("通过前必须实际对照原图与分件图，并检查原速完整循环。")


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def _actual_review_context(rig_dir: Union[str, Path], *, source_image: Union[str, Path],
                           analysis_file: Union[str, Path], job_id: str):
    """One checked byte snapshot supplies both binding and visual-plan validation."""
    from src.studio.module_contract import contract_fingerprint, validate_module_contract
    from .module_quality import RULES_VERSION
    rdir = Path(rig_dir).resolve()
    root = rdir.parent
    # rglob does not descend directory symlinks. Reject them (and file/broken
    # links) BEFORE is_file filtering or any artifact reads, so a renderer's
    # images subtree cannot silently disappear from the approval digest.
    artifacts=[];directories=[rdir]
    try:
        while directories:
            directory=directories.pop()
            if directory.is_symlink():
                raise ExportApprovalError('rig内不能使用文件或目录符号链接作为验收产物。')
            directory.resolve(strict=True).relative_to(rdir)
            for path in directory.iterdir():
                if path.is_symlink():
                    raise ExportApprovalError('rig内不能使用文件或目录符号链接作为验收产物。')
                path.resolve(strict=True).relative_to(rdir)
                artifacts.append(path)
                if path.is_dir():directories.append(path)
    except (OSError,ValueError) as exc:
        if isinstance(exc,ExportApprovalError):raise
        raise ExportApprovalError('rig目录不完整或解析后越过验收根。') from exc
    artifacts.sort()
    source = resolve_evidence_path(source_image, root=root, base=root)
    plan_path = resolve_evidence_path(analysis_file, root=root, base=root)
    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes)
    if not job_id or plan.get("job_id") != job_id:
        raise ExportApprovalError("模块规划与复核任务身份不匹配。")
    source_bytes = source.read_bytes()
    source_sha = hashlib.sha256(source_bytes).hexdigest()
    with Image.open(io.BytesIO(source_bytes)) as image:
        size = image.size
        if any(o.get('completion')=='provided' for o in plan.get('occlusions',[])):
            import numpy as np
            source_alpha=np.asarray(image.convert('RGBA'))[...,3].copy()
        else:source_alpha=None
    normalized = validate_module_contract(plan, input_sha256=source_sha, image_size=size)
    build_path = resolve_evidence_path(rdir / 'rig-build-report.json', root=rdir)
    build = json.loads(build_path.read_text(encoding="utf-8"))
    contract = build.get("moduleContract") or {}
    if (contract.get("sourceVersion") != 2 or contract.get("sourceSHA256") != source_sha
            or contract.get("contractSHA256") != contract_fingerprint(normalized)):
        raise ExportApprovalError("生成骨架与当前原图或完整模块规划不一致。")
    spine = resolve_evidence_path(build.get("spineFile", ""), root=rdir, base=rdir)
    if not spine.is_file() or not spine.name.endswith(".spine.json"):
        raise ExportApprovalError("当前骨架文件不存在。")
    spine_bytes=spine.read_bytes()
    skeleton=json.loads(spine_bytes)
    # Bind the paths the native renderer actually consumes as well as the tree:
    # an absolute skeleton.images or escaping attachment name must not evade
    # the symlink check by referring to an external directory directly.
    image_reference=skeleton.get('skeleton',{}).get('images','./images/')
    if not isinstance(image_reference,str) or '..' in Path(image_reference).parts:
        raise ExportApprovalError('贴图目录引用非法或包含父目录跳转。')
    try:
        image_dir=(rdir/image_reference).resolve(strict=True)
        image_dir.relative_to(rdir)
    except (OSError,ValueError,RuntimeError) as exc:
        raise ExportApprovalError('贴图目录缺失或越过rig验收根。') from exc
    if not image_dir.is_dir():raise ExportApprovalError('贴图引用不是目录。')
    for slot in skeleton.get('slots',[]):
        attachment=slot.get('attachment')
        if not isinstance(attachment,str) or not attachment:
            raise ExportApprovalError('当前绘制slot缺少有效贴图引用。')
        resolve_evidence_path(image_dir/(attachment+'.png'),root=rdir)
    hashes = _bind_contract_evidence(rdir,build,normalized,source_alpha)
    source_relative = source.relative_to(root).as_posix()
    analysis_relative = plan_path.relative_to(root).as_posix()
    analysis_sha = hashlib.sha256(plan_bytes).hexdigest()
    hashes['task-input/source/'+source_relative] = source_sha
    hashes['task-input/analysis/'+analysis_relative] = analysis_sha
    for path in artifacts:
        if path.is_symlink():
            raise ExportApprovalError('rig符号链接已变化，旧验收失效。')
        if not path.is_file() or not (path.name.endswith(".spine.json") or path.suffix.lower() == ".png"
                                      or path.name == "rig-build-report.json"):
            continue
        checked = resolve_evidence_path(path, root=rdir)
        data=spine_bytes if checked==spine else checked.read_bytes()
        hashes[str(path.relative_to(rdir))] = hashlib.sha256(data).hexdigest()
    return {"job_id": job_id, "input_sha256": source_sha,
            "analysis_sha256": analysis_sha,
            "source_relative_path": source_relative, "analysis_relative_path": analysis_relative,
            "artifact_sha256": _digest(hashes), "qc_rules_version": RULES_VERSION}, normalized


def actual_review_binding(rig_dir: Union[str, Path], *, source_image: Union[str, Path],
                         analysis_file: Union[str, Path], job_id: str) -> Dict[str, str]:
    """Bind controlled task-relative input/evidence locations and their bytes."""
    return _actual_review_context(rig_dir, source_image=source_image,
                                  analysis_file=analysis_file, job_id=job_id)[0]


def require_passed_rigidity(report):
    """Human override needs an explicit rigidity pass, not a missing field."""
    checks = ((report.get('quality') or {}).get('bindingMotion') or {}).get('checks') or {}
    candidates = [checks.get('rigidity'), checks.get('rigid'),
                  (report.get('structuralChecks') or {}).get('weapon_rigidity')]
    passed = False
    for check in candidates:
        if check is None:
            continue
        if not isinstance(check, dict) or not (
                check.get('status') in ('pass', 'fail') or isinstance(check.get('passed'), bool)):
            raise ExportApprovalError('刚体结构缺少通过证据，不能以人工签收覆盖。')
        if check.get('status') == 'fail' or check.get('passed') is False:
            raise ExportApprovalError('刚体结构明确失败，不能以人工签收覆盖。')
        if check.get('status') == 'pass' or check.get('passed') is True:
            passed = True
    if not passed:
        raise ExportApprovalError('刚体结构缺少通过证据，不能以人工签收覆盖。')


def verify_preview_material_source(policy):
    if (not isinstance(policy, dict) or policy.get('passed') is not True
            or not isinstance(policy.get('canvas_layers'), list)
            or not isinstance(policy.get('canvas_intake_evidence'), dict)):
        raise ExportApprovalError('本版缺少通过的分层来源校验，请重新生成预览。')
    evidence = policy['canvas_intake_evidence']
    if not policy['canvas_layers'] and not evidence:
        return
    reports = [Path(path) for path in evidence if Path(path).name == 'import-report.json']
    if not reports:
        # A pure artist-PSD intake never goes through the Canvas handoff, so
        # no import-report.json lands inside the evidence digest map. Its
        # preparation writes one at the intake root that anchors the same
        # file family; discover it by walking up from the evidence files and
        # accept it as the intake evidence anchor. Content digests still bind
        # every byte — the report only answers the provenance question.
        candidates = []
        for path in evidence:
            current = Path(path).parent
            while True:
                if (current / 'import-report.json').is_file():
                    candidates.append(current / 'import-report.json')
                    break
                if current.parent == current:
                    break
                current = current.parent
        if candidates:
            # A legitimately split intake drops every evidence file under one
            # preparation root. Multiple distinct roots or no shared ancestor
            # at all is a hand-assembled fake: fail closed rather than anchor
            # on whichever report was found first.
            roots = {candidate.parent for candidate in candidates}
            if len(roots) == 1:
                reports = [candidates[0]]
                evidence = dict(evidence, **{str(candidates[0]): _stream_sha256(candidates[0])})
    if not reports:
        raise ExportApprovalError('回件缺少已通过的入库证据。')
    for path, digest in evidence.items():
        target = Path(path)
        directory = next((report.parent for report in reports if target.is_relative_to(report.parent)), None)
        if directory is not None and any((directory / marker).exists()
                                         for marker in ('CANVAS_IMPORT_PENDING', 'CANVAS_IMPORT_FAILED')):
            raise ExportApprovalError('画布回件入库状态不再有效。')
        # Evidence files inside an import-report directory are additionally
        # path-bound to it; evidence produced by later pipeline rounds (repair
        # originals, connected-owner textures, final intake assets) is anchored
        # by content digest alone, which is the tamper-evident guarantee either
        # way — a digest mismatch fails closed regardless of location.
        root = directory if directory is not None else target.parent
        if not target.is_absolute():
            raise ExportApprovalError('画布回件入库状态不再有效。')
        checked = resolve_evidence_path(target, root=root)
        if _stream_sha256(checked) != digest:
            raise ExportApprovalError('画布回件入库证据已改变，请重新生成预览。')


def _stream_sha256(path):
    """Content digest of any size: real artist PSDs run to hundreds of MB,
    so verification streams in chunks instead of capping the read."""
    state = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            state.update(chunk)
    return state.hexdigest()


def _ensure_user_signoff(rdir, signoff_path, health_report_path=None):
    """Explicit human acceptance overrides advisory QC, not broken artifacts."""
    try:
        signoff = json.loads(Path(signoff_path).read_text(encoding="utf-8"))
        if (signoff.get("decision") != "pass" or not any(
                isinstance(signoff.get(key), str) and signoff[key].strip()
                for key in ("user_quote", "reviewer"))):
            raise ExportApprovalError("人工签收必须明确 pass 并有用户原话或验收人。")
        build = json.loads((rdir / "rig-build-report.json").read_text(encoding="utf-8"))
        override = signoff.get("human_override") is True
        if override:
            spine = json.loads((rdir / build["spineFile"]).read_text(encoding="utf-8"))
            images = rdir / "images"
            required = {slot.get("attachment") for slot in spine.get("slots") or [] if slot.get("attachment")}
            if not required or not spine.get("bones"):
                raise ExportApprovalError("骨架或贴图清单为空。")
            for name in required:
                with (images / (name + ".png")).open("rb") as stream:
                    if stream.read(8) != b"\x89PNG\r\n\x1a\n":
                        raise ExportApprovalError("人工签收或骨架/贴图/基础检查文件缺失、不可读。")
        preview_path = rdir.parent / 'preview-diagnostics.json'
        preview = json.loads(preview_path.read_bytes()) if preview_path.is_file() else {}
        # Motion-floor amplitude is canonical L2 yellow (merged stage-1
        # contract): it can never block export — it is disclosed in the
        # package. Other gate verdicts are canonical too: only H1-H5 reds
        # block, and the rest check below already implements H1 through the
        # shared verdict with its documented sign-off exception chain.
        motion_floor_disclosure = None
        if ((build.get('moduleContract') or {}).get('generalRig')
                and (preview.get('motion_floor') or {}).get('status') == 'fail'):
            motion_floor_disclosure = {
                'code': 'motion_floor_below_reference',
                'detail': '动作幅度低于官网参考底线（motion_floor=fail），按用户已签收导出',
            }
        # Reference comparison is no longer a hard condition for signoff or
        # export (motion floor is canonical L2 yellow): a valid bound video
        # rides along in the package; without one the export discloses that
        # the user accepted the animation directly. What never relaxed is
        # integrity: a signoff that anchors a comparison sha must match the
        # exact verified artifact, and the revision binding is unchanged.
        motion_floor_active = bool((build.get('moduleContract') or {}).get('motionFloorVersion')
                                   or preview.get('motion_floor') is not None)
        comparison_record = None
        comparison_missing = False
        comparison_record = verified_comparison_record(rdir.parent)
        if signoff.get('reference_comparison_sha256') is not None:
            if (comparison_record is None
                    or signoff.get('reference_comparison_sha256') != comparison_record['sha256']):
                raise ExportApprovalError('签收后的官网并排视频已变，不能按旧签收导出。')
        elif motion_floor_active and comparison_record is None:
            comparison_missing = True
        # Non-override legacy signoffs that anchored a comparison sha must
        # also prove it matches the verified artifact bytes — override
        # signoffs skip comparison entirely by design.
        if not override and signoff.get('reference_comparison_sha256') is not None:
            movie = verify_reference_comparison(rdir.parent)
            if signoff.get('reference_comparison_sha256') != hashlib.sha256(movie.read_bytes()).hexdigest():
                raise ExportApprovalError('签收后的官网并排视频已变，不能按旧签收导出。')
        if motion_floor_active and not override:
            observed_keys = ['full_loop_observed', 'original_and_modules_viewed']
            if signoff.get('reference_comparison_sha256') is not None:
                observed_keys.append('reference_comparison_observed')
            if any(signoff.get(key) is not True for key in observed_keys):
                raise ExportApprovalError('签收须包含同版的完整循环与原画观看声明。')
        spine = json.loads((rdir / build["spineFile"]).read_text(encoding="utf-8"))
        images = rdir / "images"
        required = {slot["attachment"] for slot in spine["slots"]}
        if not required or not spine.get("bones"):
            raise ExportApprovalError("骨架或贴图清单为空。")
        for name in required:
            with Image.open(images / (name + ".png")) as image:
                image.verify()
        report_path = Path(health_report_path) if health_report_path else rdir / "health-report.json"
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
        rest_exception = None
        if override or (build.get('moduleContract') or {}).get('materialMode') == 'canvas_layers':
            policy = (preview.get('cleanup') or {}).get('material_source_policy') or {}
            source_gate = (report.get('hardGates') or {}).get('material_source') or {}
            if source_gate.get('passed') is not True:
                raise ExportApprovalError('本版缺少通过的分层来源校验，不能使用旧签收导出。')
            verify_preview_material_source(policy)
        if report_path.exists():
            # Unified rest judgment (merged-plan rule): the export gate and
            # the H1 hard gate share ONE canonical per-chain verdict instead
            # of trusting a stored boolean written under an older rule. Canvas
            # chains are decided by the three coverage counters alone (their
            # informational maxRGBA never blocks export); PSD chains keep
            # strict byte-exactness. The stored health-report boolean is
            # advisory history only.
            rest = report.get("hardGates", {}).get("rest_diff")
            rest_exception = None
            if (build.get('moduleContract') or {}).get('materialMode') == 'canvas_layers':
                from src.gates.contract import rest_fidelity_verdict
                verdict = rest_fidelity_verdict(preview)
                if not verdict['pass']:
                    # The user signed this exact artifact with the machine
                    # findings visible (human_override): export is allowed as
                    # a documented sign-off exception. The artifact binding is
                    # the signoff revision/rig_version itself — a canvas-rN
                    # directory is immutable evidence, and any byte change in
                    # the intake chain already fails the digest checks above
                    # fail-closed. Anything but an explicit override blocks.
                    machine = signoff.get('machine_findings') or {}
                    warnings = machine.get('warnings') or []
                    known_rest_deficiency = (
                        (machine.get('review_gates') or {}).get('original_rest') is False
                        or any('original_rest' in str(w) for w in warnings))
                    if not (signoff.get('human_override') is True and known_rest_deficiency):
                        raise ExportApprovalError(
                            "静帧重组未达标且无签收覆盖，不能导出（缺项：{}）。".format(
                                verdict['chain'] + '链 rest fidelity'))
                    rest_exception = {
                        'kind': 'rest_fidelity',
                        'detail': '静帧重组覆盖计数未达标（rgbOnlyDeviationPx={}），按用户已签收例外导出'.format(
                            (verdict.get('metrics') or {}).get('rgb_deviation_px')),
                        'metrics': verdict.get('metrics') or {},
                        'signoff_revision': signoff.get('revision'),
                        'signoff_rig_version': signoff.get('rig_version'),
                    }
            elif not isinstance(rest, dict) or rest.get("passed") is not True:
                raise ExportApprovalError("rest_diff 缺失或失败，不能以人工签收覆盖基础结构错误。")
            if (override and (build.get('moduleContract') or {}).get('materialMode') == 'canvas_layers'
                    and rest_exception is None
                    and (not isinstance(rest, dict) or rest.get("passed") is not True)):
                # Override signoffs waive machine findings, never structural
                # evidence: a stored hard rest_diff failure is a broken-artifact
                # fact in that channel — even when the recomputed coverage
                # counters are clean, an explicit failure written by the
                # pipeline must never be silently exported under an override.
                # Missing the row entirely is equally disqualifying. Normal
                # (non-override) signoffs keep the canonical counters verdict:
                # a stale stored boolean never decides for them.
                raise ExportApprovalError("rest_diff 缺失或失败，不能以人工签收覆盖基础结构错误。")
            # Exact-artifact bindings (after the rest verdict above so an
            # undocumented rest deficiency is named first): the signoff must
            # bind the spine bytes it was committed against, and it must name
            # the exact canvas-rN revision under export. Both are what keep a
            # documented exception from silently following a changed artifact.
            if override:
                # spine_sha256 is a strengthening binding written by current
                # commit paths; legacy override signoffs without it stay
                # exportable on the revision binding alone, but a recorded
                # hash that no longer matches must never export.
                recorded = signoff.get('spine_sha256')
                if isinstance(recorded, str) and recorded:
                    actual = hashlib.sha256((rdir / build['spineFile']).read_bytes()).hexdigest()
                    if recorded != actual:
                        raise ExportApprovalError('签收后的骨架已变化，请重新签收。')
            if ((motion_floor_active or override) and rdir.parent.name.startswith('canvas-r')
                    and rdir.parent.name != f"canvas-r{signoff.get('revision')}"):
                raise ExportApprovalError('签收须绑定当前预览版本。')
            if override:
                require_passed_rigidity(report)
            else:
                checks = report.get("quality", {}).get("bindingMotion", {}).get("checks", {})
                rigid_checks = [checks.get("rigidity"), checks.get("rigid"),
                                report.get("structuralChecks", {}).get("weapon_rigidity")]
                for check in rigid_checks:
                    if isinstance(check, dict) and (check.get("status") == "fail" or check.get("passed") is False):
                        raise ExportApprovalError("刚体结构明确失败，不能以人工签收覆盖。")
            # Canonical hard gates beyond H1 (already decided above with its
            # documented sign-off exception chain): H2 ownership and H4 motion
            # reds block export. H5 is a produce-time export-contract gate —
            # at export time the spine payload itself is loaded and verified
            # structurally right here (slots, bones, decodable textures), so
            # its diagnostics-based heuristic is not re-litigated. H4's
            # rigid-shape subcheck overlaps the rigid check above and both
            # stay — the contract verdict is the single computation, the
            # legacy rigid row is belt-and-suspenders over older health files.
            try:
                from src.gates.contract import evaluate as _evaluate_contract
                _verdict = _evaluate_contract(preview)
                for _gate, _row in (_verdict.get('hard') or {}).items():
                    if _gate in ('H1_rest_fidelity', 'H5_export_contract') or _row.get('pass') is not False:
                        continue
                    raise ExportApprovalError(
                        "硬性门禁 {} 未通过，不能以人工签收覆盖。".format(_gate))
            except ImportError:
                pass
        # Preserve all machine findings. Human release is a separate decision.
        authorization = {
            "basis": "human_override" if override else "explicit_user_signoff", "exportAllowed": True,
            "signoffPath": str(Path(signoff_path).resolve()),
            "materialMode": (build.get("moduleContract") or {}).get("materialMode", "source_sliced")}
        if override:
            authorization["machineFindings"] = signoff.get("machine_findings")
        if rest_exception is not None:
            authorization['signoffExceptions'] = [rest_exception]
        if comparison_record is not None:
            # The package carries the verified comparison when one exists.
            authorization['referenceComparison'] = comparison_record
        # Canonical L2 disclosure set: everything yellow the package must carry
        # so nothing is silently dropped. H1 rest exceptions keep their own
        # channel above; the disclosure list never contains blocking items.
        disclosures = []
        if motion_floor_disclosure is not None:
            disclosures.append(motion_floor_disclosure)
        if comparison_missing:
            disclosures.append({
                'code': 'reference_comparison_not_performed',
                'detail': '未做官网并排对比，用户已直接验收动画',
            })
        try:
            from src.studio.signoff_recheck import export_disclosures
            disclosures.extend(export_disclosures(preview))
        except Exception:
            # Disclosure collection must never block or corrupt the export
            # decision itself; an unreadable diagnostics payload is already
            # handled fail-closed by the gates above.
            pass
        if disclosures:
            authorization['gateDisclosures'] = disclosures
        return {**report, "userSignoff": signoff, "exportAuthorization": authorization}
    except ExportApprovalError:
        raise
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ExportApprovalError("人工签收或骨架/贴图/基础检查文件缺失、不可读。") from exc


def ensure_export_approved(rig_dir: Union[str, Path], *,
                           health_report_path: Union[str, Path, None] = None,
                           user_signoff_path: Union[str, Path, None] = None) -> Dict[str, Any]:
    """Public exporter gate; a stored boolean without an exact explicit review is insufficient."""
    from .module_quality import recompute_quality, RULES_VERSION
    rdir = Path(rig_dir).resolve()
    if user_signoff_path is not None:
        return _ensure_user_signoff(rdir, user_signoff_path, health_report_path)
    try:
        build_path = rdir / 'rig-build-report.json'
        if build_path.exists():
            build_path = resolve_evidence_path(build_path, root=rdir)
            build = json.loads(build_path.read_text(encoding='utf-8'))
            if (build.get('moduleContract') or {}).get('materialMode') == 'canvas_layers':
                raise ExportApprovalError('Canvas独立层绑定候选尚未接入完整质量与视觉验收，不能正式导出。')
        report_path = resolve_evidence_path(
            health_report_path if health_report_path is not None else rdir / "health-report.json",
            root=rdir.parent, base=rdir.parent)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        q = report.get("quality") or {}
        if q.get("rulesVersion") != RULES_VERSION:
            raise ExportApprovalError("QC规则版本已变化，请按当前规则重新检查并复核，旧确认不能导出。")
        if q.get("contractApplicable") is not True:
            raise ExportApprovalError("旧诊断产物没有完整模块 V2 验收，不能导出为合格工程。")
        visual = q.get("visual") or {}
        evidence = visual.get("evidence") or {}
        paths = evidence.get("paths") or {}
        expected = evidence.get("review_binding") or {}
        # Re-read external evidence before trusting serialized audit states.
        # Geometry need not rerun here, but stale/moved/replaced masks must not
        # survive a current binding check or a forged updated file SHA alone.
        if all(paths.get(k) for k in ('source_image','analysis_file')) and expected.get('job_id'):
            current, checked_plan = _actual_review_context(rdir, source_image=paths["source_image"],
                analysis_file=paths["analysis_file"], job_id=expected["job_id"])
            if current != expected:
                raise ExportApprovalError("原图、规划或动画证据文件已变化，旧视觉通过已失效。")
        else:
            raise ExportApprovalError("缺少当前原图、规划和验收证据绑定。")
        # Recompute from component states rather than trusting serialized exportAllowed.
        recompute_quality(report)
        if report["quality"]["overall"].get("exportAllowed") is not True:
            raise ExportApprovalError("完整模块的输入、绑定、机器与视觉项目尚未全部通过。")
        visual = q.get("visual") or {}
        evidence = visual.get("evidence") or {}
        if (evidence.get("source") not in ("user_ui", "current_cindy_conversation")
                or evidence.get("full_loop_observed") is not True
                or not evidence.get("reviewer") or not evidence.get("notes")):
            raise ExportApprovalError("缺少明确的完整循环视觉复核记录。")
        validate_visual_evidence(evidence, checked_plan, decision="pass")
    except ExportApprovalError:
        raise
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ExportApprovalError("验收记录缺失或无法与当前真实文件核对，不能导出。") from exc
    return report
