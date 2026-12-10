"""Compile Canvas material binding candidates using existing typed rig rules.

This is not Studio intake or visual approval. Preview mode records placement
warnings; formal export requires a separate explicit human signoff.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from src.gates.review_binding import resolve_evidence_path, read_evidence_rgba
from src.studio.module_contract import (validate_module_contract, MODULE_RULE_VERSION, BODY_ROLES,
                                        validate_hidden_attachment_region)
from src.studio.vision_schema import VisionReviewRequired, rasterize_polygons
from .canvas_layer_parts import read_material_crop_mask
from .module_rig import (_bone, _topological, _validate_rig_mask_placement, smooth_sharp_centerline, validate_module_rig_spec)

PART_CLASSES = {
    'hardware': '硬件', 'regular': '常规部件', 'soft': '软组织', 'effect': '特效',
}


def classify_part(role, motion_type):
    if role == 'effect_group':
        return 'effect'
    if role in ('weapon', 'armor', 'prop', 'pet'):
        return 'hardware'
    if motion_type == 'soft':
        return 'soft'
    return 'regular'


def _integrated_sway_weapon_modules(modules, connections):
    """General-rig rigid weapons swaying under an integrated grip host."""
    from src.studio.module_contract import is_integrated_grip_host
    by_id = {m['id']: m for m in modules}
    eligible = {}
    for row in connections:
        if row.get('type') != 'grip':
            continue
        host = by_id.get(row['a'])
        weapon = by_id.get(row['b'])
        if (host is not None and weapon is not None
                and is_integrated_grip_host(host.get('role'), host.get('motion'))
                and weapon.get('parent') == host['id'] and weapon.get('role') == 'weapon'
                and weapon.get('motion_type') == 'rigid' and weapon.get('motion') == 'sway'):
            eligible[weapon['id']] = weapon
    return eligible


def detect_planted_weapons(modules, connections, piece_alphas, *,
                           pose_type, general_rig, shape):
    """Geometric ground-contact detection for integrated sway weapons.

    A rigid sway weapon whose visible lowest end rests on static ground evidence
    (a static module such as ground shadow or planted feet) cannot rotate around
    its grip without tearing the silhouette. Such weapons get a static plant
    bone at the contact tip; the pin lives purely in vertex weights, so baking
    and motion calibration can never lift or slide the tip. Returns
    {module_id: {"tip": [x, y], "bottom": int, "band_px": int}} in canvas pixels.

    Sub-visible alpha fringe (<=32) is ignored: anti-aliased or compressed
    residue can trail far below the real silhouette and must never define the
    contact end.
    """
    if not general_rig or pose_type != 'grounded':
        return {}, None
    candidates = _integrated_sway_weapon_modules(modules, connections)
    if not candidates:
        return {}, None
    module_support = {}
    module_pieces = {}
    for name, alpha in piece_alphas.items():
        mid = alpha[1]
        support = alpha[0] > 32
        module_pieces.setdefault(mid, []).append((name, support))
        if mid in module_support:
            module_support[mid] |= support
        else:
            module_support[mid] = support.copy()
    evidence = np.zeros(shape, bool)
    for m in modules:
        if m['id'] in candidates:
            continue
        # Only genuine ground-contact roles count as evidence: a static pet,
        # prop or decoration hovering near the weapon end must never pin it.
        if (m.get('role') in ('ground', 'lower_body')
                and (m.get('motion_type') == 'static' or m.get('motion') == 'static')
                and m['id'] in module_support):
            support = module_support[m['id']]
            if m.get('role') == 'lower_body':
                # Only the planted-feet strip at the very bottom of the static
                # lower body is ground evidence. A free weapon end resting near
                # the mid-shin or thigh must never be mistaken for ground contact.
                rows = support.any(axis=1)
                if not rows.any():
                    continue
                ys_all = np.nonzero(rows)[0]
                foot_ceiling = int(ys_all.max() - (ys_all.max() - ys_all.min() + 1) * 0.12)
                support = support & (np.arange(shape[0])[:, None] > foot_ceiling)
            evidence |= support
    if not evidence.any():
        return {}, None
    import cv2
    h, w = shape
    # Contact uses only a small adjacency kernel: true ground contact means the
    # weapon end either overlaps or sits within a few pixels of the evidence.
    # A large radius would drag the measured tip centroid far off the real
    # contact patch and ground weapons merely passing near the feet.
    reach = max(2, round(h * 0.0015))
    dilated = cv2.dilate(evidence.astype(np.uint8), np.ones((reach * 2 + 1,) * 2, np.uint8)).astype(bool)
    found = {}
    for mid in candidates:
        mask = module_support.get(mid)
        if mask is None or not mask.any():
            continue
        rows = mask.any(axis=1)
        bottom = int(np.nonzero(rows)[0].max())
        band_px = max(8, round(h * 0.003))
        band = mask & (np.arange(h)[:, None] >= bottom - band_px)
        count = int(band.sum())
        if count < 8:
            continue
        overlap_mask = evidence & band
        near_mask = dilated & band
        contact = int(near_mask.sum())
        if contact * 2 < count:
            continue
        # The planted tip is the centroid of true overlap pixels when they exist;
        # otherwise the small-kernel adjacency pixels. Never the large-radius
        # dilation footprint.
        contact_mask = overlap_mask if overlap_mask.any() else near_mask
        ys, xs = np.nonzero(contact_mask)
        found[mid] = {'tip': [round(float(xs.mean()), 2), round(float(ys.mean()), 2)],
                      'bottom': bottom, 'band_px': band_px}
    return found, dilated


def _effect_scale_axes(edges, alpha_layers):
    """An outward scale preserves support only along monotone rays to its anchor."""
    axes = []
    for axis, low, high, channel in ((1, 'left', 'right', 'sx'), (0, 'top', 'bottom', 'sy')):
        if (low in edges) == (high in edges):
            continue
        safe = all(np.all(np.diff(alpha.astype(np.int16), axis=axis) * (1 if high in edges else -1) >= 0)
                   for alpha in alpha_layers)
        if safe:
            axes.append(channel)
    return axes


def compile_canvas_layer_bindings(parts_dir, plan, out_dir, *, evidence_root,
                                  character="canvas_layers", strict_placement=True, motion_floor_required=False):
    """Create a new, explicit binding candidate. Never infer or move joint points."""
    import base64
    advisory_notes = {}
    placement_warnings = []
    allowed = {'pose_type', 'anatomy', 'modules', 'connections', 'uncertainties',
               'occlusions', 'input_issues', 'boundary_refinements', 'plan_mode', 'motion_tuning_evidence',
               'general_rig'}
    if not isinstance(plan, dict) or set(plan) - allowed:
        raise ValueError('Canvas binding plan contains unsupported fields')
    general_rig = plan.get('general_rig', False)
    if type(general_rig) is not bool:
        raise ValueError('general_rig must be a boolean')
    # Strict callers keep their original rejection behavior. Preview callers
    # retain declarations as advisories without executing completion requests.
    if not isinstance(plan.get('occlusions', []), list):
        raise ValueError('occlusions must be a list')
    for key in ('input_issues', 'boundary_refinements'):
        value = plan.get(key, [])
        if not isinstance(value, list):
            raise ValueError(key + ' must be a list')
        if value and not strict_placement:
            advisory_notes[key] = copy.deepcopy(value)
        elif value:
            raise VisionReviewRequired('Canvas绑定候选尚未支持声明 ' + key + '；保留原输入待审，不丢弃后继续。')
    root = Path(evidence_root).resolve()
    manifest_path = resolve_evidence_path(Path(parts_dir) / 'parts.json', root=root)
    pdir = manifest_path.parent
    manifest_bytes = manifest_path.read_bytes(); material = json.loads(manifest_bytes)
    if material.get('materialMode') != 'canvas_layers':
        raise ValueError('Expected independent Canvas layer parts')
    w, h = material['canvas']
    original = resolve_evidence_path(material['originalSource'], root=root)
    if hashlib.sha256(original.read_bytes()).hexdigest() != material['originalSourceSHA256']:
        raise ValueError('Original source changed after materialization')
    setup, _, _ = read_evidence_rgba(material['source'], material['sourceSHA256'], (w, h), root=root)
    if strict_placement and plan.get('pose_type') != 'airborne':
        raise VisionReviewRequired('Canvas绑定候选当前仅验证浮空主链；站立足锚须完成专门接入，不自动降级。')
    if any((strict_placement and c.get('type') == 'foot_anchor') or
           (c.get('hidden_by') and c.get('type') != 'attachment')
           for c in plan.get('connections', [])):
        raise VisionReviewRequired('Canvas绑定候选不假冒足锚或隐藏关节验证。')
    modules = copy.deepcopy(plan.get('modules', []))
    by_id = {m['id']: m for m in modules}
    if len(by_id) != len(modules):
        raise ValueError('Duplicate Canvas module')
    labels = {module['id']: module.pop('label', None) for module in modules}
    for m in modules:
        if m.get('pieces'):
            raise ValueError('Layer pieces come from the material manifest, not replacement masks')
        m['pieces'] = []
    arrays, paths, hashes, alphas, layer_hashes = {}, {}, {}, {}, {}
    module_masks = {mid: np.zeros((h, w), bool) for mid in by_id}
    for part in material['parts']:
        mid, name = part['moduleId'], part['name']
        if mid not in by_id or name in arrays:
            raise ValueError('Missing module or duplicate layer piece')
        m = by_id[mid]
        grounded_anchor = (not strict_placement and plan.get('pose_type') == 'grounded'
                           and m.get('role') in ('foot', 'lower_body', 'ground') and m.get('motion_type') == 'static'
                           and part['kind'] == 'rigid')
        if m.get('parent') != part['parent'] or (m.get('motion_type') != part['kind'] and not grounded_anchor):
            raise ValueError('Binding cannot change material module parent or motion kind')
        if not np.allclose(np.asarray(m['pivot']) * [w, h], part['pivot'], atol=1e-5, rtol=0):
            raise ValueError('Binding cannot silently move the declared material pivot')
        layer = part['canvasLayer']
        _, _, rgba = read_evidence_rgba(layer['image'], layer['sha256'], (w, h), root=root)
        mask = read_material_crop_mask(part, rgba, parts_dir=pdir)
        arrays[name] = mask; module_masks[mid] |= mask
        alphas[name] = rgba[..., 3].copy(); layer_hashes[name] = layer['sha256']
        buf = io.BytesIO(); Image.fromarray(mask.astype('uint8')*255).save(buf, format='PNG')
        raw = buf.getvalue(); hashes[name] = hashlib.sha256(raw).hexdigest()
        m['pieces'].append({'id': name, 'draw_order': part['drawOrder'],
                            'mask_png_base64': base64.b64encode(raw).decode(), 'mask_sha256': hashes[name]})
    declared_occlusions = copy.deepcopy(plan.get('occlusions', []))
    if not strict_placement and declared_occlusions:
        advisory_notes['occlusions'] = copy.deepcopy(declared_occlusions)
        # Layers already contain their material. Do not execute legacy completion
        # requests here; retain them verbatim as unresolved preview advisories.
        for oc in declared_occlusions:
            if oc.get('completion', 'none') != 'none':
                oc['completion'] = 'none'
                for key in ('provided', 'completion_polygons', 'derive_band'):
                    oc.pop(key, None)
    contract = validate_module_contract({
        'version': 2, 'input_sha256': material['sourceSHA256'], 'image_size': [w, h],
        'coord_mode': 'normalized', 'pose_type': plan.get('pose_type'), 'anatomy': plan.get('anatomy'),
        'plan_mode': plan.get('plan_mode', 'standard'),
        'modules': modules, 'connections': copy.deepcopy(plan.get('connections', [])),
        'occlusions': declared_occlusions, 'uncertainties': plan.get('uncertainties', []),
    }, input_sha256=material['sourceSHA256'], image_size=(w, h), material_mode='canvas_layers',
        allow_partial_preview=motion_floor_required and not strict_placement, general_rig=general_rig)
    modules = _topological(contract['modules'])
    body = np.zeros((h, w), bool)
    for m in modules:
        if m['role'] in BODY_ROLES: body |= module_masks[m['id']]
    ys = np.nonzero(body)[0]; body_h = float(ys.max()-ys.min()+1) if len(ys) else float(h)
    referenced = {(ref['front'], ref['back']) for c in contract['connections']
                  for ref in c.get('hidden_by', [])}
    target_arrays, occlusion_rows = {}, []
    for oc in contract['occlusions']:
        pair = (oc['front'], oc['back'])
        if not strict_placement and pair not in referenced:
            continue
        if pair not in referenced or oc['completion'] != 'none':
            raise VisionReviewRequired('Canvas occlusions当前仅支持隐藏附件引用的none声明，不能丢弃其他补全语义。')
        front, back = pair
        zone = rasterize_polygons(oc['polygons'], w, h)
        missing = zone & ~arrays[back]
        if not missing.any() or (missing & (alphas[front] == 0)).any():
            if strict_placement:
                raise VisionReviewRequired('显式隐藏附件域有静止未遮区域，不能裁掉缺口后授权。')
            placement_warnings.append({'occlusion': list(pair), 'message': '显式隐藏附件域有静止未遮区域，预览待人眼验收。'})
        target_arrays[pair] = missing
        occlusion_rows.append({'front': front, 'back': back, 'completionMode': 'none',
            'polygons': [[[x*w, y*h] for x, y in polygon] for polygon in oc['polygons']],
            'frontLayerSHA256': layer_hashes[front], 'backLayerSHA256': layer_hashes[back],
            'sourceHiddenTargetRegistration': 'canvas-parent-absence-and-declared-foreground',
            'hiddenAttachment': True, 'sourceInputSHA256': material['sourceSHA256']})
    attachment_support = {}
    for c in contract['connections']:
        if not c.get('hidden_by'): continue
        target = [target_arrays[(ref['front'], ref['back'])] for ref in c['hidden_by']]
        try:
            attachment_support[c['id']] = validate_hidden_attachment_region(
                module_masks[c['a']], target, [c['point'][0]*w, c['point'][1]*h])
        except VisionReviewRequired as exc:
            if strict_placement: raise
            placement_warnings.append({'connection': c['id'], 'message': str(exc)})
    if strict_placement:
        try:
            _validate_rig_mask_placement(modules, contract['connections'], module_masks, w, h, body_h,
                                         hidden_attachment_support=attachment_support)
        except VisionReviewRequired as exc:
            from src.studio.connection_diagnostics import inspect_canvas_connections
            exc.code = 'CONNECTION_REVIEW_REQUIRED'
            exc.details = {'connection_diagnostics': inspect_canvas_connections(pdir, plan, evidence_root=root),
                           'next_action': 'canvas_handoff workflow inspect; source-based planning before repair'}
            raise
    else:
        # Check modules and connections separately so all warnings survive,
        # while original pivots, parent relationships and motion stay intact.
        for module in modules:
            try:
                _validate_rig_mask_placement([module], [], module_masks, w, h, body_h)
            except VisionReviewRequired as exc:
                placement_warnings.append({'module': module['id'], 'message': str(exc)})
        for connection in contract['connections']:
            try:
                _validate_rig_mask_placement([], [connection], module_masks, w, h, body_h,
                                             hidden_attachment_support=attachment_support)
            except VisionReviewRequired as exc:
                placement_warnings.append({'connection': connection['id'], 'message': str(exc)})
    out = Path(out_dir).absolute()
    out.resolve().relative_to(root)
    if out.exists() or out.is_symlink(): raise ValueError('Use a new binding directory')
    out.mkdir(parents=True)
    for name, mask in arrays.items():
        path = out / (name + '-support.png'); Image.fromarray(mask.astype('uint8')*255).save(path)
        paths[name] = str(path)
    for index, oc in enumerate(occlusion_rows):
        path = out / ('hidden-attachment-'+str(index)+'.png')
        Image.fromarray(target_arrays[(oc['front'], oc['back'])].astype('uint8')*255).save(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        for key in ('sourceHiddenTargetMask', 'remainingHiddenMask'):
            oc[key] = str(path); oc[key+'SHA256'] = digest
    def point(p): return [round(p[0]*w, 5), round(p[1]*h, 5)]
    drift_margins = {}
    if general_rig:
        import cv2
        static_opaque = np.zeros((h, w), dtype=bool)
        ordered = sorted((p for p in material['parts'] if p.get('enabled', True)), key=lambda row: row['drawOrder'])
        occupancy = np.zeros((h, w), np.uint16)
        for part in ordered:
            occupancy += arrays[part['name']]
        for part in ordered:
            name = part['name']
            owner = by_id[part['moduleId']]
            if owner.get('parent') is None and owner['motion_type'] == 'static':
                static_opaque |= alphas[name] == 255
            elif owner.get('parent') is None and owner['role'] == 'effect_group':
                mask = arrays[name]
                if static_opaque.any():
                    distance = cv2.distanceTransform(np.pad(static_opaque.astype(np.uint8), 1),
                                                     cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
                    drift_margins[name] = max(0., float(distance[mask].min()) - 1.)
                # A truly detached island can also translate in empty space. The
                # viewport and all other setup layers bound the allowed sweep.
                clear = occupancy == mask.astype(np.uint16)
                if np.all(clear[mask]):
                    distance = cv2.distanceTransform(np.pad(np.uint8(clear), 1),
                                                     cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
                    drift_margins[name] = max(drift_margins.get(name, 0.), float(distance[mask].min()) - 1.)
    bones = [{'name': 'root', 'pos': [w/2., float(h)], 'role': 'root'}]
    chains, skin, projection, centerline_warnings = {}, {}, [], []
    piece_modules = {part['name']: part['moduleId'] for part in material['parts'] if part.get('enabled', True)}
    planted, planted_evidence = detect_planted_weapons(
        modules, contract['connections'],
        {name: (alphas[name], piece_modules[name]) for name in alphas if name in piece_modules},
        pose_type=contract['pose_type'], general_rig=general_rig,
        shape=(h, w))
    for mid, info in planted.items():
        bones.append({'name': _bone(mid) + '_plant', 'parent': 'root', 'pos': list(info['tip'])})
    from .module_rig import soft_parent_chain_bone
    chain_pts_px = {}
    module_index = {m['id']: m for m in modules}
    smoothed_pts = {}
    for m in modules:
        if m['motion_type'] == 'soft':
            pts = [point(p) for p in m['centerline']]
            pts, _kink = smooth_sharp_centerline(pts)
            smoothed_pts[m['id']] = pts
            from .build_rig import resample_polyline
            chain_pts_px[m['id']] = resample_polyline(pts, len(pts) - 1)
    for m in modules:
        mid, driver = m['id'], _bone(m['id']); pos = point(m['pivot']); soft = []
        category = classify_part(m['role'], m['motion_type'])
        mask = module_masks[mid]
        edges = ([name for name, line in (
            ('left', mask[:, 0]), ('right', mask[:, -1]), ('top', mask[0]), ('bottom', mask[-1])
        ) if line.any()] if general_rig and category == 'effect' else [])
        if edges:
            pos = [0. if 'left' in edges else float(w) if 'right' in edges else pos[0],
                   0. if 'top' in edges else float(h) if 'bottom' in edges else pos[1]]
        if m['parent'] and not edges:
            parent_bone = soft_parent_chain_bone(module_index, mid, pos, chain_pts_px=chain_pts_px)
        else:
            parent_bone = 'root'
        bones.append({'name': driver, 'parent': parent_bone,
                      'pos': pos, 'role': m['role']})
        if m['motion_type'] == 'soft' and not (general_rig and category == 'effect'):
            cname = 'bend_'+mid; pts = [point(p) for p in m['centerline']]
            pts, kink_warn = smooth_sharp_centerline(pts)
            if kink_warn is not None:
                centerline_warnings.append({'module': mid, **kink_warn})
            chains[cname] = {'parent': driver, 'pts': pts, 'count': len(pts)-1}
            soft = [cname+str(i+1) for i in range(len(pts)-1)]
        names = [p['id'] for p in m['pieces']]
        planted_info = planted.get(mid)
        for name in names:
            item = ({'type': 'mesh', 'recipe': 'chain', 'chain': 'bend_'+mid,
                     'cell': max(8, min(24, round(body_h/80)))} if soft else {'type': 'region', 'bone': driver})
            if planted_info is not None and not soft:
                piece_support = alphas[name] > 32
                piece_rows = piece_support.any(axis=1)
                reaches_tip = piece_rows.any() and int(np.nonzero(piece_rows)[0].max()) >= planted_info['bottom'] - planted_info['band_px']
                if reaches_tip:
                    # The piece itself must actually rest on ground evidence at
                    # its own bottom end. A low but free-dangling side piece of
                    # the same weapon stays a rigid region.
                    window = piece_support & (np.arange(h)[:, None] >= planted_info['bottom'] - planted_info['band_px'])
                    window_count = int(window.sum())
                    contact = int((planted_evidence & window).sum())
                    reaches_tip = window_count >= 8 and contact >= 4 and contact * 2 >= window_count
                if reaches_tip:
                    item = {'type': 'mesh', 'recipe': 'planted', 'bone': driver,
                            'plant_bone': driver + '_plant', 'pivot': list(pos), 'tip': list(planted_info['tip']),
                            'cell': max(8, min(24, round(body_h/80)))}
            skin[name] = {**item, 'module_id': mid, 'piece_id': name, 'semantic_role': m['role']}
        planted_names = [name for name in names if skin.get(name, {}).get('recipe') == 'planted']
        row = {'id': mid, 'role': m['role'], 'shape': 'soft' if soft else 'rigid',
               'parent': None if edges else m['parent'],
               'bone': driver, 'pivot': pos, 'pieces': names, 'visibleMasks': [paths[n] for n in names],
               'maskSemantics': 'independent_layer_support_not_exclusive_source_ownership',
               'motion': 'static' if m['motion_type'] == 'static' else 'required', 'motionProfile': m['motion'], 'motionType': m['motion_type'],
               'softBones': soft, 'motion_scale': m.get('motion_scale', 1.), 'confidence': m['confidence'], 'side': m.get('side')}
        if planted_names:
            row['plantBone'] = driver + '_plant'
            row['plantTip'] = list(planted_info['tip'])
            row['plantedParts'] = sorted(planted_names)
        if m.get('static_reason'): row['staticReason'] = m['static_reason']
        label = labels.get(mid)
        if isinstance(label, str) and label.strip(): row['label'] = label.strip()[:60]
        if soft: row['centerline'] = [point(p) for p in m['centerline']]
        if m.get('locked_root') and row['parent'] is not None: row['lockedRoot'] = True
        if general_rig:
            row['partClass'] = category
            row['frameEdges'] = edges
            if category == 'effect':
                active_alpha = [alphas[part['name']] for part in material['parts']
                                if part['name'] in names and part.get('enabled', True)]
                if edges and active_alpha:
                    row['effectScaleAxes'] = _effect_scale_axes(edges, active_alpha)
                elif not m.get('parent') and active_alpha:
                    active_names = {part['name'] for part in material['parts']
                                    if part['name'] in names and part.get('enabled', True)}
                    row['effectDriftMarginPx'] = min(drift_margins.get(name, 0.) for name in active_names)
        projection.append(row)
    contacts, ik = [], []
    by_bone = {b["name"]: b for b in bones}
    for c in contract['connections']:
        contact = {'id': c['id'], 'type': c['type'], **{side: {
            'module': c[side], 'piece': next(m for m in projection if m['id']==c[side])['pieces'][0],
            'point': point(c['point'])} for side in ('a', 'b')}}
        if c['type'] == 'foot_anchor':
            upper, lower = c['chain']; b = c['b']
            up, low, target = by_bone[_bone(upper)], by_bone[_bone(lower)], by_bone[_bone(b)]
            up['aim'], low['aim'] = low['pos'], target['pos']
            if min(math.dist(up['pos'], low['pos']), math.dist(low['pos'], target['pos'])) < 1.0:
                raise VisionReviewRequired('刚体足锚肢段退化，不能生成足锚。')
            ik.append({'name': 'contact_'+c['id'], 'bones': [_bone(upper), _bone(lower)], 'target': _bone(b)})
            contact.update(type='foot', world=point(c['point']), chain=[_bone(upper), _bone(lower)])
            contact['a'] = {'module': lower, 'piece': next(m for m in projection if m['id'] == lower)['pieces'][0],
                            'point': point(c['point'])}
        if c.get('hidden_by'): contact['hiddenBy'] = copy.deepcopy(c['hidden_by'])
        contacts.append(contact)
    projected = {'sourceVersion': 2, 'version': 1, 'ruleVersion': MODULE_RULE_VERSION,
        'materialMode': 'canvas_layers', 'planMode': contract.get('plan_mode', 'standard'), 'productionIntakeReady': False, 'exportAllowed': False,
        'sourceSHA256': material['sourceSHA256'], 'originalSourceSHA256': material['originalSourceSHA256'],
        'canvas': [w, h], 'modules': projection, 'requiredModules': list(by_id), 'contacts': contacts,
        'occlusions': occlusion_rows, 'visibleMaskSHA256': hashes,
        'partsJsonSHA256': hashlib.sha256(manifest_bytes).hexdigest(),
        'semanticFidelity': 'pending_original_art_and_full_loop_review',
        'advisoryNotes': advisory_notes}
    if general_rig:
        projected['generalRig'] = True
    rig = {'character': character, 'duration': 8., 'fps': 30, 'key_step': .125,
           'origin': [w/2., float(h)], 'body_height_px': body_h, 'pose_type': contract['pose_type'],
           'bones': bones, 'chains': chains, 'skin': skin, 'ik': ik,
           'placementWarnings': placement_warnings, 'centerlineWarnings': centerline_warnings,
           'moduleContract': projected, 'preserve_visual_joints': True}
    validate_module_rig_spec(rig)
    if motion_floor_required:
        from src.gates.motion_floor import _source_inventory, motion_structure_issues
        active = {part['name'] for part in material['parts'] if part.get('enabled', True)}
        issues = motion_structure_issues(rig, [module for module in projection if active.intersection(module['pieces'])],
                                        _source_inventory(material['originalSourceSHA256']))
        if issues and strict_placement:
            raise VisionReviewRequired('必需动作结构未齐：' + '、'.join(issue['part'] for issue in issues))
        projected['motionFloorVersion'] = 'structured-screen-motion-v1'
    (out/'rig-spec.json').write_text(json.dumps(rig, ensure_ascii=False, indent=2))
    return rig
