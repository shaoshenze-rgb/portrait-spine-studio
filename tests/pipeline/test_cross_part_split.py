"""Generic cross-body component split: geometry-only reassignment unit tests."""
import unittest

import numpy as np
from PIL import Image

from src.pipeline.cross_part_split import (MAJORITY_OVERLAP, analyze_piece, extract_child,
                                           partition_piece, split_plan)

SIZE = (512, 512)


def canvas():
    return np.zeros((512, 512, 4), np.uint8)


def block(rgba, x, y, w, h, alpha=255, rgb=(200, 30, 40)):
    tile = rgba[y:y + h, x:x + w]
    tile[..., 0] = rgb[0]
    tile[..., 1] = rgb[1]
    tile[..., 2] = rgb[2]
    tile[..., 3] = alpha
    return rgba


def make_loader(images):
    return lambda name: images[name]


class SplitPlanTest(unittest.TestCase):
    def test_multi_module_layer_splits_correctly(self):
        # fx piece carries three disconnected strokes: one on module 'front',
        # one on module 'rear', one isolated in empty air. The two overlapping
        # strokes must reassign; the isolated one keeps the original module.
        fx = canvas()
        block(fx, 100, 100, 40, 40)   # sits on 'front'
        block(fx, 300, 300, 40, 40)   # sits on 'rear'
        block(fx, 480, 30, 20, 20)    # open air -> keeps own module
        front = canvas()
        block(front, 90, 90, 80, 80)
        rear = canvas()
        block(rear, 290, 290, 80, 80)
        images = {'fx': fx, 'front': front, 'rear': rear}
        alpha = {name: img[..., 3] > 0 for name, img in images.items()}
        assignments = {'fx': 'torso', 'front': 'front', 'rear': 'rear'}
        plan = split_plan(alpha, make_loader(images), assignments, size=SIZE)
        self.assertIn('fx', plan)
        groups = plan['fx']
        self.assertEqual(set(groups), {'front', 'rear', 'torso'})
        # The open-air stroke stays with the original module.
        self.assertTrue(groups['torso'][30:50, 480:500].any())
        self.assertFalse(groups['torso'][100:140, 100:140].any())
        self.assertTrue(groups['front'][100:140, 100:140].all())
        self.assertTrue(groups['rear'][300:340, 300:340].all())

    def test_single_object_piece_untouched(self):
        # One solid body piece: many small protrusions may connect into one
        # significant component; nothing can reassign, strict no-op.
        body = canvas()
        block(body, 100, 100, 200, 200)
        images = {'body': body}
        alpha = {'body': body[..., 3] > 0}
        plan = split_plan(alpha, make_loader(images), {'body': 'torso'}, size=SIZE)
        self.assertEqual(plan, {})

    def test_component_overlapping_own_module_mostly_keeps_assignment(self):
        # A two-component piece whose second island is entirely INSIDE its own
        # module's other pieces must never split away.
        piece = canvas()
        block(piece, 100, 100, 40, 40)
        block(piece, 200, 200, 40, 40)
        sibling = canvas()
        block(sibling, 180, 180, 90, 90)  # own-module sibling covers island 2
        images = {'piece': piece, 'sibling': sibling}
        alpha = {name: img[..., 3] > 0 for name, img in images.items()}
        assignments = {'piece': 'torso', 'sibling': 'torso'}
        plan = split_plan(alpha, make_loader(images), assignments, size=SIZE)
        self.assertEqual(plan, {})

    def test_pixel_exact_partition(self):
        fx = canvas()
        block(fx, 100, 100, 40, 40, alpha=255)
        block(fx, 300, 300, 40, 40, alpha=255)
        # Faint fringe pixels (alpha 1-2) must partition exactly too.
        fx[160, 100] = (9, 9, 9, 1)
        fx[160, 101] = (9, 9, 9, 2)
        front = canvas()
        block(front, 90, 90, 90, 90)
        rear = canvas()
        block(rear, 290, 290, 90, 90)
        images = {'fx': fx, 'front': front, 'rear': rear}
        alpha = {name: img[..., 3] > 0 for name, img in images.items()}
        plan = split_plan(alpha, make_loader(images),
                          {'fx': 'torso', 'front': 'front', 'rear': 'rear'}, size=SIZE)
        groups = plan['fx']
        union = np.zeros((512, 512), bool)
        for mask in groups.values():
            self.assertFalse((union & mask).any(), 'groups must be disjoint')
            union |= mask
        np.testing.assert_array_equal(union, fx[..., 3] > 0)
        # Byte-exact child extraction: parent bytes inside, zero outside.
        merged = np.zeros_like(fx)
        for mask in groups.values():
            child = extract_child(fx, mask)
            self.assertFalse((child[~mask] != 0).any())
            merged |= child
        present = fx[..., 3] > 0
        np.testing.assert_array_equal(merged[present], fx[present])
        self.assertFalse((merged[~present] != 0).any())

    def test_small_specks_do_not_cause_splits(self):
        # A dominant body stroke plus a handful of tiny dust specks on another
        # module: the specks merge into the nearest significant component and
        # the piece stays whole.
        piece = canvas()
        block(piece, 100, 100, 60, 60)
        # 2x2 and 1x1 dust specks far away on 'other': below the scale-aware
        # absolute floor (8px at this 512px fixture size) AND below 0.5% of
        # the piece — both speck tests pass, so they must never seed a split.
        block(piece, 300, 300, 2, 2)
        block(piece, 340, 340, 1, 1)
        other = canvas()
        block(other, 290, 290, 90, 90)
        images = {'piece': piece, 'other': other}
        alpha = {name: img[..., 3] > 0 for name, img in images.items()}
        plan = split_plan(alpha, make_loader(images),
                          {'piece': 'torso', 'other': 'other'}, size=SIZE)
        self.assertEqual(plan, {})

    def test_medium_stroke_is_significant(self):
        # A stroke >= 0.5% of the piece pixels (relative test passes) counts
        # significant even though tiny in absolute pixels: it must reassign.
        piece = canvas()
        block(piece, 100, 100, 60, 60)  # 3600 px dominant
        block(piece, 300, 300, 6, 6)    # 36 px = 1% of piece -> significant
        other = canvas()
        block(other, 290, 290, 90, 90)
        images = {'piece': piece, 'other': other}
        alpha = {name: img[..., 3] > 0 for name, img in images.items()}
        plan = split_plan(alpha, make_loader(images),
                          {'piece': 'torso', 'other': 'other'}, size=SIZE)
        self.assertIn('piece', plan)
        self.assertIn('other', plan['piece'])

    def test_no_predominant_overlap_keeps_original(self):
        # Two real islands, neither overlapping any other module (open-air
        # scatter): reassigning would be invention, the piece stays whole.
        piece = canvas()
        block(piece, 100, 100, 40, 40)
        block(piece, 300, 300, 40, 40)
        distant = canvas()
        block(distant, 60, 420, 40, 40)
        images = {'piece': piece, 'distant': distant}
        alpha = {name: img[..., 3] > 0 for name, img in images.items()}
        plan = split_plan(alpha, make_loader(images),
                          {'piece': 'torso', 'distant': 'other'}, size=SIZE)
        self.assertEqual(plan, {})

    def test_majority_threshold_boundary(self):
        # A component half-on half-off another module (below the 60% majority)
        # keeps its original module — adjacency is not predominance.
        piece = canvas()
        block(piece, 100, 100, 40, 40)
        block(piece, 200, 200, 100, 20)   # long second stroke inside the same piece
        other = canvas()
        block(other, 200, 200, 40, 20)    # covers only ~41% of the stroke
        images = {'piece': piece, 'other': other}
        alpha = {name: img[..., 3] > 0 for name, img in images.items()}
        # piece has two significant islands; the long stroke overlaps 'other'
        # by ~41% < 60% majority -> no split.
        plan = split_plan(alpha, make_loader(images), {'piece': 'torso', 'other': 'other'},
                          size=SIZE)
        self.assertNotIn('piece', plan)


class AnalyzeTest(unittest.TestCase):
    def test_single_significant_component_never_analyzes(self):
        rgba = canvas()
        block(rgba, 100, 100, 200, 200)
        result = analyze_piece(rgba, 'torso', {}, size=SIZE)
        self.assertIsNone(result)


class DrawOrderTest(unittest.TestCase):
    def test_children_keep_parent_stack_position(self):
        # Simulated binder-order behavior: children replace the parent at its
        # draw order, densely renumbered, consecutive inside the piece.
        rows = [{'name': 'a', 'drawOrder': 0}, {'name': 'fx', 'drawOrder': 1},
                {'name': 'z', 'drawOrder': 2}]
        children = [{'name': 'fx_1', 'drawOrder': 1}, {'name': 'fx_2', 'drawOrder': 1}]
        new_rows = [rows[0], *children, rows[2]]
        order_keys = {}
        for row in sorted(new_rows, key=lambda r: (r['drawOrder'], r['name'])):
            order_keys.setdefault(row['drawOrder'], []).append(row['name'])
        positions = []
        for key in sorted(order_keys):
            positions.extend(order_keys[key])
        self.assertEqual(positions, ['a', 'fx_1', 'fx_2', 'z'])
        dense = {name: index for index, name in enumerate(positions)}
        self.assertEqual(dense['fx_2'] - dense['fx_1'], 1)
        self.assertLess(dense['a'], dense['fx_1'])
        self.assertGreater(dense['z'], dense['fx_2'])


if __name__ == '__main__':
    unittest.main()


class BinderIntegrationTest(unittest.TestCase):
    """End-to-end through scripts/zero_canvas_bind.py on a synthetic run."""

    def _make_run(self, run):
        import hashlib
        import json
        from pathlib import Path

        from PIL import Image

        run = Path(run)
        size = (256, 256)
        art = np.zeros((size[1], size[0], 4), np.uint8)
        # torso body block and an arm block; the fx layer paints a big stroke
        # on the arm and a big stroke on the torso — a classic cross-body
        # rim-light layer misbound to the torso module.
        torso = np.zeros_like(art)
        torso[60:140, 100:156] = (120, 90, 80, 255)
        arm = np.zeros_like(art)
        arm[60:140, 170:226] = (150, 110, 90, 255)
        fx = np.zeros_like(art)
        fx[80:120, 176:220] = (255, 240, 200, 255)   # stroke visibly on the arm
        fx[80:120, 106:150] = (255, 240, 200, 255)   # stroke visibly on the torso
        # Rest artwork composite (opaque blocks, order torso < arm < fx).
        for layer in (torso, arm, fx):
            solid = layer[..., 3] == 255
            art[solid] = layer[solid]
        Image.fromarray(art).save(run / 'psd-foreground.png')
        src_sha = hashlib.sha256((run / 'psd-foreground.png').read_bytes()).hexdigest()
        rows = []
        for name, img, order in (('torso', torso, 0), ('arm', arm, 1), ('fx_edge', fx, 2)):
            path = run / (name + '.png')
            Image.fromarray(img).save(path)
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            rows.append({'name': name, 'drawOrder': order, 'enabled': True,
                         'canvasLayer': {'image': str(path.resolve()), 'sha256': sha,
                                         'provenance': {'operation': 'psd-native-layer',
                                                        'psd_indices': [order],
                                                        'psd_paths': ['Root / leaf%d' % order],
                                                        'source_asset_sha256': src_sha,
                                                        'result_asset_sha256': sha}}})
        (run / 'candidate-parts.json').write_text(json.dumps(rows))
        bind = {'pose_type': 'grounded', 'anatomy': 'humanoid_full', 'modules': [
            {'id': 'torso', 'role': 'torso', 'kind': 'rigid', 'parent': None, 'motion': 'follow',
             'anchors': [[128, 100]], 'pieces': ['torso', 'fx_edge']},
            {'id': 'arm', 'role': 'arm', 'kind': 'rigid', 'parent': 'torso', 'motion': 'follow',
             'anchors': [[198, 100]], 'pieces': ['arm']}]}
        (run / 'bind.json').write_text(json.dumps(bind))
        return run

    def test_cross_body_layer_splits_through_the_binder(self):
        import json
        import subprocess
        import sys
        import tempfile
        from pathlib import Path

        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory(dir=root / '.studio-work') as tmp:
            run = self._make_run(tmp)
            result = subprocess.run(
                [sys.executable, str(root / 'scripts/zero_canvas_bind.py'), str(run), str(run / 'bind.json')],
                capture_output=True, text=True, cwd=root)
            self.assertEqual(result.returncode, 0, result.stderr[-2000:])
            material = json.loads((run / 'joint-intake/material.json').read_text())
            pieces = {p['id']: p for p in material['pieces']}
            self.assertNotIn('fx_edge', pieces, 'the misbound layer must disappear into children')
            fx_children = sorted(p for p in pieces if p.startswith('fx_edge_'))
            self.assertEqual(len(fx_children), 2)
            modules = {pieces[c]['module_id'] for c in fx_children}
            self.assertEqual(modules, {'torso', 'arm'})
            # Children keep consecutive draw orders at the parent's stack slot.
            orders = sorted(pieces[c]['draw_order'] for c in fx_children)
            self.assertEqual(orders[1] - orders[0], 1)
            self.assertGreater(pieces[fx_children[0]]['draw_order'], pieces['arm']['draw_order'])
            # Split provenance recorded honestly.
            for child in fx_children:
                record = pieces[child]['provenance']['component_split']
                self.assertEqual(record['parent_piece'], 'fx_edge')
                self.assertEqual(record['rule'], 'cross-body-component-overlap-v1')
            # Pixel-exact partition verified against the materialized crops.
            parts_manifest = json.loads((run / 'joint-intake/parts/parts.json').read_text())
            part_rows = {p['name']: p for p in parts_manifest['parts']}
            original = np.asarray(Image.open(run / 'fx_edge.png').convert('RGBA'))
            merged = np.zeros_like(original)
            for child in fx_children:
                row = part_rows[child]
                crop = np.asarray(Image.open(run / 'joint-intake/parts' / row['image']).convert('RGBA'))
                x, y, w, h = row['bbox']
                region = merged[y:y + h, x:x + w]
                overlap = (region != 0).any(axis=-1) & (crop != 0).any(axis=-1)
                self.assertFalse(overlap.any(), 'children must be disjoint')
                region |= crop
            present = original[..., 3] > 0
            np.testing.assert_array_equal(merged[present], original[present])
            self.assertFalse((merged[~present] != 0).any())
            # The arm child hosts exactly the stroke on the arm.
            arm_child = next(c for c in fx_children if pieces[c]['module_id'] == 'arm')
            row = part_rows[arm_child]
            crop = np.asarray(Image.open(run / 'joint-intake/parts' / row['image']).convert('RGBA'))
            x, y, w, h = row['bbox']
            self.assertEqual(x, 176)
            self.assertEqual(w, 44)

    def test_split_rewrites_partition_recipe_and_all_row_references(self):
        import hashlib
        import json
        import subprocess
        import sys
        import tempfile
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from src.pipeline.partition import groups_digest

        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory(dir=root / '.studio-work') as tmp:
            run = self._make_run(Path(tmp))
            # Seed a minimal partition recipe: one leaf group per candidate
            # row, digest over the PRE-split rows — exactly what a real
            # psd-native intake writes before the binder runs.
            rows = json.loads((run / 'candidate-parts.json').read_text())
            digest_rows = []
            for row in sorted(rows, key=lambda r: r['drawOrder']):
                prov = row['canvasLayer']['provenance']
                digest_rows.append({'spec_id': row['name'],
                                    'psd_indices': sorted(prov['psd_indices']),
                                    'member_names': [row['name']]})
            recipe = {'version': 1,
                      'source_sha256': hashlib.sha256((run / 'psd-foreground.png').read_bytes()).hexdigest(),
                      'psd_parent': {'mode': 'partition', 'partition_digest': groups_digest(digest_rows)}}
            recipe_path = run / 'ownership.json'
            recipe_path.write_text(json.dumps(recipe))
            ref_sha = hashlib.sha256(recipe_path.read_bytes()).hexdigest()
            for row in rows:
                row['canvasLayer']['provenance']['ownership'] = {
                    'file': str(recipe_path.resolve()), 'sha256': ref_sha}
            (run / 'candidate-parts.json').write_text(json.dumps(rows))

            result = subprocess.run(
                [sys.executable, str(root / 'scripts/zero_canvas_bind.py'), str(run), str(run / 'bind.json')],
                capture_output=True, text=True, cwd=root)
            self.assertEqual(result.returncode, 0, result.stderr[-2000:])

            rewritten = json.loads(recipe_path.read_text())
            self.assertNotEqual(hashlib.sha256(recipe_path.read_bytes()).hexdigest(), ref_sha,
                                'the recipe bytes must change when the split repartitions members')
            self.assertIn('partition_digest_component_split', rewritten['psd_parent'],
                          'the rewrite must disclose what it changed')

            material = json.loads((run / 'joint-intake/material.json').read_text())
            actual_sha = hashlib.sha256(recipe_path.read_bytes()).hexdigest()
            referenced = {
                (p['provenance'] or {}).get('ownership', {}).get('sha256')
                for p in material['pieces']}
            self.assertEqual(referenced, {actual_sha},
                             'every materialized row must reference the rewritten recipe digest')

            # The verifier's recomputation: group the FINAL rows by leaf
            # identity, canonicalize exactly like the intake, and the digests
            # must agree — otherwise verification fails closed in production.
            final = sorted(material['pieces'], key=lambda r: r['draw_order'])
            leaf_groups = []
            by_key = {}
            for row in final:
                prov = row['provenance']
                key = tuple(sorted(prov['psd_indices']))
                if key not in by_key:
                    by_key[key] = {'psd_indices': sorted(key), 'member_names': []}
                    leaf_groups.append(by_key[key])
                by_key[key]['member_names'].append(row['id'])
            digest_rows_final = []
            for group in leaf_groups:
                multi = len(group['member_names']) > 1
                digest_rows_final.append({
                    'spec_id': group['member_names'][0],
                    'psd_indices': group['psd_indices'],
                    'member_names': group['member_names']})
            self.assertEqual(groups_digest(digest_rows_final),
                             rewritten['psd_parent']['partition_digest'],
                             'the rewritten digest must reproduce from the final split rows')

    def test_clean_single_object_intake_is_untouched(self):
        import json
        import subprocess
        import sys
        import tempfile
        from pathlib import Path

        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory(dir=root / '.studio-work') as tmp:
            run = Path(tmp)
            # Correctly painted layers: fx stroke only on the torso it is bound to.
            self._make_run(run)
            fx = np.asarray(Image.open(run / 'fx_edge.png').convert('RGBA')).copy()
            fx[80:120, 176:220] = 0  # erase the arm stroke; what remains sits on the torso
            Image.fromarray(fx).save(run / 'fx_edge.png')
            rows = json.loads((run / 'candidate-parts.json').read_text())
            import hashlib
            for row in rows:
                if row['name'] == 'fx_edge':
                    digest = hashlib.sha256((run / 'fx_edge.png').read_bytes()).hexdigest()
                    row['canvasLayer']['sha256'] = digest
                    row['canvasLayer']['provenance']['result_asset_sha256'] = digest
            (run / 'candidate-parts.json').write_text(json.dumps(rows))
            result = subprocess.run(
                [sys.executable, str(root / 'scripts/zero_canvas_bind.py'), str(run), str(run / 'bind.json')],
                capture_output=True, text=True, cwd=root)
            self.assertEqual(result.returncode, 0, result.stderr[-2000:])
            material = json.loads((run / 'joint-intake/material.json').read_text())
            pieces = {p['id']: p for p in material['pieces']}
            self.assertIn('fx_edge', pieces, 'correctly painted single-object piece must be untouched')
            self.assertFalse(any(p.startswith('fx_edge_') for p in pieces))
            self.assertFalse((run / 'component-split-pieces').exists())
            self.assertEqual(pieces['fx_edge']['draw_order'], 2)
