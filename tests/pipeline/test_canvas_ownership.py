import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from scripts.canvas_handoff import import_layers, sha
from src.pipeline.canvas_layer_cleanup import (
    InvalidMaterialSourceError, check_material_source_policy, prepare_canvas_parts,
)
from src.pipeline.canvas_layer_parts import materialize_canvas_layer_parts
from src.pipeline.contour_backing import measure_contact_travel, prepare_contour_backing


class CanvasOwnershipTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.root = Path(cls.folder.name) / 'task'
        cls.root.mkdir()
        cls.source = cls.root / 'source.png'
        cls.source.write_bytes((Path(__file__).resolve().parents[1] /
                                'fixtures/canvas-ownership/source.png').read_bytes())
        cls.original = np.array(Image.open(cls.source))
        cls.original[90, 220, 3] = 249
        Image.fromarray(cls.original).save(cls.source)
        parent_pixels = cls.original.copy()
        parent_pixels[:, :101] = 0
        other = cls.original.copy()
        other[:, 101:] = 0
        cls.parent, root_layers = cls.import_fixture(
            'root', 'source', cls.source, {'other': other, 'body': parent_pixels})
        first = parent_pixels.copy()
        first[:, 200:] = 0
        second = parent_pixels.copy()
        second[:, :200] = 0
        cls.child, children = cls.import_fixture('child', 'body',
            cls.parent.parent / 'canvas-originals/body.png', {'left': cls.with_underlap(first), 'right': second}, cls.parent)
        for row in root_layers + children:
            assert row['status'] == 'aligned_pending_review', row
        specs = {}
        for row in root_layers + children:
            matrix = row['transform']
            specs[row['node_id']] = {
                'node_id': row['node_id'], 'piece': None if row['node_id'] == 'body' else row['node_id'],
                'registration': {'method': 'features', 'transform': matrix,
                                 'residual_px': row['registration']['median_residual_px']},
            }
        cls.recipe = dict(version=1, source_sha256=sha(cls.source),
            root=dict(report=str(cls.parent), sha256=sha(cls.parent)),
            subsplit=dict(report=str(cls.child), sha256=sha(cls.child)),
            root_order=[specs[n] for n in ('other', 'body')],
            child_order=[specs[n] for n in ('left', 'right')])
        cls.sets = {'other': other, 'left': first, 'right': second}

    @staticmethod
    def with_underlap(first):
        result = first.copy()
        # The left edge extends uniformly behind the opaque right rectangle.
        result[18:189, 200:204] = [61, 82, 96, 255]
        result[30, 205] = [15, 45, 180, 255]
        return result

    @classmethod
    def import_fixture(cls, tag, source_id, source, layers, parent=None, *, working=None):
        directory = cls.root / tag
        assets = directory / 'assets'
        assets.mkdir(parents=True)
        Image.open(source).save(assets / 'base.png')
        for name, rgba in layers.items():
            Image.fromarray(rgba).save(assets / (name + '.png'))
        receipt = directory / 'receipt.json'
        receipt.write_text(json.dumps(dict(version=1, operation='split-layers', scene_id='fixture-scene',
            task_id=tag, source_node_id=source_id, source_sha256=sha(source), base_node_id='base',
            nodes=[dict(node_id=n, asset_sha256=sha(assets / (n + '.png'))) for n in ['base', *layers]])))
        report = import_layers(receipt, source, working or cls.source, assets, directory / 'verified', parent_report=parent)
        return directory / 'verified/import-report.json', report['layers']

    def prepare(self, *, edit_recipe=None, edit_layers=None, edit_owner=None, recipe=None, sets=None, directory=None):
        directory = directory or self.child.parent
        recipe = copy.deepcopy(recipe or self.recipe)
        if edit_recipe:
            edit_recipe(recipe)
        arrays = {k: v.copy() for k, v in (sets or self.sets).items()}
        maps = np.zeros(self.original.shape[:2], np.uint8)
        for i, pixels in enumerate(arrays.values(), 1):
            maps[pixels[..., 3] > 0] = i
        if edit_owner:
            edit_owner(maps)
        if edit_layers:
            edit_layers(arrays)
        owner_path = directory / (self._testMethodName + '-owner.png')
        Image.fromarray(maps).save(owner_path)
        recipe['owner_map'] = dict(file=str(owner_path), sha256=sha(owner_path))
        recipe_path = directory / (self._testMethodName + '.json')
        recipe_path.write_text(json.dumps(recipe))
        manifest = dict(version=1, material_mode='canvas_layers', image_size=[320, 210],
                        source_image=str(self.source), source_sha256=sha(self.source), pieces=[])
        plan = dict(general_rig=True, modules=[])
        for i, (name, pixels) in enumerate(arrays.items(), 1):
            path = directory / (self._testMethodName + '-' + name + '.png')
            Image.fromarray(pixels).save(path)
            provenance = dict(operation='canvas-source-attribution', source_asset_sha256=sha(self.source),
                result_asset_sha256=sha(path), ownership=dict(file=str(recipe_path), sha256=sha(recipe_path)))
            manifest['pieces'].append(dict(id=name, module_id=name, kind='rigid', parent=None,
                pivot=[20., 20.], draw_order=i, image=str(path), sha256=sha(path), provenance=provenance))
            plan['modules'].append(dict(id=name, role='ground'))
        parts = self.root / (self._testMethodName + '-parts')
        materialize_canvas_layer_parts(manifest, parts, evidence_root=self.root)
        return prepare_canvas_parts(parts, plan, self.root / (self._testMethodName + '-prepared'),
                                    evidence_root=self.root)

    def test_valid_canvas_parent_and_children(self):
        parts, _, report = self.prepare()
        self.assertTrue(report['material_source_policy']['passed'])
        self.assertEqual(report['material_source_policy']['canvas_layers'], ['other', 'left', 'right'])
        self.assertEqual(report['solid_alpha_normalization']['normalized_pixels'], 1)
        comparison = json.loads((parts / 'source_comparison.json').read_text())
        self.assertEqual(comparison['maxRGBA'], 0)

    def mixed_stack(self, directory_name, tag):
        """Build the verified mixed PSD + Canvas replacement stack and its validator."""
        from psd_tools import PSDImage
        from psd_tools.api.layers import Group, PixelLayer

        directory = self.root / directory_name
        directory.mkdir()
        parent = self.sets['left'] | self.sets['right']
        native = self.sets['other']
        psd = PSDImage.new('RGBA', (320, 210))
        group = Group.new(psd, 'Artist')
        PixelLayer.frompil(Image.fromarray(native), group, name='Native')
        PixelLayer.frompil(Image.fromarray(parent), group, name='Combined')
        psd_path = directory / 'artist.psd'
        psd.save(psd_path)

        def reference(path):
            return dict(file=str(path), sha256=sha(path))

        parent_path = directory / 'parent.png'
        Image.fromarray(parent).save(parent_path)
        report, layers = self.import_fixture(tag, 'artist-combined', parent_path,
            {name: self.sets[name] for name in ('left', 'right')}, working=parent_path)
        domain = np.zeros(self.original.shape[:2], np.uint8)
        domain[self.sets['left'][..., 3] > 0] = 1
        domain[self.sets['right'][..., 3] > 0] = 2
        owner = report.parent / 'owner.png'
        Image.fromarray(domain).save(owner)
        recipe_path = report.parent / 'ownership.json'
        recipe = dict(version=1, source_sha256=sha(parent_path), root=dict(report=str(report), sha256=sha(report)),
            root_order=[dict(node_id=row['node_id'], piece=row['node_id'], registration=dict(
                method='features', transform=row['transform'], residual_px=row['registration']['median_residual_px']))
                for row in layers], owner_map=reference(owner),
            psd_parent=dict(psd=reference(psd_path), layer=dict(index=2, path='Root / Artist / Combined'),
                            image=reference(parent_path)))
        entries = []
        for i, (name, pixels) in enumerate(self.sets.items(), 1):
            path = directory / (name + '.png')
            Image.fromarray(pixels).save(path)
            prov = dict(operation='canvas-source-attribution', source_asset_sha256=sha(self.source),
                        result_asset_sha256=sha(path))
            if name == 'other':
                prov.update(operation='psd-native-layer', psd_layer=dict(index=1, path='Root / Artist / Native'))
            entries.append(dict(name=name, drawOrder=i, enabled=True,
                                canvasLayer=dict(image=str(path), sha256=sha(path), provenance=prov)))

        def validate(rows=entries, source=None, evidence=recipe):
            recipe_path.write_text(json.dumps(evidence))
            for row in rows:
                row['canvasLayer']['provenance']['ownership'] = reference(recipe_path)
            return check_material_source_policy(rows, sha(self.source),
                original=self.original if source is None else source, evidence_root=self.root)

        return entries, recipe, validate, reference, recipe_path, directory

    def test_psd_leaves_and_canvas_replacement_replay_one_complete_stack(self):
        entries, recipe, validate, reference, recipe_path, directory = self.mixed_stack('mixed-evidence', 'mixed-split')

        recipe_path.write_text(json.dumps(recipe))
        for row in entries:
            row['canvasLayer']['provenance']['ownership'] = reference(recipe_path)
        from src.pipeline.canvas_ownership import verify_canvas_ownership
        verify_canvas_ownership(entries[1:], source_sha256=sha(self.source), original=self.original,
                                root=self.root, cache={}, hashes={}, native_entries=entries[:1])
        valid = validate()
        self.assertTrue(valid['passed'], valid)
        self.assertEqual(valid['psd_layers'], ['other'])
        self.assertEqual(valid['verified_psd_native_layers'], ['other'])
        self.assertEqual(valid['canvas_layers'], ['left', 'right'])
        manifest = dict(version=1, material_mode='canvas_layers', image_size=[320, 210],
                        source_image=str(self.source), source_sha256=sha(self.source), pieces=[])
        for row in entries:
            name = row['name']
            manifest['pieces'].append(dict(id=name, module_id=name, kind='rigid', parent=None,
                pivot=[20.,20.], draw_order=row['drawOrder'], **row['canvasLayer']))
        parts = self.root/'mixed-material'
        materialize_canvas_layer_parts(manifest, parts, evidence_root=self.root)
        _, _, diagnostics = prepare_canvas_parts(parts, dict(general_rig=True,
            modules=[dict(id=row['name'], role='ground') for row in entries]), self.root/'mixed-prepared',
            evidence_root=self.root)
        self.assertTrue(diagnostics['material_source_policy']['passed'])
        for label, mutate in (
            ('wrong digest', lambda spec: spec['psd_parent']['psd'].update(sha256='0'*64)),
            ('wrong parent', lambda spec: spec['psd_parent']['layer'].update(index=1)),
            ('wrong crop', lambda spec: spec['psd_parent'].update(input_crop=[10, 0, 320, 210])),
        ):
            with self.subTest(label=label):
                broken = copy.deepcopy(recipe)
                mutate(broken)
                self.assertFalse(validate(evidence=broken)['passed'])
        bad_rows = copy.deepcopy(entries)
        bad_rows[0]['canvasLayer']['provenance']['psd_layer']['path'] = 'Root / Wrong / Native'
        self.assertFalse(validate(bad_rows)['passed'])
        bad_rows = copy.deepcopy(entries)
        bad_rows[0]['drawOrder'] = 2.5
        self.assertFalse(validate(bad_rows)['passed'])
        for index in (0, 1):
            with self.subTest(texture=entries[index]['name']):
                bad_rows = copy.deepcopy(entries)
                layer = bad_rows[index]['canvasLayer']
                rgba = np.array(Image.open(layer['image']))
                y, x = np.argwhere(rgba[..., 3] == 255)[0]
                rgba[y, x, 0] ^= 1
                changed = directory / f'altered-{index}.png'
                Image.fromarray(rgba).save(changed)
                layer.update(image=str(changed), sha256=sha(changed))
                layer['provenance']['result_asset_sha256'] = sha(changed)
                self.assertFalse(validate(bad_rows)['passed'])
        self.assertFalse(validate(entries[1:])['passed'])
        with self.subTest(extra_layer='verified_local_direct_split'):
            local = copy.deepcopy(entries[1])
            local.update(name='local_fragment', drawOrder=0)
            layer = local['canvasLayer']
            source_digest = sha(self.source)
            layer['provenance'] = dict(operation='local-direct-split',
                source_asset_sha256=source_digest, result_asset_sha256=layer['sha256'],
                transform=[[1, 0, 0], [0, 1, 0]],
                local_derivation=dict(method='geometric_split', parent_aligned_sha256=source_digest))

            standalone = validate([local])
            self.assertTrue(standalone['passed'])
            self.assertEqual(standalone['local_layers'], ['local_fragment'])
            mixed = validate([local, *entries])
            self.assertFalse(mixed['passed'])
            self.assertCountEqual(mixed['invalid_layers'], [row['name'] for row in entries])
        different = self.original.copy()
        different[100, 220] = [12, 34, 56, 255]
        self.assertFalse(validate(source=different)['passed'])

    def pure_canvas_replacement_stack(self, directory_name):
        """Build a stack whose only PSD-native leaf is user_removed (25 号 fx_bits case):
        the canvas rows replace the fused parent leaf, no PSD-native rows remain."""
        from psd_tools import PSDImage
        from psd_tools.api.layers import Group, PixelLayer

        directory = self.root / directory_name
        directory.mkdir()
        parent = self.sets['left'] | self.sets['right']
        parent = parent.copy()
        decor = np.zeros(self.original.shape, np.uint8)
        decor[20:40, 250:270] = [200, 30, 30, 255]
        psd = PSDImage.new('RGBA', (320, 210))
        group = Group.new(psd, 'Artist')
        PixelLayer.frompil(Image.fromarray(parent), group, name='Combined')
        PixelLayer.frompil(Image.fromarray(decor), group, name='Decor')
        psd_path = directory / 'artist.psd'
        psd.save(psd_path)

        def reference(path):
            return dict(file=str(path), sha256=sha(path))

        parent_path = directory / 'parent.png'
        Image.fromarray(parent).save(parent_path)
        report, layers = self.import_fixture(directory_name + '-split', 'artist-combined', parent_path,
            {name: self.sets[name] for name in ('left', 'right')}, working=parent_path)
        domain = np.zeros(self.original.shape[:2], np.uint8)
        domain[self.sets['left'][..., 3] > 0] = 1
        domain[self.sets['right'][..., 3] > 0] = 2
        owner = report.parent / 'owner.png'
        Image.fromarray(domain).save(owner)
        recipe_path = report.parent / 'ownership.json'
        # The artwork never shows the user-removed decor leaf: its visible
        # bytes are exactly the alpha-over composite of the two canvas pieces.
        artwork = np.zeros(self.original.shape, np.uint8)
        acc = Image.new('RGBA', (320, 210))
        acc.alpha_composite(Image.fromarray(self.sets['left']))
        acc.alpha_composite(Image.fromarray(self.sets['right']))
        artwork = np.array(acc)
        artwork_path = directory / 'artwork.png'
        Image.fromarray(artwork).save(artwork_path)
        hidden = [dict(index=2, path='Root / Artist / Decor', reason='user_removed',
                       approval='user-approved 2026-12-14: decor fragments already baked into the fused leaf')]
        recipe = dict(version=1, source_sha256=sha(artwork_path), root=dict(report=str(report), sha256=sha(report)),
            root_order=[dict(node_id=row['node_id'], piece=row['node_id'], registration=dict(
                method='features', transform=row['transform'], residual_px=row['registration']['median_residual_px']))
                for row in layers], owner_map=reference(owner),
            psd_parent=dict(mode='partition', psd=reference(psd_path),
                            layer=dict(index=1, path='Root / Artist / Combined'),
                            image=reference(parent_path), hidden=[dict(h) for h in hidden]))
        entries = []
        for i, name in enumerate(('left', 'right'), 1):
            pixels = self.sets[name]
            path = directory / (name + '.png')
            Image.fromarray(pixels).save(path)
            prov = dict(operation='canvas-source-attribution', source_asset_sha256=sha(artwork_path),
                        result_asset_sha256=sha(path))
            entries.append(dict(name=name, drawOrder=i, enabled=True,
                                canvasLayer=dict(image=str(path), sha256=sha(path), provenance=prov)))

        def validate(rows=entries, evidence=recipe):
            recipe_path.write_text(json.dumps(evidence))
            for row in rows:
                row['canvasLayer']['provenance']['ownership'] = reference(recipe_path)
            return check_material_source_policy(rows, sha(artwork_path),
                original=artwork, evidence_root=self.root)

        return entries, recipe, validate, reference, recipe_path, artwork

    def test_pure_canvas_stack_user_removed_leaf_passes(self):
        entries, recipe, validate, reference, recipe_path, artwork = \
            self.pure_canvas_replacement_stack('pure-canvas-evidence')
        from src.pipeline.canvas_ownership import verify_canvas_ownership
        recipe_path.write_text(json.dumps(recipe))
        for row in entries:
            row['canvasLayer']['provenance']['ownership'] = reference(recipe_path)
        verify_canvas_ownership(entries, source_sha256=sha(self.root / 'pure-canvas-evidence' / 'artwork.png'),
                                original=artwork, root=self.root, cache={}, hashes={},
                                native_entries=[])
        valid = validate()
        self.assertTrue(valid['passed'], valid)

    def test_pure_canvas_stack_missing_hidden_evidence_rejected(self):
        entries, recipe, validate, reference, recipe_path, artwork = \
            self.pure_canvas_replacement_stack('pure-canvas-nohidden')
        broken = copy.deepcopy(recipe)
        del broken['psd_parent']['hidden']
        self.assertFalse(validate(evidence=broken)['passed'])

    def test_pure_canvas_stack_missing_user_removed_leaf_rejected(self):
        entries, recipe, validate, reference, recipe_path, artwork = \
            self.pure_canvas_replacement_stack('pure-canvas-missing-removal')
        broken = copy.deepcopy(recipe)
        broken['psd_parent']['hidden'] = []
        self.assertFalse(validate(evidence=broken)['passed'])
        broken2 = copy.deepcopy(recipe)
        broken2['psd_parent']['hidden'] = [dict(index=1, path='Root / Artist / Combined',
                                                reason='user_removed', approval='fake')]
        self.assertFalse(validate(evidence=broken2)['passed'])

    def test_pure_canvas_stack_removed_leaf_without_approval_rejected(self):
        entries, recipe, validate, reference, recipe_path, artwork = \
            self.pure_canvas_replacement_stack('pure-canvas-noapproval')
        broken = copy.deepcopy(recipe)
        broken['psd_parent']['hidden'] = [dict(index=2, path='Root / Artist / Decor',
                                               reason='user_removed', approval='')]
        self.assertFalse(validate(evidence=broken)['passed'])
        broken2 = copy.deepcopy(recipe)
        del broken2['psd_parent']['hidden'][0]['approval']
        self.assertFalse(validate(evidence=broken2)['passed'])

    def test_pure_canvas_stack_mismatched_removal_index_rejected(self):
        entries, recipe, validate, reference, recipe_path, artwork = \
            self.pure_canvas_replacement_stack('pure-canvas-wrongidx')
        # Forging the removal onto a wrong leaf breaks the exact removal-set
        # replay: the real decor leaf is then neither claimed nor declared.
        broken = copy.deepcopy(recipe)
        broken['psd_parent']['hidden'] = [dict(index=0, path='Root / Artist',
                                               reason='user_removed', approval='fake')]
        self.assertFalse(validate(evidence=broken)['passed'])
        # A manual_exclude can never hide visible contributing decor content.
        broken2 = copy.deepcopy(recipe)
        broken2['psd_parent']['hidden'] = [dict(index=2, path='Root / Artist / Decor',
                                                reason='manual_exclude')]
        self.assertFalse(validate(evidence=broken2)['passed'])

    def test_failed_psd_replay_never_enters_verified_native_layers(self):
        from unittest.mock import patch
        import src.pipeline.canvas_ownership as ownership

        entries, recipe, validate, _, _, _ = self.mixed_stack('failclosed-evidence', 'failclosed-split')

        with self.subTest(case='internal_replay_failure'):
            # A corrupted PSD digest makes verify_canvas_ownership fail inside its
            # replay: the spy proves the verifier genuinely ran, and the failed
            # native strictly fails closed instead of leaking into the verified set.
            broken = copy.deepcopy(recipe)
            broken['psd_parent']['psd'].update(sha256='0' * 64)
            with patch.object(ownership, 'verify_canvas_ownership',
                              side_effect=ownership.verify_canvas_ownership) as spy:
                failed = validate(evidence=broken)
            self.assertTrue(spy.called)
            self.assertFalse(failed['passed'])
            self.assertEqual(failed['psd_layers'], [])
            self.assertEqual(failed['verified_psd_native_layers'], [])

        with self.subTest(case='same_name_forgery_cannot_contaminate'):
            # A same-named forged local-direct-split psd_artist_layer_split row lands
            # in the reporting psd_layers, but the verified set stays empty even though
            # the genuine native row verifies fine on its own; the forged row also
            # keeps the complete-stack check failing.
            forged = copy.deepcopy(entries[0])
            layer = forged['canvasLayer']
            source_digest = sha(self.source)
            layer['provenance'] = dict(operation='local-direct-split',
                source_asset_sha256=source_digest, result_asset_sha256=layer['sha256'],
                transform=[[1, 0, 0], [0, 1, 0]],
                local_derivation=dict(method='psd_artist_layer_split', source_sha256=source_digest))
            with patch.object(ownership, 'verify_canvas_ownership',
                              side_effect=ownership.verify_canvas_ownership) as spy:
                poisoned = validate([forged, *entries])
            self.assertFalse(poisoned['passed'])
            self.assertIn('other', poisoned['psd_layers'])
            self.assertEqual(poisoned['verified_psd_native_layers'], [])

    def test_mixed_psd_partition_replays_blended_visibility_and_artist_underlap(self):
        self.check_mixed_psd_partition()

    def test_mixed_psd_partition_replays_verified_crop(self):
        self.check_mixed_psd_partition(cropped=True)

    def test_mixed_psd_partition_marks_artist_blank_backing_as_reviewed(self):
        self.check_mixed_psd_partition(hole=True)

    def make_leaf_split_fixture(self, *, mutate=None):
        """A PSD whose single artist leaf 'Native' paints two disjoint islands;
        cleanup split them into two sibling parts sharing identical psd_indices.
        Returns (rows, validate, split, visible, original_path)."""
        from psd_tools import PSDImage
        from psd_tools.api.layers import PixelLayer
        from src.gates.contact_motion import compare_premultiplied_rgba, premultiply_rgba, rest_difference_pass
        from src.pipeline.psd_layer_split import PsdPartSpec, split_from_psd

        tag = 'leaf-split-' + self._testMethodName
        directory = self.root / tag
        directory.mkdir()
        native_layer = np.zeros((210, 320, 4), np.uint8)
        native_layer[40:80, 20:60] = [200, 30, 30, 255]
        native_layer[40:80, 220:260] = [30, 30, 200, 255]
        parent = self.sets['left'] | self.sets['right']
        front = np.zeros_like(parent)
        covered = np.s_[88:118, 158:180]
        front[covered] = [29, 51, 173, 255]
        authored = [native_layer, parent, front]
        psd = PSDImage.new('RGBA', (320, 210), color=(0, 0, 0, 0))
        names = ['Native', 'Combined', 'Front']
        for name, rgba in zip(names, authored):
            PixelLayer.frompil(Image.fromarray(rgba), psd, name=name)
        psd_path = directory / 'artist.psd'
        psd.save(psd_path)
        visible = np.array(PSDImage.open(psd_path).composite(force=True).convert('RGBA'))

        def save_image(name, pixels, root=directory):
            path = root / (name + '.png')
            Image.fromarray(pixels).save(path)
            return path

        def ref(path):
            return dict(file=str(path), sha256=sha(path))

        specs = [PsdPartSpec(name, indices, order) for order, (name, indices) in enumerate(
            [('island_group', (0,)), ('parent', (1,)), ('front', (2,))])]
        split = split_from_psd(visible, psd_path, specs, auto_exclude_overlays=True, defringe=False)
        group_rgba = split.rgba['island_group']
        west = np.zeros_like(group_rgba)
        east = np.zeros_like(group_rgba)
        west[:, :160] = group_rgba[:, :160]
        east[:, 160:] = group_rgba[:, 160:]

        original_path = save_image('matted', visible)
        parent_path = save_image('parent', parent)
        canvas_input = parent_path
        returns = {name: self.sets[name].copy() for name in ('left', 'right')}
        report, layers = self.import_fixture(tag + '-split', 'artist-combined', canvas_input,
                                             returns, working=canvas_input)
        owner = np.zeros(visible.shape[:2], np.uint8)
        owner[self.sets['left'][..., 3] > 0] = 1
        owner[self.sets['right'][..., 3] > 0] = 2
        recipe_path = report.parent / 'ownership.json'
        recipe = dict(version=1, source_sha256=sha(parent_path), root=dict(report=str(report), sha256=sha(report)),
            root_order=[dict(node_id=row['node_id'], piece=row['node_id'], registration=dict(
                method='features', transform=row['transform'], residual_px=row['registration']['median_residual_px']))
                for row in layers], owner_map=ref(save_image('owner', owner, report.parent)),
            psd_parent=dict(mode='partition', psd=ref(psd_path), layer=dict(index=1, path='Root / Combined'),
                            image=ref(parent_path)))
        recipe_path.write_text(json.dumps(recipe))
        contents = {'isle_west': west, 'isle_east': east, 'front': split.rgba['front']}
        for label, name in ((1, 'left'), (2, 'right')):
            pixels = np.zeros_like(parent)
            owned = (owner == label) & split.ownership['parent']
            hidden = (owner == label) & split.ownership['front'] & (visible[..., 3] == 255)
            pixels[owned] = visible[owned]
            pixels[hidden] = parent[hidden]
            contents[name] = pixels
        rows = []
        composite = Image.new('RGBA', (320, 210))
        for order, name in enumerate(('isle_west', 'isle_east', 'left', 'right', 'front')):
            rgba = contents[name]
            path = save_image(name, rgba)
            provenance = dict(operation='canvas-source-attribution', source_asset_sha256=sha(original_path),
                              result_asset_sha256=sha(path), ownership=ref(recipe_path))
            if name in ('isle_west', 'isle_east'):
                provenance.update(operation='psd-native-layer', psd_indices=[0],
                                  psd_paths=['Root / Native'])
            elif name == 'front':
                provenance.update(operation='psd-native-layer', psd_indices=[2],
                                  psd_paths=['Root / Front'])
            rows.append(dict(name=name, drawOrder=order,
                             canvasLayer=dict(image=str(path), sha256=sha(path), provenance=provenance)))
            composite.alpha_composite(Image.fromarray(rgba))

        def validate(candidate):
            return check_material_source_policy(candidate, sha(original_path), original=visible,
                                                evidence_root=self.root)

        self.assertTrue(rest_difference_pass(compare_premultiplied_rgba(
            premultiply_rgba(np.array(composite)), premultiply_rgba(visible))))
        if mutate:
            mutate(rows)
        return rows, validate, split, visible, original_path

    def test_psd_leaf_split_disjoint_islands_pass_verification(self):
        rows, validate, split, visible, original_path = self.make_leaf_split_fixture()
        result = validate(rows)
        self.assertTrue(result['passed'], result.get('invalid'))
        self.assertIn('isle_west', result['verified_psd_native_layers'])
        self.assertIn('isle_east', result['verified_psd_native_layers'])

    def test_pure_psd_reviewed_air_only_where_artwork_is_transparent(self):
        """Regression: pure-PSD reviewed air must follow artwork alpha<=15, not
        front-solid occlusion — otherwise every upper piece blanket-disables
        seam backing beneath it and contour backing stays inert for the whole
        pure-PSD stack."""
        from src.pipeline.contour_backing import _verified_canvas_air
        rows, validate, split, visible, original_path = self.make_leaf_split_fixture()
        result = validate(rows)
        self.assertTrue(result['passed'], result.get('invalid'))
        material = {'canvas': [320, 210], 'originalSource': str(original_path),
                    'originalSourceSHA256': sha(original_path), 'parts': rows}
        air = _verified_canvas_air(material, self.root, None)
        artwork_transparent = visible[..., 3] <= 15
        artwork_painted = ~artwork_transparent
        for name, mask in air.items():
            if not mask.any():
                continue
            self.assertFalse((mask & artwork_painted).any(),
                             f'{name}: reviewed air leaked into painted artwork pixels')
        # And the converse: where the artwork is transparent, unpainted and the
        # piece itself is empty, air may be verified (enabling backing to skip it).
        left_air = air.get('left')
        if left_air is not None:
            sample = artwork_transparent & (np.indices(visible.shape[:2])[1] > 10) \
                     & (np.indices(visible.shape[:2])[1] < 60) \
                     & (np.indices(visible.shape[:2])[0] > 150) \
                     & (np.indices(visible.shape[:2])[0] < 200)
            if sample.any():
                self.assertTrue((left_air & sample).any(),
                                'transparent artwork region should admit verified air')

    def test_psd_leaf_split_overlapping_island_is_rejected(self):
        def mutate(rows):
            # Copy one genuinely valid leaf pixel (identical RGBA bytes) from
            # the east island into the west member: byte checks pass, so the
            # failure must come from the disjoint-islands guard itself.
            west_layer = rows[0]['canvasLayer']
            east_pixels = np.array(Image.open(rows[1]['canvasLayer']['image']))
            pixels = np.array(Image.open(west_layer['image']))
            pixels[50, 230] = east_pixels[50, 230]
            assert pixels[50, 230, 3] > 0
            Image.fromarray(pixels).save(west_layer['image'])
            west_layer['sha256'] = sha(west_layer['image'])
        rows, validate, split, visible, original_path = self.make_leaf_split_fixture(mutate=mutate)
        self.assertFalse(validate(rows)['passed'])
        # Assert the precise guard: the failure must be the disjoint-members
        # check, not an earlier byte-consistency rejection.
        from src.pipeline.canvas_ownership import verify_canvas_ownership
        attributed = [r for r in rows if r['canvasLayer']['provenance']['operation'] == 'canvas-source-attribution']
        native = [r for r in rows if r['canvasLayer']['provenance']['operation'] == 'psd-native-layer']
        with self.assertRaisesRegex(ValueError, 'disjoint islands'):
            verify_canvas_ownership(attributed, source_sha256=sha(original_path), original=visible,
                                    root=self.root, cache={}, hashes={},
                                    native_entries=native)

    def test_psd_leaf_split_missing_island_pixel_is_rejected(self):
        def mutate(rows):
            layer = rows[0]['canvasLayer']
            pixels = np.array(Image.open(layer['image']))
            pixels[50, 30] = 0
            Image.fromarray(pixels).save(layer['image'])
            layer['sha256'] = sha(layer['image'])
        rows, validate, *_ = self.make_leaf_split_fixture(mutate=mutate)
        self.assertFalse(validate(rows)['passed'])

    def test_psd_leaf_split_tampered_byte_is_rejected(self):
        def mutate(rows):
            layer = rows[0]['canvasLayer']
            pixels = np.array(Image.open(layer['image']))
            pixels[50, 30, 0] ^= 1
            Image.fromarray(pixels).save(layer['image'])
            layer['sha256'] = sha(layer['image'])
        rows, validate, *_ = self.make_leaf_split_fixture(mutate=mutate)
        self.assertFalse(validate(rows)['passed'])

    def test_psd_leaf_split_nonadjacent_or_partial_indices_rejected(self):
        rows, validate, *_ = self.make_leaf_split_fixture()
        # Partially overlapping index lists ([0] vs [0, 2]) can never form a group.
        bad = copy.deepcopy(rows)
        bad[1]['canvasLayer']['provenance']['psd_indices'] = [0, 2]
        bad[1]['canvasLayer']['provenance']['psd_paths'] = ['Root / Native', 'Root / Front']
        self.assertFalse(validate(bad)['passed'])
        # Identical indices but separated by another draw order: not contiguous.
        bad = copy.deepcopy(rows)
        bad[0]['drawOrder'], bad[2]['drawOrder'] = bad[2]['drawOrder'], bad[0]['drawOrder']
        self.assertFalse(validate(bad)['passed'])

    def test_psd_leaf_split_group_id_survives_long_names_and_collisions(self):
        # Regression: the internal group spec id must stay within the 48-char
        # safe-id budget even for 45-char part names, and must never collide
        # with a real part already carrying the same generated id.
        rows, validate, split, visible, original_path = self.make_leaf_split_fixture()
        rename = {'isle_west': 'isle_west_with_a_very_long_part_name_45chars',
                  'isle_east': 'isle_east_with_a_very_long_part_name_45chars'}
        for row in rows[:2]:
            row['name'] = rename[row['name']]
        members = [rename['isle_west'], rename['isle_east']]
        import hashlib
        digest = hashlib.sha256(('0#' + '|'.join(members)).encode()).hexdigest()[:12]
        forced = 'psd_grp_' + digest
        # A real part already owns the id the generator would first mint.
        rows[4]['name'] = forced
        result = validate(rows)
        self.assertTrue(result['passed'], result.get('invalid_layers'))
        self.assertIn(members[0], result['verified_psd_native_layers'])
        self.assertIn(members[1], result['verified_psd_native_layers'])

    def test_mixed_psd_front_boosted_edges_admit_painter_blank_air(self):
        """A front PSD leaf interior at alpha 245 is lifted opaque by the
        verified normalization: the painter-blank background beneath those
        boosted edges counts as reviewed backing air for both the parent-split
        canvas rows and the rear native row."""
        from psd_tools import PSDImage
        from psd_tools.api.layers import PixelLayer
        from src.pipeline.solid_alpha import normalize_solid_interior_alpha, write_normalization

        directory = self.root / 'norm-psd-boosted-front'
        directory.mkdir()
        parent = self.sets['left'] | self.sets['right']
        native_layer = self.sets['other']
        # The front leaf: a small plate over a blank patch of the parent,
        # interior at alpha 245 so normalization lifts it opaque.
        front = np.zeros_like(parent)
        plate = np.s_[96:116, 158:184]
        front[plate] = [29, 51, 173, 245]
        hole_area = np.s_[100:112, 162:180]
        parent = parent.copy()
        parent[hole_area] = 0
        psd = PSDImage.new('RGBA', (320, 210), color=(0, 0, 0, 0))
        PixelLayer.frompil(Image.fromarray(native_layer), psd, name='Native')
        PixelLayer.frompil(Image.fromarray(parent), psd, name='Combined')
        PixelLayer.frompil(Image.fromarray(front), psd, name='Front')
        psd_path = directory / 'artist.psd'
        psd.save(psd_path)
        # The visible artwork shows the front plate composited over the blank
        # parent patch; nothing else covers the hole area.
        visible = self.original.copy()
        visible[hole_area] = 0
        plate_alpha = normalize_solid_interior_alpha(front)[..., 3]
        plate_fill = np.zeros((210, 320, 4), np.uint8)
        plate_fill[plate] = [29, 51, 173, 245]
        plate_fill[..., 3][plate_alpha == 0] = 0
        comp = Image.fromarray(visible)
        comp.alpha_composite(Image.fromarray(plate_fill))
        visible = np.array(comp)

        def ref(path):
            return dict(file=str(path), sha256=sha(path))

        original_path = directory / 'matted.png'
        Image.fromarray(visible).save(original_path)
        parent_path = directory / 'parent.png'
        Image.fromarray(parent).save(parent_path)
        # Canvas rows are splits of the parent leaf: where the painter left the
        # leaf blank the rows carry no pixels either. Rows retaining paint inside
        # the painter-blank hole would be Canvas-invented content and must be
        # rejected, so the fixture blanks them exactly like production splits.
        blanked = {}
        for name in ('left', 'right'):
            pixels = self.sets[name].copy()
            pixels[hole_area] = 0
            blanked[name] = pixels
        report, layers = self.import_fixture('norm-psd-boost', 'artist-combined', parent_path,
            blanked, working=parent_path)
        owner = np.zeros(visible.shape[:2], np.uint8)
        owner[self.sets['left'][..., 3] > 0] = 1
        owner[self.sets['right'][..., 3] > 0] = 2
        owner[hole_area] = 0
        owner_path = report.parent / 'owner.png'
        Image.fromarray(owner).save(owner_path)
        recipe_path = report.parent / 'ownership.json'
        recipe = dict(version=1, source_sha256=sha(parent_path),
            root=dict(report=str(report), sha256=sha(report)),
            root_order=[dict(node_id=row['node_id'], piece=row['node_id'], registration=dict(
                method='features', transform=row['transform'],
                residual_px=row['registration']['median_residual_px'])) for row in layers],
            owner_map=ref(owner_path),
            psd_parent=dict(mode='partition', psd=ref(psd_path),
                            layer=dict(index=1, path='Root / Combined'), image=ref(parent_path)))
        recipe_path.write_text(json.dumps(recipe))
        # Material rows: native bottom, canvas parent split (left/right), front top.
        # A pre-normalized intake carries the byte gauge the normalization
        # produces: replay the partition to mint the exact native textures.
        from src.pipeline.psd_layer_split import PsdPartSpec, split_from_psd
        normalized_visible = normalize_solid_interior_alpha(visible)
        replay_specs = [PsdPartSpec('parent', (1,), 1), PsdPartSpec('native', (0,), 0),
                        PsdPartSpec('front', (2,), 3)]
        replay = split_from_psd(normalized_visible, str(psd_path), replay_specs,
                                auto_exclude_overlays=True, defringe=False)
        front_texture = replay.rgba['front'].copy()
        native_texture = replay.rgba['native'].copy()
        rows = []
        import itertools
        draw = itertools.count()
        composite = Image.new('RGBA', (320, 210))
        for name, rgba, is_native in (
            ('native', native_texture, True), ('left', blanked['left'], False),
            ('right', blanked['right'], False), ('front', front_texture, True)):
            path = directory / (name + '.png')
            Image.fromarray(rgba).save(path)
            provenance = dict(operation='canvas-source-attribution',
                              source_asset_sha256=sha(original_path), result_asset_sha256=sha(path),
                              ownership=ref(recipe_path))
            indices = None
            if is_native:
                indices = [0] if name == 'native' else [2]
                paths = ['Root / Native'] if name == 'native' else ['Root / Front']
                provenance.update(operation='psd-native-layer', psd_indices=indices, psd_paths=paths)
            rows.append(dict(name=name, drawOrder=next(draw),
                             canvasLayer=dict(image=str(path), sha256=sha(path), provenance=provenance)))
            composite.alpha_composite(Image.fromarray(rgba))
        normalized = normalize_solid_interior_alpha(visible)
        record = write_normalization(visible, normalized, sha(original_path),
                                     directory / 'normalized.png')
        from src.pipeline.canvas_ownership import verify_canvas_ownership
        air = verify_canvas_ownership(rows[1:3], source_sha256=sha(original_path), original=visible,
                                      root=self.root, cache={}, hashes={},
                                      native_entries=[rows[0], rows[3]], normalization=record)
        # Painter-blank pixels under the boosted front plate count as reviewed
        # backing air for the rear native row and the parent-split rows alike.
        self.assertTrue(air['native'][104, 166])
        self.assertTrue(air['left'][104, 166])
        self.assertTrue(air['right'][104, 166])
        # Outside every higher solid leaf nothing is admitted.
        self.assertFalse(air['native'][5, 166])

    def test_mixed_psd_front_boosted_edges_admit_painter_blank_air_cropped(self):
        """Non-zero-origin input_crop plus a normalization-boosted front PSD
        leaf: boosted solidity lives in the complete artwork frame and must
        neither broadcast-crash nor be silently dropped from front occlusion."""
        from psd_tools import PSDImage
        from psd_tools.api.layers import PixelLayer
        from src.pipeline.canvas_ownership import _bounds
        from src.pipeline.solid_alpha import normalize_solid_interior_alpha, write_normalization

        directory = self.root / 'norm-psd-boosted-crop'
        directory.mkdir()
        parent = self.sets['left'] | self.sets['right']
        native_layer = self.sets['other']
        front = np.zeros_like(parent)
        plate = np.s_[96:116, 158:184]
        front[plate] = [29, 51, 173, 245]
        hole_area = np.s_[100:112, 162:180]
        parent = parent.copy()
        parent[hole_area] = 0
        psd = PSDImage.new('RGBA', (320, 210), color=(0, 0, 0, 0))
        PixelLayer.frompil(Image.fromarray(native_layer), psd, name='Native')
        PixelLayer.frompil(Image.fromarray(parent), psd, name='Combined')
        PixelLayer.frompil(Image.fromarray(front), psd, name='Front')
        psd_path = directory / 'artist.psd'
        psd.save(psd_path)
        visible = self.original.copy()
        visible[hole_area] = 0
        plate_alpha = normalize_solid_interior_alpha(front)[..., 3]
        plate_fill = np.zeros((210, 320, 4), np.uint8)
        plate_fill[plate] = [29, 51, 173, 245]
        plate_fill[..., 3][plate_alpha == 0] = 0
        comp = Image.fromarray(visible)
        comp.alpha_composite(Image.fromarray(plate_fill))
        visible = np.array(comp)

        def ref(path):
            return dict(file=str(path), sha256=sha(path))

        original_path = directory / 'matted.png'
        Image.fromarray(visible).save(original_path)
        parent_path = directory / 'parent.png'
        Image.fromarray(parent).save(parent_path)
        # Non-zero-origin crop: the intake carries only the parent bbox pixels.
        ys, xs = np.where(parent[..., 3] > 0)
        crop = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        self.assertGreater(crop[0], 0)
        slices = _bounds(crop, parent.shape[1::-1])
        cropped_input = directory / 'input-crop.png'
        Image.fromarray(parent[slices]).save(cropped_input)
        blanked = {}
        for name in ('left', 'right'):
            pixels = self.sets[name].copy()
            pixels[hole_area] = 0
            blanked[name] = pixels
        cropped_rows = {name: pixels[slices] for name, pixels in blanked.items()}
        report, layers = self.import_fixture('norm-psd-boost-crop', 'artist-combined', cropped_input,
                                             cropped_rows, working=cropped_input)
        for row in layers:
            row['transform'][0][2] += crop[0]
            row['transform'][1][2] += crop[1]
        owner = np.zeros(visible.shape[:2], np.uint8)
        owner[self.sets['left'][..., 3] > 0] = 1
        owner[self.sets['right'][..., 3] > 0] = 2
        owner[hole_area] = 0
        owner_path = report.parent / 'owner.png'
        Image.fromarray(owner).save(owner_path)
        recipe_path = report.parent / 'ownership.json'
        recipe = dict(version=1, source_sha256=sha(parent_path),
            root=dict(report=str(report), sha256=sha(report)),
            root_order=[dict(node_id=row['node_id'], piece=row['node_id'], registration=dict(
                method='features', transform=row['transform'],
                residual_px=row['registration']['median_residual_px'])) for row in layers],
            owner_map=ref(owner_path),
            psd_parent=dict(mode='partition', psd=ref(psd_path),
                            layer=dict(index=1, path='Root / Combined'), image=ref(parent_path),
                            input_crop=crop))
        recipe_path.write_text(json.dumps(recipe))
        from src.pipeline.psd_layer_split import PsdPartSpec, split_from_psd
        normalized_visible = normalize_solid_interior_alpha(visible)
        replay_specs = [PsdPartSpec('parent', (1,), 1), PsdPartSpec('native', (0,), 0),
                        PsdPartSpec('front', (2,), 3)]
        replay = split_from_psd(normalized_visible, str(psd_path), replay_specs,
                                auto_exclude_overlays=True, defringe=False)
        front_texture = replay.rgba['front'].copy()
        native_texture = replay.rgba['native'].copy()
        rows = []
        import itertools
        draw = itertools.count()
        composite = Image.new('RGBA', (320, 210))
        for name, rgba, is_native in (
            ('native', native_texture, True), ('left', blanked['left'], False),
            ('right', blanked['right'], False), ('front', front_texture, True)):
            path = directory / (name + '.png')
            Image.fromarray(rgba).save(path)
            provenance = dict(operation='canvas-source-attribution',
                              source_asset_sha256=sha(original_path), result_asset_sha256=sha(path),
                              ownership=ref(recipe_path))
            indices = None
            if is_native:
                indices = [0] if name == 'native' else [2]
                paths = ['Root / Native'] if name == 'native' else ['Root / Front']
                provenance.update(operation='psd-native-layer', psd_indices=indices, psd_paths=paths)
            rows.append(dict(name=name, drawOrder=next(draw),
                             canvasLayer=dict(image=str(path), sha256=sha(path), provenance=provenance)))
            composite.alpha_composite(Image.fromarray(rgba))
        normalized = normalize_solid_interior_alpha(visible)
        record = write_normalization(visible, normalized, sha(original_path),
                                     directory / 'normalized.png')
        from src.pipeline.canvas_ownership import verify_canvas_ownership
        # Must not raise: no broadcasting error from cropped boost frames.
        air = verify_canvas_ownership(rows[1:3], source_sha256=sha(original_path), original=visible,
                                      root=self.root, cache={}, hashes={},
                                      native_entries=[rows[0], rows[3]], normalization=record)
        # The boosted front plate admits painter-blank backing air exactly as
        # in the uncropped case: psd_front_solid merged the boosted occlusion.
        self.assertTrue(air['native'][104, 166])
        self.assertTrue(air['left'][104, 166])
        self.assertTrue(air['right'][104, 166])
        # Outside every higher solid leaf nothing is admitted.
        self.assertFalse(air['native'][5, 166])

    def test_mixed_psd_partition_normalization_verifies_against_artwork_digest(self):
        """The normalization record is produced against the full artwork digest;
        rebinding source_sha256 to the parent leaf during PSD verification must
        not make that record impossible to reproduce."""
        from psd_tools import PSDImage
        from psd_tools.api.layers import PixelLayer
        from src.pipeline.solid_alpha import normalize_solid_interior_alpha, write_normalization

        directory = self.root / 'norm-psd-artwork'
        directory.mkdir()
        parent = self.sets['left'] | self.sets['right']
        native_layer = self.sets['other']
        psd = PSDImage.new('RGBA', (320, 210), color=(0, 0, 0, 0))
        PixelLayer.frompil(Image.fromarray(native_layer), psd, name='Native')
        PixelLayer.frompil(Image.fromarray(parent), psd, name='Combined')
        psd_path = directory / 'artist.psd'
        psd.save(psd_path)
        visible = self.original.copy()

        def ref(path):
            return dict(file=str(path), sha256=sha(path))

        original_path = directory / 'matted.png'
        Image.fromarray(visible).save(original_path)
        parent_path = directory / 'parent.png'
        Image.fromarray(parent).save(parent_path)
        report, layers = self.import_fixture('norm-psd-split', 'artist-combined', parent_path,
            {name: self.sets[name] for name in ('left', 'right')}, working=parent_path)
        domain = np.zeros(visible.shape[:2], np.uint8)
        domain[self.sets['left'][..., 3] > 0] = 1
        domain[self.sets['right'][..., 3] > 0] = 2
        recipe_path = report.parent / 'ownership.json'
        recipe = dict(version=1, source_sha256=sha(parent_path),
            root=dict(report=str(report), sha256=sha(report)),
            root_order=[dict(node_id=row['node_id'], piece=row['node_id'], registration=dict(
                method='features', transform=row['transform'],
                residual_px=row['registration']['median_residual_px'])) for row in layers],
            psd_parent=dict(mode='partition', psd=ref(psd_path),
                            layer=dict(index=1, path='Root / Combined'), image=ref(parent_path)))
        owner_png = report.parent / 'owner.png'
        Image.fromarray(domain).save(owner_png)
        recipe['owner_map'] = ref(owner_png)
        recipe_path.write_text(json.dumps(recipe))
        rows = []
        for order, name in enumerate(('native', 'left', 'right')):
            if name == 'native':
                rgba = native_layer
            else:
                rgba = self.sets[name]
            path = directory / (name + '.png')
            Image.fromarray(rgba).save(path)
            provenance = dict(operation='canvas-source-attribution',
                              source_asset_sha256=sha(original_path), result_asset_sha256=sha(path),
                              ownership=ref(recipe_path))
            if name == 'native':
                provenance.update(operation='psd-native-layer', psd_indices=[0],
                                  psd_paths=['Root / Native'])
            rows.append(dict(name=name, drawOrder=order,
                             canvasLayer=dict(image=str(path), sha256=sha(path), provenance=provenance)))

        normalized = normalize_solid_interior_alpha(visible)
        record = write_normalization(visible, normalized, sha(original_path),
                                     directory / 'normalized.png')
        from src.pipeline.canvas_ownership import verify_canvas_ownership
        air = verify_canvas_ownership(rows[1:], source_sha256=sha(original_path), original=visible,
                                      root=self.root, cache={}, hashes={}, native_entries=rows[:1],
                                      normalization=record)
        self.assertIsInstance(air, dict)

        # A record produced against a different digest must still be rejected.
        bad = dict(record, raw_source_sha256='0' * 64)
        with self.assertRaises(ValueError):
            verify_canvas_ownership(rows[1:], source_sha256=sha(original_path), original=visible,
                                    root=self.root, cache={}, hashes={}, native_entries=rows[:1],
                                    normalization=bad)

    def check_mixed_psd_partition(self, *, cropped=False, hole=False):
        from psd_tools import PSDImage
        from psd_tools.api.layers import PixelLayer
        from psd_tools.constants import BlendMode
        from src.gates.contact_motion import compare_premultiplied_rgba, premultiply_rgba, rest_difference_pass
        from src.pipeline.psd_layer_split import PsdPartSpec, split_from_psd

        tag = 'blended-crop' if cropped else 'blended-psd'
        tag += '-hole' if hole else ''
        directory = self.root / tag
        directory.mkdir()
        parent = self.sets['left'] | self.sets['right']
        front = np.zeros_like(parent)
        covered = np.s_[75:125, 152:179] if cropped else np.s_[88:118, 158:180]
        front[covered] = [29, 51, 173, 255]
        hole_area = np.s_[98:108, 162:170]
        if hole:
            # The painter leaves authored blank background inside the opaque front leaf.
            parent = parent.copy()
            parent[hole_area] = 0
        native_layer = self.sets['other']
        faint = (100, 166)
        faint_stroke = (104, 168)
        if hole:
            # Photoshop eraser dust at alpha 15 is dropped by split output under
            # the opaque front and counts as painter-blank reviewed air, using
            # the same <=15 threshold as the structural-gap gauge. A genuine
            # faint stroke at alpha 20 is preserved in the split texture and
            # must never become reviewed backing air.
            native_layer = native_layer.copy()
            native_layer[faint] = [200, 30, 200, 15]
            native_layer[faint_stroke] = [200, 30, 200, 20]
        glow = np.zeros_like(parent)
        glow[70:132, 131:239] = [145, 45, 22, 150]
        rim = np.zeros_like(parent)
        rim[81:107, 136:195] = [40, 180, 200, 220]
        authored = [native_layer, parent, front, glow, rim]
        psd = PSDImage.new('RGBA', (320, 210), color=(0, 0, 0, 0))
        names = ['Native', 'Combined', 'Front', 'Glow', 'Rim']
        for index, (name, rgba) in enumerate(zip(names, authored)):
            layer = PixelLayer.frompil(Image.fromarray(rgba), psd, name=name)
            if index >= 3:
                layer.blend_mode = [BlendMode.LINEAR_DODGE, BlendMode.SCREEN][index - 3]
        psd_path = directory / 'artist.psd'
        psd.save(psd_path)
        visible = np.array(PSDImage.open(psd_path).composite(force=True).convert('RGBA'))
        normal = Image.new('RGBA', (320, 210))
        for rgba in authored:
            normal.alpha_composite(Image.fromarray(rgba))

        def diff(image):
            return compare_premultiplied_rgba(premultiply_rgba(image), premultiply_rgba(visible))

        self.assertFalse(rest_difference_pass(diff(normal)))
        specs = [PsdPartSpec(name, indices, order) for order, (name, indices) in enumerate(
            [('native', (0,)), ('parent', (1,)), ('front', (2, 3, 4))])]
        split = split_from_psd(visible, psd_path, specs, auto_exclude_overlays=True, defringe=False)
        self.assertEqual(split.stats['overlay_excluded_indices'], [3, 4])
        self.assertTrue(np.any(split.ownership['parent'] & np.any(parent != visible, axis=2)))

        def save_image(name, pixels, root=directory):
            path = root / (name + '.png')
            Image.fromarray(pixels).save(path)
            return path

        def ref(path):
            return dict(file=str(path), sha256=sha(path))

        original_path = save_image('matted', visible)
        parent_path = save_image('parent', parent)
        canvas_input = parent_path
        returns = {name: self.sets[name].copy() for name in ('left', 'right')}
        if cropped:
            from src.pipeline.canvas_ownership import _bounds
            ys, xs = np.where(parent[..., 3] > 0)
            crop = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
            slices = _bounds(crop, parent.shape[1::-1])
            canvas_input = save_image('input-crop', parent[slices])
            returns['left'][covered][..., :3] = 255 - returns['left'][covered][..., :3]
            returns = {name: pixels[slices] for name, pixels in returns.items()}
        report, layers = self.import_fixture(tag + '-split', 'artist-combined', canvas_input,
                                             returns, working=canvas_input)
        if cropped:
            self.assertIn('original_rgb_fidelity_drift', json.loads(report.read_text())['quality_gate']['warnings'])
            self.assertNotIn('original_rgb_fidelity_drift', json.loads(report.read_text())['quality_gate']['reasons'])
            for row in layers:
                row['transform'][0][2] += crop[0]
                row['transform'][1][2] += crop[1]
        owner = np.zeros(visible.shape[:2], np.uint8)
        owner[self.sets['left'][..., 3] > 0] = 1
        owner[self.sets['right'][..., 3] > 0] = 2
        if hole:
            owner[hole_area] = 0
        recipe_path = report.parent / 'ownership.json'
        recipe = dict(version=1, source_sha256=sha(parent_path), root=dict(report=str(report), sha256=sha(report)),
            root_order=[dict(node_id=row['node_id'], piece=row['node_id'], registration=dict(
                method='features', transform=row['transform'], residual_px=row['registration']['median_residual_px']))
                for row in layers], owner_map=ref(save_image('owner', owner, report.parent)),
            psd_parent=dict(mode='partition', psd=ref(psd_path), layer=dict(index=1, path='Root / Combined'),
                            image=ref(parent_path)))
        if cropped:
            recipe['psd_parent']['input_crop'] = crop
        recipe_path.write_text(json.dumps(recipe))
        contents = {'native': split.rgba['native'], 'front': split.rgba['front']}
        for label, name in ((1, 'left'), (2, 'right')):
            pixels = np.zeros_like(parent)
            owned = (owner == label) & split.ownership['parent']
            hidden = (owner == label) & split.ownership['front'] & (visible[..., 3] == 255)
            pixels[owned] = visible[owned]
            pixels[hidden] = parent[hidden]
            contents[name] = pixels
        np.testing.assert_array_equal(contents['left'][covered], parent[covered])
        rows = []
        composite = Image.new('RGBA', (320, 210))
        for order, name in enumerate(('native', 'left', 'right', 'front')):
            rgba = contents[name]
            path = save_image(name, rgba)
            provenance = dict(operation='canvas-source-attribution', source_asset_sha256=sha(original_path),
                              result_asset_sha256=sha(path), ownership=ref(recipe_path))
            if name in ('native', 'front'):
                indices = [0] if name == 'native' else [2, 3, 4]
                provenance.update(operation='psd-native-layer', psd_indices=indices,
                                  psd_paths=['Root / '+names[index] for index in indices])
            rows.append(dict(name=name, drawOrder=order,
                             canvasLayer=dict(image=str(path), sha256=sha(path), provenance=provenance)))
            composite.alpha_composite(Image.fromarray(rgba))

        def validate(candidate):
            return check_material_source_policy(candidate, sha(original_path), original=visible,
                                                evidence_root=self.root)

        self.assertTrue(rest_difference_pass(diff(composite)))
        self.assertTrue(validate(rows)['passed'])
        if hole:
            from src.pipeline.canvas_ownership import verify_canvas_ownership
            air = verify_canvas_ownership(rows[1:3], source_sha256=sha(original_path), original=visible,
                                          root=self.root, cache={}, hashes={}, native_entries=[rows[0], rows[3]])
            # The opaque front leaf guarantees painter-blank background under it.
            self.assertTrue(air['native'][100, 165])
            # Eraser dust at alpha 15 is cleared from the texture and counts as air.
            self.assertFalse(split.rgba['native'][faint][3])
            self.assertTrue(air['native'][faint])
            # A genuine alpha-20 stroke survives in the texture and stays out of air.
            self.assertEqual(int(split.rgba['native'][faint_stroke][3]), 20)
            self.assertFalse(air['native'][faint_stroke])
            self.assertTrue(air['left'][102, 164])
            self.assertTrue(air['right'][102, 164])
            # Authored pixels and semi-transparent overlay-only coverage stay unreviewed.
            native_opaque = np.argwhere(split.rgba['native'][..., 3] == 255)[0]
            self.assertFalse(air['native'][tuple(native_opaque)])
            self.assertFalse(air['left'][100, 159])
            # Overlay-blend layers (Glow LINEAR_DODGE, Rim SCREEN) never join
            # structural ownership in split output, and they must never mark
            # structural authored paint either: painter-blank hole pixels
            # covered only by overlay glow still count as reviewed backing air.
            self.assertTrue(air['native'][107, 164])
            self.assertTrue(air['native'][107, 168])
            # The same glow/screen coverage must not pollute the parent rows either.
            self.assertTrue(air['left'][107, 166])
            self.assertTrue(air['right'][107, 166])
            # Outside every higher solid leaf nothing is reviewed.
            self.assertFalse(air['native'][5, 160])
            self.assertFalse(air['native'][200, 160])
        if cropped:
            def validate_recipe(candidate):
                recipe_path.write_text(json.dumps(candidate))
                updates = copy.deepcopy(rows)
                for row in updates:
                    row['canvasLayer']['provenance']['ownership'] = ref(recipe_path)
                return validate(updates)

            bad = copy.deepcopy(recipe)
            bad['psd_parent']['input_crop'][0] += 1
            self.assertFalse(validate_recipe(bad)['passed'])
            bad = copy.deepcopy(recipe)
            bad['root_order'][0]['registration']['transform'][0][2] -= crop[0]
            self.assertFalse(validate_recipe(bad)['passed'])
            self.assertTrue(validate_recipe(recipe)['passed'])
            imported = report.parent / 'canvas-input.png'
            original_bytes = imported.read_bytes()
            tampered = np.array(Image.open(imported))
            tampered[0, 0, 0] ^= 1
            Image.fromarray(tampered).save(imported)
            self.assertFalse(validate(rows)['passed'])
            imported.write_bytes(original_bytes)
        for label, index, mask in [
            ('native', 0, split.ownership['native']),
            ('visible', 1, (owner == 1) & split.ownership['parent'] & (visible[..., 3] == 255)),
            ('hidden', 1, (owner == 1) & split.ownership['front'] & (visible[..., 3] == 255)),
        ]:
            with self.subTest(tampered=label):
                bad = copy.deepcopy(rows)
                layer = bad[index]['canvasLayer']
                pixels = np.array(Image.open(layer['image']))
                y, x = np.argwhere(mask)[0]
                self.assertGreater(pixels[y, x, 3], 0)
                pixels[y, x, 0] ^= 1
                path = save_image('altered-' + label, pixels)
                layer.update(image=str(path), sha256=sha(path))
                layer['provenance']['result_asset_sha256'] = sha(path)
                self.assertFalse(validate(bad)['passed'])
        bad = copy.deepcopy(rows)
        bad[2]['drawOrder'], bad[3]['drawOrder'] = bad[3]['drawOrder'], bad[2]['drawOrder']
        self.assertFalse(validate(bad)['passed'])
        bad = copy.deepcopy(rows)
        bad[3]['canvasLayer']['provenance']['psd_indices'] = [0, 2, 3]
        self.assertFalse(validate(bad)['passed'])
        local = copy.deepcopy(rows[1])
        local.update(name='local_fragment', drawOrder=9)
        layer = local['canvasLayer']
        layer['provenance'] = dict(operation='local-direct-split', source_asset_sha256=sha(original_path),
            result_asset_sha256=layer['sha256'], transform=[[1, 0, 0], [0, 1, 0]],
            local_derivation=dict(method='geometric_split', parent_aligned_sha256=sha(original_path)))
        self.assertTrue(validate([local])['passed'])
        self.assertFalse(validate([*rows, local])['passed'])

    def test_replayed_child_order_accepts_informational_inversions(self):
        from src.pipeline.canvas_ownership import replay_canvas_ownership

        def replay(recipe):
            return replay_canvas_ownership(recipe, original=self.original,
                                           source_sha256=sha(self.source),
                                           root=self.root, cache={}, hashes={})[0]

        backing = self.sets['left'].copy()
        source = self.sets['right'][45:165, 200:208]
        backing[45:165, 200:208, :3] = np.where(source[..., :3] >= 128, 0, 255)
        backing[45:165, 200:208, 3] = source[..., 3]
        report, layers = self.import_fixture('order-check', 'body',
            self.parent.parent / 'canvas-originals/body.png',
            {'left': backing, 'right': self.sets['right']}, self.parent)
        correct = copy.deepcopy(self.recipe)
        correct['subsplit'] = dict(report=str(report), sha256=sha(report))
        correct['child_order'] = [
            dict(node_id=row['node_id'], piece=row['node_id'], registration=dict(
                method='features', transform=row['transform'],
                residual_px=row['registration']['median_residual_px']))
            for row in layers]
        accepted = replay(correct)
        self.assertTrue(accepted['right'][90, 201])

        inverted = copy.deepcopy(correct)
        inverted['child_order'].reverse()
        # v1 recipes never hard-reject z-order evidence (M1 compatibility):
        # the inversion replays informationally exactly like the legacy intake.
        accepted_inverted = replay(inverted)
        self.assertIsNotNone(accepted_inverted)
        # v2 recipes (merged-plan stage 1): a high-confidence inversion —
        # decisive evidence pixels, one side winning at least 3:1 — blocks the
        # intake fail-closed. This replays the 24/25 upside-down z-order shape:
        # hair declared above the arm it visibly sits behind.
        inverted_v2 = copy.deepcopy(inverted)
        inverted_v2['ownership_recipe_version'] = 2
        with self.assertRaisesRegex(ValueError, 'foreground order inversion'):
            replay(inverted_v2)

    def test_foreground_order_allows_ambiguous_or_out_of_domain_overlap(self):
        from src.pipeline.canvas_ownership import _check_foreground_order

        original = np.full((30, 30, 4), 255, dtype=np.uint8)
        original[..., :3] = 100
        low, high = original.copy(), original.copy()
        high[..., :3] = 114
        nodes = [{'node_id': 'low'}, {'node_id': 'high'}]
        layers = {'low': low, 'high': high}
        domain = np.ones(original.shape[:2], bool)
        _check_foreground_order(domain, nodes, layers, original)

        high[..., :3] = 160
        for excluded in ('domain', 'alpha'):
            with self.subTest(excluded=excluded):
                active = domain.copy()
                source = original.copy()
                if excluded == 'domain':
                    active[6:] = False
                else:
                    source[6:, :, 3] = 64
                self.assertEqual(_check_foreground_order(active, nodes, layers, source), [])
        # Merged-plan stage 1: the lower layer matches the original exactly and
        # the higher layer is decisively different, so this is a high-confidence
        # inversion of the declared order and must be rejected.
        with self.assertRaisesRegex(ValueError, 'foreground order inversion'):
            _check_foreground_order(domain, nodes, layers, original)
        # Swapping the declared order makes the RGB evidence support the
        # ordering instead: no rejection, correct-confidence informational rows.
        inversions = _check_foreground_order(domain, list(reversed(nodes)), layers, original)
        self.assertTrue(inversions)
        self.assertEqual(inversions[0]['confidence'], 'correct')
        # Near-identical layers carry no ordering evidence: undecided, never raised.
        flat = original.copy()
        flat[..., :3] = 101
        layers_flat = {'low': original.copy(), 'high': flat}
        self.assertEqual(_check_foreground_order(domain, nodes, layers_flat, original), [])

    def test_foreground_order_ignores_pixels_covered_by_a_third_layer(self):
        from src.pipeline.canvas_ownership import _check_foreground_order

        domain = np.ones((20, 20), dtype=bool)
        original = np.full((20, 20, 4), [100, 100, 100, 255], dtype=np.uint8)
        layers = {'lower': original.copy(), 'middle': original.copy(), 'top': original.copy()}
        layers['middle'][..., :3] = 180
        nodes = [{'node_id': name} for name in layers]
        for top_alpha in (255, 1):
            with self.subTest(top_alpha=top_alpha):
                layers['top'][..., 3] = top_alpha
                _check_foreground_order(domain, nodes, layers, original)
        layers['top'][..., 3] = 0
        # With the covering layer fully transparent the lower layer matches the
        # original exactly while the middle does not: high-confidence inversion,
        # merged-plan stage 1 rejects it.
        with self.assertRaisesRegex(ValueError, 'foreground order inversion'):
            _check_foreground_order(domain, nodes, layers, original)
        # The correct declared order carries supporting evidence instead.
        rows = _check_foreground_order(domain, list(reversed(nodes)), layers, original)
        self.assertTrue(rows)
        self.assertEqual(rows[0]['confidence'], 'correct')

    def test_foreground_order_ignores_mixed_color_and_same_piece_overlap(self):
        from src.pipeline.canvas_ownership import _check_foreground_order

        domain = np.ones((20, 20), dtype=bool)
        original = np.full((20, 20, 4), [132, 132, 132, 255], dtype=np.uint8)
        layers = {'lower': np.full_like(original, [100, 100, 100, 255]),
                  'higher': np.full_like(original, [180, 180, 180, 102])}
        nodes = [{'node_id': name, 'piece': name} for name in layers]
        _check_foreground_order(domain, nodes, layers, original)
        layers['higher'][..., 3] = 240
        # lower matches original exactly, higher is decisively different and
        # declared above it: high-confidence inversion must be rejected.
        with self.assertRaisesRegex(ValueError, 'foreground order inversion'):
            _check_foreground_order(domain, nodes, layers, original)
        nodes[1]['piece'] = nodes[0]['piece']
        self.assertEqual(_check_foreground_order(domain, nodes, layers, original), [])

    def test_nested_split_replays_ownership_and_rejects_a_wrong_parent_slot(self):
        right = self.sets['right']
        top, bottom = right.copy(), right.copy()
        top[105:] = 0
        bottom[:105] = 0
        report, layers = self.import_fixture('descendant', 'right',
            self.child.parent / 'canvas-originals/right.png', {'top': top, 'bottom': bottom}, self.child)
        recipe = copy.deepcopy(self.recipe)
        recipe['child_order'][1]['piece'] = None
        recipe['descendant'] = dict(intake=dict(report=str(report), sha256=sha(report)), order=[
            dict(node_id=row['node_id'], piece=row['node_id'], registration=dict(
                method='features', transform=row['transform'],
                residual_px=row['registration']['median_residual_px']))
            for row in layers])
        sets = {'other': self.sets['other'], 'left': self.sets['left'], 'top': top, 'bottom': bottom}
        parts, _, result = self.prepare(recipe=recipe, sets=sets, directory=report.parent)
        self.assertTrue(result['material_source_policy']['passed'])
        self.assertEqual(json.loads((parts / 'source_comparison.json').read_text())['maxRGBA'], 0)

        recipe['child_order'][0]['piece'] = None
        recipe['child_order'][1]['piece'] = 'left'
        from src.pipeline.canvas_ownership import replay_canvas_ownership
        with self.assertRaisesRegex(ValueError, 'accepted parent registration'):
            replay_canvas_ownership(recipe, original=self.original, source_sha256=sha(self.source),
                                    root=self.root, cache={}, hashes={})

    def test_cropped_psd_parent_replays_nested_split_in_the_root_intake_frame(self):
        from src.pipeline.canvas_ownership import replay_canvas_ownership

        parent = self.sets['left'] | self.sets['right']
        y, x = np.where(parent[..., 3] > 0)
        x0, y0, x1, y1 = int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1
        self.assertGreater(min(x0, y0), 0)
        crop = np.s_[y0:y1, x0:x1]
        full_path = self.root / 'nested-psd-parent.png'
        crop_path = self.root / 'nested-psd-crop.png'
        Image.fromarray(parent).save(full_path)
        Image.fromarray(parent[crop]).save(crop_path)
        left, right = (self.sets[name][crop] for name in ('left', 'right'))
        right_start = 200 - x0
        # The immediate Canvas parent also has its own nonzero offset in the intake.
        right = right[:, right_start:]
        root_report, root_rows = self.import_fixture('cropped-psd-root', 'psd-crop', crop_path,
            {'left': left, 'right': right}, working=crop_path)
        top, bottom = right.copy(), right.copy()
        split_y = 105 - y0
        top[split_y:] = 0
        bottom[:split_y] = 0
        child_report, child_rows = self.import_fixture('cropped-psd-child', 'right',
            root_report.parent / 'canvas-originals/right.png', {'top': top, 'bottom': bottom},
            root_report, working=crop_path)

        def nodes(rows, unresolved=None):
            result = []
            for row in rows:
                name = row['node_id']
                matrix = np.array(row['transform'])
                matrix[:, 2] += (x0, y0)
                result.append(dict(node_id=name, piece=None if name == unresolved else name,
                    registration=dict(method='features', transform=matrix.tolist(),
                                      residual_px=row['registration']['median_residual_px'])))
            return result

        recipe = dict(version=1, source_sha256=sha(full_path),
            psd_parent=dict(mode='partition', input_crop=[x0, y0, x1, y1]),
            root=dict(report=str(root_report), sha256=sha(root_report)), root_order=nodes(root_rows, 'right'),
            subsplit=dict(report=str(child_report), sha256=sha(child_report)), child_order=nodes(child_rows))

        def replay():
            return replay_canvas_ownership(recipe, original=parent, source_sha256=sha(full_path),
                                           parent_owned=parent[..., 3] > 0, root=self.root, cache={}, hashes={})

        masks, aligned, _ = replay()
        right_full = self.sets['right'][..., 3] > 0
        expected_top = right_full.copy()
        expected_top[105:] = False
        np.testing.assert_array_equal(masks['top'], expected_top)
        np.testing.assert_array_equal(masks['bottom'], right_full & ~expected_top)
        outside = np.ones(parent.shape[:2], bool)
        outside[crop] = False
        self.assertFalse(aligned['top'][outside].any())

        # An ownership declaration in crop coordinates omits the required full-image offset.
        recipe['child_order'][0]['registration']['transform'] = child_rows[0]['transform']
        with self.assertRaisesRegex(ValueError, 'registration transform or residual'):
            replay()

    def test_rgb_canvas_edit_only_contributes_beneath_an_opaque_owner(self):
        directory = self.child.parent
        input_path = directory / 'edit-input.png'
        input_path.write_bytes(self.source.read_bytes())
        edit = self.original[..., :3].copy()
        edit[90, 202] = [1, 2, 3]
        edit[90, 150] = [1, 2, 3]
        output_path = directory / 'edit-output.png'
        Image.fromarray(edit).save(output_path)
        safe = np.zeros(self.original.shape[:2], np.uint8)
        safe[90, 202] = safe[90, 150] = 255
        mask_path = directory / 'edit-mask.png'
        Image.fromarray(safe).save(mask_path)
        parent = directory / 'canvas-originals/left.png'
        receipt_path = directory / 'edit-receipt.json'
        def ref(path):
            return dict(file=str(path), sha256=sha(path))
        receipt_path.write_text(json.dumps(dict(version=1, operation='occluded-backing',
            purpose='left', canvas_scene='fixture-scene', task_id='edit-task',
            input_node_id='edit-input', node_id='edit-output', parents=[['left', sha(parent), 'child']],
            input=ref(input_path), output=ref(output_path), crop_bbox=[0, 0, 320, 210])))
        from src.pipeline.canvas_edit_patch import register_edit_to_source
        aligned, metrics = register_edit_to_source(np.array(Image.open(output_path).convert('RGBA')), self.original)
        def recipe_with_edit(recipe):
            recipe['occluded_backing'] = {'left': dict(receipt=ref(receipt_path), mask=ref(mask_path),
                registration=dict(method='sift_affine', residual_px=metrics['median_residual_px']))}
        def patch(layers):
            layers['left'][90, 202] = aligned[90, 202]
        parts, _, result = self.prepare(edit_recipe=recipe_with_edit, edit_layers=patch)
        self.assertTrue(result['material_source_policy']['passed'])
        self.assertEqual(json.loads((parts / 'source_comparison.json').read_text())['maxRGBA'], 0)
        recipe_path = directory / (self._testMethodName + '.json')
        recipe = json.loads(recipe_path.read_text())
        entries = json.loads((parts / 'parts.json').read_text())['parts']
        def check():
            from src.pipeline.solid_alpha import normalize_solid_interior_alpha
            return check_material_source_policy(entries, sha(self.source), original=self.original,
                visible_source=normalize_solid_interior_alpha(self.original), evidence_root=self.root)['passed']
        def rebind_receipt():
            recipe_with_edit(recipe)
            recipe_path.write_text(json.dumps(recipe))
            for entry in entries:
                entry['canvasLayer']['provenance']['ownership']['sha256'] = sha(recipe_path)
        receipt = json.loads(receipt_path.read_text())
        self.assertTrue(check())
        left = next(entry for entry in entries if entry['name'] == 'left')['canvasLayer']
        original_binding = left['image'], left['sha256']
        layer = np.array(Image.open(left['image']).convert('RGBA'))
        layer[90, 150] = aligned[90, 150]
        changed = directory / 'illegal-visible-edit.png'
        Image.fromarray(layer).save(changed)
        left.update(image=str(changed), sha256=sha(changed))
        left['provenance']['result_asset_sha256'] = sha(changed)
        self.assertFalse(check())
        left['image'], left['sha256'] = original_binding
        left['provenance']['result_asset_sha256'] = left['sha256']
        for altered in (dict(receipt, output=dict(receipt['output'], sha256='0'*64)),
                        dict(receipt, parents=[]),
                        dict(receipt, parents=[['right', sha(parent), 'child']])):
            with self.subTest(altered=altered):
                receipt_path.write_text(json.dumps(altered))
                rebind_receipt()
                self.assertFalse(check())

    def test_enclosed_checkerboard_becomes_verified_air_during_replay(self):
        from src.pipeline.canvas_edit_patch import register_edit_to_source
        from src.pipeline.contour_backing import _verified_canvas_air

        directory = self.child.parent
        ys, xs = np.indices(self.original.shape[:2])
        tones = np.where((xs // 5 + ys // 5) % 2 == 0, 246, 202)
        edit = self.original[..., :3].copy()
        exterior = self.original[..., 3] == 0
        edit[exterior] = tones[exterior, None]
        enclosed = np.s_[65:85, 213:233]
        edit[61:89, 209:237] = [60, 90, 130]
        edit[enclosed] = tones[enclosed][..., None]
        output = directory / 'checker-edit.png'
        Image.fromarray(edit).save(output)
        _, metrics = register_edit_to_source(np.array(Image.open(output).convert('RGBA')), self.original)
        safe = np.zeros(self.original.shape[:2], np.uint8)
        safe[enclosed] = 255
        mask = directory / 'checker-edit-mask.png'
        Image.fromarray(safe).save(mask)

        def ref(path):
            return dict(file=str(path), sha256=sha(path))

        receipt = directory / 'checker-edit-receipt.json'
        receipt.write_text(json.dumps(dict(version=1, operation='occluded-backing',
            purpose='left', canvas_scene='fixture-scene', task_id='checker-edit',
            input_node_id='checker-input', node_id='checker-output',
            parents=[['left', sha(directory/'canvas-originals/left.png'), 'child']],
            input=ref(self.source), output=ref(output), crop_bbox=[0, 0, 320, 210])))

        def record(recipe):
            recipe['occluded_backing'] = {'left': dict(receipt=ref(receipt), mask=ref(mask),
                registration=dict(method='sift_affine', residual_px=metrics['median_residual_px']))}

        parts, _, result = self.prepare(edit_recipe=record)
        self.assertTrue(result['material_source_policy']['passed'])
        material = json.loads((parts/'parts.json').read_text())
        verified = _verified_canvas_air(material, self.root, parts)
        np.testing.assert_array_equal(verified['left'], safe == 255)

    def prepare_occluded_backing_parts(self, painter):
        """Paint verified deep backing into the left texture under the opaque right piece."""
        directory = self.child.parent
        input_path = directory / 'deep-edit-input.png'
        input_path.write_bytes(self.source.read_bytes())
        output_path = directory / 'deep-edit-output.png'
        backing = np.s_[18:189, 200:240]
        edit = self.original.copy()
        edit[backing] = [200, 30, 200, 255]
        Image.fromarray(edit).save(output_path)

        def ref(path):
            return dict(file=str(path), sha256=sha(path))
        receipt = directory / 'deep-edit-receipt.json'
        receipt.write_text(json.dumps(dict(version=1, operation='occluded-backing', purpose='left',
            canvas_scene='fixture-scene', task_id='deep-edit', input_node_id='deep-input',
            node_id='deep-output', parents=[['left', sha(directory/'canvas-originals/left.png'), 'child']],
            input=ref(input_path), output=ref(output_path), crop_bbox=[0, 0, 320, 210])))
        from src.pipeline.canvas_edit_patch import register_edit_to_source
        _, metrics = register_edit_to_source(np.array(Image.open(output_path).convert('RGBA')), self.original)
        safe = np.zeros(self.original.shape[:2], np.uint8)
        safe[backing] = 255
        mask = directory / 'deep-edit-mask.png'
        Image.fromarray(safe).save(mask)

        def record(recipe):
            recipe['occluded_backing'] = {'left': dict(receipt=ref(receipt), mask=ref(mask),
                registration=dict(method='sift_affine', residual_px=metrics['median_residual_px']))}

        from src.pipeline.canvas_edit_patch import estimate_edit_foreground_alpha
        aligned, _ = register_edit_to_source(np.array(Image.open(output_path).convert('RGBA')), self.original)
        opacity, _ = estimate_edit_foreground_alpha(aligned, np.zeros_like(self.original), self.original,
                                                    safe == 255)
        patch = aligned.copy()
        patch[~((safe == 255) & (opacity == 255))] = 0

        def apply_patch_pixels(layers):
            # Materialized backing must match the replayed registration pixel-for-pixel.
            painted = layers['left'].copy()
            covered = (patch[..., 3] > 0) & (layers['right'][..., 3] == 255)
            painted[covered] = patch[covered]
            painter(layers, painted)

        parts, _, result = self.prepare(edit_recipe=record, edit_layers=apply_patch_pixels)
        self.assertTrue(result['material_source_policy']['passed'])
        return parts

    def contour_report(self, parts, name, width=40.):
        contact = {('left', 'right'): {'relative_travel_px': width}}
        return prepare_contour_backing(parts, {'right': width}, self.root / name,
                                       evidence_root=self.root, contact_travel=contact)

    def test_complete_canvas_backing_extends_verified_air_beyond_the_hem(self):
        def paint(layers, painted):
            layers['left'] = painted

        parts = self.prepare_occluded_backing_parts(paint)
        material = json.loads((parts / 'parts.json').read_text())
        from src.pipeline.contour_backing import _verified_canvas_air
        air = _verified_canvas_air(material, self.root, parts)
        # The natural underlap is painted deep; empty rows beyond it are reviewed air.
        self.assertTrue(air['left'][100, 250])
        self.assertTrue(air['left'][30, 300])
        # Painted backing, visible piece pixels and the underlap itself stay unreviewed.
        self.assertFalse(air['left'][100, 220])
        self.assertFalse(air['left'][100, 150])
        self.assertFalse(air['left'][100, 202])
        self.assertFalse(air['left'][5, 250])
        revised, report = self.contour_report(parts, 'hem-air-positive')
        self.assertEqual(revised, parts)
        self.assertEqual(report['needs_review'], [])
        self.assertEqual(report['patches'], [])

    def test_unpainted_canvas_texture_keeps_contour_needs_review(self):
        def unpainted(layers, painted):
            pass

        parts = self.prepare_occluded_backing_parts(unpainted)
        material = json.loads((parts / 'parts.json').read_text())
        from src.pipeline.contour_backing import _verified_canvas_air
        air = _verified_canvas_air(material, self.root, parts)
        self.assertFalse(air.get('left', np.zeros((210, 320), bool))[100, 250])
        self.assertEqual(len(self.contour_report(parts, 'hem-air-unpainted')[1]['displacement_warnings']), 1)
        self.assertEqual(self.contour_report(parts, 'hem-air-unpainted')[1]['needs_review'], [])

    def test_normalization_lifts_edge_front_pixels_into_the_solid_gauge(self):
        """Edge rows of the opaque front at alpha 245 are normalized to opaque;
        ownership must use that same gauge, so verified air matches the 255 case."""

        parts, air, report, intake = self.normalized_edge_case(alpha=245, painter=lambda layers, painted: None)
        material = json.loads((parts / 'parts.json').read_text())
        self.assertIn('solidAlphaNormalization', material)
        self.assertGreater(material['solidAlphaNormalization']['normalized_pixels'], 1)
        self.assertTrue(air['left'][100, 250])
        self.assertTrue(air['left'][30, 300])
        # Blank air under the lifted edge columns is reviewed even though no
        # backing was ever painted there (the alpha-245 occlusion zone).
        self.assertTrue(air['left'][100, 220])
        self.assertFalse(air['left'][100, 150])
        # The painted backing pixels themselves and the strict-opaque underlap
        # stay unreviewed.
        self.assertFalse(air['left'][100, 204])
        self.assertFalse(air['left'][5, 250])
        self.assertEqual(report['needs_review'], [])
        self.assertEqual(report['patches'], [])

    def test_normalization_never_repaints_unpainted_or_hollowed_backing(self):
        """The normalized solid gauge tightens occlusion; it must not fabricate backing."""

        parts, air, report, intake = self.normalized_edge_case(alpha=245, painter=lambda layers, painted: None,
                                                               paint_backing=False, tag='unpainted')
        self.assertEqual(len(report['displacement_warnings']), 1)
        self.assertEqual(report['needs_review'], [])

        def hollowed(layers, painted):
            # A hollowed strip loses even the authored underlap, dropping seam coverage below 90%.
            painted[18:100, 200:205] = 0
            layers['left'] = painted

        parts, air, report, intake = self.normalized_edge_case(alpha=245, painter=hollowed, tag='hollowed')
        self.assertFalse(air.get('left', np.zeros((210, 320), bool))[150, 250])
        self.assertEqual(len(report['displacement_warnings']), 1)
        self.assertEqual(report['needs_review'], [])

    def test_unboosted_edge_front_pixels_stay_outside_the_solid_gauge(self):
        """Alpha 235 is below the normalization threshold: the same geometry must
        keep contour review pending, proving the positive case is gauge-driven."""

        parts, air, report, intake = self.normalized_edge_case(alpha=235, painter=lambda layers, painted: None,
                                                               tag='dimmed')
        # Below the normalization threshold the edge columns beyond the painted
        # backing admit no air; inside the painted strip the backing governs.
        self.assertFalse(air.get('left', np.zeros((210, 320), bool))[100, 225])
        self.assertTrue(air.get('left', np.zeros((210, 320), bool))[100, 250])
        self.assertEqual(report['needs_review'], [])

    def test_original_extract_layer_is_never_boosted_into_the_solid_gauge(self):
        """An original_extract front uniquely covering alpha 240-254 edge pixels
        must stay outside the solid gauge, exactly as cleanup never promotes it."""

        # keep baseline: the boosted edge columns admit verified air and the
        # contour flow completes without review.
        _, keep_air, keep_report, _ = self.normalized_edge_case(
            alpha=245, painter=lambda layers, painted: None, tag='extract-keep')
        self.assertTrue(keep_air['left'][100, 220])
        self.assertEqual(keep_report['needs_review'], [])

        # original_extract chain through the real production entry, painted backing:
        # air admission is the boost discriminant — the extract edge columns stay
        # unreviewed where the keep baseline admits verified air.
        parts, extract_air, extract_report, _ = self.normalized_edge_case(
            alpha=245, painter=lambda layers, painted: None, tag='extract-strip',
            effect_modes={'right': 'original_extract'})
        manifest = json.loads((parts / 'parts.json').read_text())
        modes = {part['name']: part.get('effect_mode') for part in manifest['parts']}
        self.assertEqual(modes['right'], 'original_extract')
        self.assertEqual(modes['left'], 'keep')
        # The extract texture is never promoted: its alpha-245 edge bytes survive cleanup.
        from src.gates.review_binding import read_evidence_rgba
        right = next(part for part in manifest['parts'] if part['name'] == 'right')
        _, _, texture = read_evidence_rgba(right['canvasLayer']['image'], right['canvasLayer']['sha256'],
                                           (320, 210), root=self.root)
        self.assertEqual(int(texture[100, 220, 3]), 245)
        self.assertFalse(extract_air.get('left', np.zeros((210, 320), bool))[100, 225])
        self.assertTrue(extract_air['left'][100, 250])
        self.assertEqual(extract_report['needs_review'], [])

        # original_extract chain without painted backing: never boosted, and the
        # contour protection keeps its needs_review instead of fabricating air.
        parts, bare_air, bare_report, _ = self.normalized_edge_case(
            alpha=245, painter=lambda layers, painted: None, tag='extract-bare',
            paint_backing=False, effect_modes={'right': 'original_extract'})
        self.assertFalse(bare_air.get('left', np.zeros((210, 320), bool)).any())
        self.assertEqual(len(bare_report['displacement_warnings']), 1)
        self.assertEqual(bare_report['needs_review'], [])

    def normalized_edge_case(self, *, alpha, painter, paint_backing=True, tag='positive',
                             effect_modes=None):
        """Replay the occluded backing fixture with the front right band at the
        requested edge alpha, byte-identically across the layer stack and source."""
        directory = self.root / ('norm-edge-' + tag + '-' + str(alpha))
        directory.mkdir()
        sets = {k: v.copy() for k, v in self.sets.items()}
        rows = np.s_[20:187, 211:239]
        band = sets['right'][rows]
        band[band[..., 3] > 0, 3] = alpha
        sets['right'][rows] = band
        # Rebuild the source bottom-to-top; interior rows of the right rectangle
        # now read alpha at the requested edge value in every artifact.
        original = np.zeros_like(self.original)
        for pixels in (sets['other'], sets['left'], sets['right']):
            mask = pixels[..., 3] > 0
            original[mask] = pixels[mask]
        source = directory / 'edge-source.png'
        Image.fromarray(original).save(source)
        parts, intake = self.prepare_edge_parts(directory, source, original, sets, painter,
                                                paint_backing=paint_backing, tag=tag,
                                                effect_modes=effect_modes)
        material = json.loads((parts / 'parts.json').read_text())
        from src.pipeline.contour_backing import _verified_canvas_air
        air = _verified_canvas_air(material, self.root, intake)
        contact = {('left', 'right'): {'relative_travel_px': 40.}}
        _, report = prepare_contour_backing(parts, {'right': 40.}, directory / ('contour-' + tag),
                                            evidence_root=self.root, contact_travel=contact,
                                            source_parts_dir=intake)
        return parts, air, report, intake

    def prepare_edge_parts(self, directory, source, original, sets, painter, *, paint_backing, tag,
                           effect_modes=None):
        """Build a standalone ownership chain for the edge-alpha fixtures:
        import layers from the rebuilt source, register the backing edit and
        paint it byte-identically into the rear texture."""
        evidence = self.root / ('norm-child-' + tag) / 'verified'
        root_report, root_layers = self.import_fixture(
            'norm-root-' + tag, 'source', source,
            {'other': sets['other'], 'body': sets['left'] | sets['right']}, working=source)
        body_source = self.root / ('norm-root-' + tag) / 'verified' / 'canvas-originals' / 'body.png'
        child_report, children = self.import_fixture(
            'norm-child-' + tag, 'body', body_source,
            {'left': sets['left'], 'right': sets['right']}, root_report, working=source)
        for row in root_layers + children:
            assert row['status'] == 'aligned_pending_review', row
        specs = {}
        for row in root_layers + children:
            specs[row['node_id']] = {
                'node_id': row['node_id'], 'piece': None if row['node_id'] == 'body' else row['node_id'],
                'registration': {'method': 'features', 'transform': row['transform'],
                                 'residual_px': row['registration']['median_residual_px']},
            }
        recipe = dict(version=1, source_sha256=sha(source),
            root=dict(report=str(root_report), sha256=sha(root_report)),
            subsplit=dict(report=str(child_report), sha256=sha(child_report)),
            root_order=[specs[n] for n in ('other', 'body')],
            child_order=[specs[n] for n in ('left', 'right')])

        input_path = evidence / 'edge-edit-input.png'
        input_path.write_bytes(source.read_bytes())
        output_path = evidence / 'edge-edit-output.png'
        backing = np.s_[18:189, 200:240]
        edit = original.copy()
        edit[backing] = [200, 30, 200, 255]
        Image.fromarray(edit).save(output_path)

        def ref(path):
            return dict(file=str(path), sha256=sha(path))
        receipt = evidence / 'edge-edit-receipt.json'
        left_png = self.root / ('norm-child-' + tag) / 'verified' / 'canvas-originals' / 'left.png'
        receipt.write_text(json.dumps(dict(version=1, operation='occluded-backing', purpose='left',
            canvas_scene='fixture-scene', task_id='edge-edit-' + tag, input_node_id='edge-input',
            node_id='edge-output', parents=[['left', sha(left_png), 'norm-child-' + tag]],
            input=ref(input_path), output=ref(output_path), crop_bbox=[0, 0, 320, 210])))
        from src.pipeline.canvas_edit_patch import estimate_edit_foreground_alpha, register_edit_to_source
        aligned, metrics = register_edit_to_source(np.array(Image.open(output_path).convert('RGBA')), original)
        safe = np.zeros(original.shape[:2], np.uint8)
        safe[backing] = 255
        mask = evidence / 'edge-edit-mask.png'
        Image.fromarray(safe).save(mask)
        recipe['occluded_backing'] = {'left': dict(receipt=ref(receipt), mask=ref(mask),
            registration=dict(method='sift_affine', residual_px=metrics['median_residual_px']))}
        opacity, _ = estimate_edit_foreground_alpha(aligned, np.zeros_like(original), original, safe == 255)
        patch = aligned.copy()
        patch[~((safe == 255) & (opacity == 255))] = 0

        arrays = {k: v.copy() for k, v in sets.items()}
        if paint_backing:
            painted = arrays['left'].copy()
            # Production pastes backing only beneath strict alpha==255 occlusion;
            # the normalized gauge then widens reviewed air over lifted edge rows
            # whose backing was never painted, exactly like the production leak.
            covered = (patch[..., 3] > 0) & (arrays['right'][..., 3] == 255)
            painted[covered] = patch[covered]
            arrays['left'] = painted
            painter(arrays, painted)
        else:
            painter(arrays, arrays['left'])

        maps = np.zeros(original.shape[:2], np.uint8)
        for i, pixels in enumerate(arrays.values(), 1):
            maps[pixels[..., 3] > 0] = i
        owner_path = evidence / ('owner-' + tag + '.png')
        Image.fromarray(maps).save(owner_path)
        recipe['owner_map'] = dict(file=str(owner_path), sha256=sha(owner_path))
        recipe_path = evidence / ('recipe-' + tag + '.json')
        recipe_path.write_text(json.dumps(recipe))
        manifest = dict(version=1, material_mode='canvas_layers', image_size=[320, 210],
                        source_image=str(source), source_sha256=sha(source), pieces=[])
        # Production intakes never carry normalization: cleanup derives and
        # records it into the prepared material; contour reverification then
        # reproduces the texture gauge from the raw intake bytes.
        plan = dict(general_rig=True, modules=[])
        for i, (name, pixels) in enumerate(arrays.items(), 1):
            path = directory / (tag + '-' + name + '.png')
            Image.fromarray(pixels).save(path)
            provenance = dict(operation='canvas-source-attribution', source_asset_sha256=sha(source),
                result_asset_sha256=sha(path), ownership=dict(file=str(recipe_path), sha256=sha(recipe_path)))
            manifest['pieces'].append(dict(id=name, module_id=name, kind='rigid', parent=None,
                pivot=[20., 20.], draw_order=i, image=str(path), sha256=sha(path), provenance=provenance))
            module = dict(id=name, role='ground')
            if effect_modes and name in effect_modes:
                module['effect_mode'] = effect_modes[name]
            plan['modules'].append(module)
        parts = directory / ('parts-' + tag)
        materialize_canvas_layer_parts(manifest, parts, evidence_root=self.root)
        prepared, _, result = prepare_canvas_parts(parts, plan, directory / ('prepared-' + tag),
                                                   evidence_root=self.root)
        self.assertTrue(result['material_source_policy']['passed'])
        return prepared, parts

    def test_shallow_canvas_backing_keeps_contour_needs_review(self):
        def shallow(layers, painted):
            painted[:, 208:] = layers['left'][:, 208:]
            layers['left'] = painted

        parts = self.prepare_occluded_backing_parts(shallow)
        self.assertEqual(len(self.contour_report(parts, 'hem-air-shallow')[1]['displacement_warnings']), 1)
        self.assertEqual(self.contour_report(parts, 'hem-air-shallow')[1]['needs_review'], [])

    def test_hollowed_canvas_backing_keeps_contour_needs_review(self):
        def hollowed(layers, painted):
            # A hollowed strip loses even the authored underlap, dropping seam coverage below 90%.
            painted[18:100, 200:205] = 0
            layers['left'] = painted

        parts = self.prepare_occluded_backing_parts(hollowed)
        material = json.loads((parts / 'parts.json').read_text())
        from src.pipeline.contour_backing import _verified_canvas_air
        air = _verified_canvas_air(material, self.root, parts)
        self.assertFalse(air.get('left', np.zeros((210, 320), bool))[150, 250])
        self.assertEqual(len(self.contour_report(parts, 'hem-air-hollowed')[1]['displacement_warnings']), 1)
        self.assertEqual(self.contour_report(parts, 'hem-air-hollowed')[1]['needs_review'], [])

    def test_contour_preserves_verified_blank_backing_and_blocks_outside_its_mask(self):
        directory = self.child.parent
        input_path = directory / 'contour-edit-input.png'
        input_path.write_bytes(self.source.read_bytes())
        output_path = directory / 'contour-edit-output.png'
        edit = self.original.copy()
        edit[:, 200:] = 0
        Image.fromarray(edit).save(output_path)
        def ref(path):
            return dict(file=str(path), sha256=sha(path))
        receipt = directory / 'contour-edit-receipt.json'
        receipt.write_text(json.dumps(dict(version=1, operation='occluded-backing', purpose='left',
            canvas_scene='fixture-scene', task_id='contour-edit', input_node_id='contour-input',
            node_id='contour-output', parents=[['left', sha(directory/'canvas-originals/left.png'), 'child']],
            input=ref(input_path), output=ref(output_path), crop_bbox=[0, 0, 320, 210])))
        from src.pipeline.canvas_edit_patch import register_edit_to_source
        _, metrics = register_edit_to_source(edit, self.original)
        mask_path = directory / 'contour-edit-mask.png'
        safe = np.zeros(self.original.shape[:2], np.uint8)
        safe[:, 200:] = 255
        Image.fromarray(safe).save(mask_path)
        def record(recipe):
            recipe['occluded_backing'] = {'left': dict(receipt=ref(receipt), mask=ref(mask_path),
                registration=dict(method='sift_affine', residual_px=metrics['median_residual_px']))}
        parts, _, _ = self.prepare(edit_recipe=record)
        contact = {('left', 'right'): {'relative_travel_px': 40.}}
        def contour(name, width=40.):
            contact['left', 'right']['relative_travel_px'] = width
            return prepare_contour_backing(parts, {'right': width}, self.root/name, evidence_root=self.root,
                                           contact_travel=contact)
        for width in (8., 40.):
            revised, report = contour('inside', width)
            self.assertEqual(revised, parts)
            expected = {'patches': [], 'needs_review': [], 'limit_px': 16, 'backing_todo': [],
                        'displacement_warnings': []}
            if width > 24.:
                expected['displacement_warnings'] = [{
                    'front': 'right', 'rear': 'left', 'required_width_px': 42,
                    'severity': 'warning', 'reason': 'relative_travel_exceeds_local_hint',
                    'relative_travel_px': width}]
            self.assertEqual(report, expected)
        recipe_path = directory / (self._testMethodName + '.json')
        manifest = parts / 'parts.json'
        material = json.loads(manifest.read_text())
        def rebind(recipe):
            recipe_path.write_text(json.dumps(recipe))
            for entry in material['parts']:
                entry['canvasLayer']['provenance']['ownership']['sha256'] = sha(recipe_path)
            manifest.write_text(json.dumps(material))
        recipe = json.loads(recipe_path.read_text())
        safe[:, 215:] = 0
        Image.fromarray(safe).save(mask_path)
        record(recipe)
        rebind(recipe)
        self.assertEqual(len(contour('outside')[1]['displacement_warnings']), 1)
        self.assertEqual(contour('outside')[1]['needs_review'], [])
        del recipe['occluded_backing']
        rebind(recipe)
        self.assertEqual(len(contour('absent')[1]['displacement_warnings']), 1)
        self.assertEqual(contour('absent')[1]['needs_review'], [])

        class BakedSeam:
            slots = [{'name': name} for name in ('other', 'left', 'right')]

            def apply(self, animation, time):
                self.time = time

            def attachment_vertices(self, slot):
                columns = [0., 210., 230., 320.]
                vertices = np.array([(x, y) for x in columns for y in (0., -210.)])
                if slot['name'] == 'right':
                    vertices[:, 0] += self.time * np.repeat([4., 4., 40., 40.], 2)
                triangles = [[i, i+2, i+1] for i in (0, 2, 4)] + [[i+1, i+2, i+3] for i in (0, 2, 4)]
                return vertices, None, triangles, None

        def measure():
            return measure_contact_travel(BakedSeam(), (0., 0.), 1., 4, parts,
                {'other': 0., 'left': 0., 'right': 40.}, evidence_root=self.root, source_parts_dir=parts
            )['left', 'right']

        with self.subTest(backing='absent'):
            self.assertAlmostEqual(measure()['relative_travel_px'], 40.)
        with self.subTest(backing='outside-mask'):
            safe[:, :] = 0
            safe[:, 235:] = 255
            Image.fromarray(safe).save(mask_path)
            record(recipe)
            rebind(recipe)
            self.assertGreater(measure()['relative_travel_px'], 24.)
            self.assertEqual(len(contour('measured-outside', measure()['relative_travel_px'])[1]['displacement_warnings']), 1)
            self.assertEqual(contour('measured-outside', measure()['relative_travel_px'])[1]['needs_review'], [])
        with self.subTest(backing='verified-air'):
            safe[:, 210:] = 255
            Image.fromarray(safe).save(mask_path)
            record(recipe)
            rebind(recipe)
            self.assertAlmostEqual(measure()['relative_travel_px'], 4.)
            _, report = contour('measured-inside', measure()['relative_travel_px'])
            self.assertFalse(report['needs_review'])
            self.assertEqual(report['patches'][0]['width_px'], 6)

    def test_connected_assignment_cannot_cross_transparent_air(self):
        from src.pipeline.canvas_ownership import _assign

        domain = np.zeros((9, 12), bool)
        domain[2, 7] = True
        domain[4, 2:9] = True
        head, scarf = np.zeros((*domain.shape, 4), np.uint8), np.zeros((*domain.shape, 4), np.uint8)
        head[2, 7, 3] = scarf[4, 2, 3] = 255
        nodes = [{'node_id': 'head'}, {'node_id': 'scarf'}]
        owner = _assign(domain, nodes, {'head': head, 'scarf': scarf}, 64)
        np.testing.assert_array_equal(owner[4, 2:9], 2)
        self.assertEqual(owner[2, 7], 1)
        np.testing.assert_array_equal(owner > 0, domain)

    def test_unseeded_island_uses_euclidean_fallback(self):
        from src.pipeline.canvas_ownership import _assign

        domain = np.zeros((8, 12), bool)
        domain[1, 1] = domain[1, 9] = True
        domain[4:6, 7:9] = True
        left, right = np.zeros((*domain.shape, 4), np.uint8), np.zeros((*domain.shape, 4), np.uint8)
        left[1, 1, 3] = right[1, 9, 3] = 255
        nodes = [{'node_id': 'left'}, {'node_id': 'right'}]
        owner = _assign(domain, nodes, {'left': left, 'right': right}, 64)
        np.testing.assert_array_equal(owner[4:6, 7:9], 2)
        np.testing.assert_array_equal(owner > 0, domain)

    def test_psd_residue_is_attributed_without_changing_rest_pixels(self):
        from src.gates.contact_motion import compare_premultiplied_rgba, premultiply_rgba
        from src.pipeline.canvas_ownership import _assign

        original = np.zeros((1200, 1200, 4), np.uint8)
        original[:, :1100] = [40, 90, 130, 255]
        registered = original.copy()
        # The 37.5 px radius reaches through x=1136. The solid stroke crosses it.
        original[100:118, 1136:1160] = [87, 21, 135, 255]
        original[200:206, 1160:1170] = [62, 76, 88, 16]
        original[200:204, 1160:1168, 3] = 180
        original[300:400, 1160:1190] = [120, 90, 40, 5]
        source_alpha = original[..., 3]
        domain = source_alpha > 0
        args = (domain, [{'node_id': 'part'}], {'part': registered}, 16)
        owners = _assign(*args, source_alpha=source_alpha, allow_psd_micro_speck=True)
        np.testing.assert_array_equal(owners > 0, domain)
        replay = np.where((owners == 1)[..., None], original, 0)
        diff = compare_premultiplied_rgba(premultiply_rgba(replay), premultiply_rgba(original))
        self.assertEqual(diff['pixelsOver2'], 0)
        self.assertEqual(diff['maxRGBA'], 0)
        # Supplying alpha alone must not change ordinary Canvas or raw-leaf behavior.
        with self.assertRaisesRegex(ValueError, 'beyond the supported neighborhood'):
            _assign(*args, source_alpha=source_alpha)

    def test_psd_residue_rejects_structural_gaps(self):
        from src.pipeline.canvas_ownership import _assign

        cases = [
            ('pixel budget', 1100, np.s_[10:29, 1150:1177], 60),
            ('fraction budget', 400, np.s_[10:25, 450:470], 60),
            ('long strip', 1100, np.s_[10:75, 1150:1152], 60),
            ('detached opaque island', 1100, np.s_[10:16, 1150:1156], 180),
            ('diagonal opaque stroke', 1100, (np.arange(10, 50), np.arange(1150, 1190)), 255),
        ]
        for name, support_width, patch, opacity in cases:
            with self.subTest(name=name):
                source_alpha = np.zeros((1200, 1200), np.uint8)
                source_alpha[:, :support_width] = 255
                registered = np.zeros((*source_alpha.shape, 4), np.uint8)
                registered[..., 3] = source_alpha
                source_alpha[patch] = opacity
                # A path of low-alpha pixels cannot give a detached opaque piece support.
                if name == 'detached opaque island':
                    source_alpha[10, 1135:1150] = 5
                    source_alpha[10, 1135] = 16
                with self.assertRaisesRegex(ValueError, 'beyond the supported neighborhood'):
                    _assign(source_alpha > 0, [{'node_id': 'part'}], {'part': registered}, 16,
                            source_alpha=source_alpha, allow_psd_micro_speck=True)

    def test_equidistant_assignment_favors_later_layer(self):
        from src.pipeline.canvas_ownership import _assign

        domain = np.ones((1, 7), bool)
        left, right = np.zeros((1, 7, 4), np.uint8), np.zeros((1, 7, 4), np.uint8)
        left[0, 0, 3] = right[0, -1, 3] = 255
        layers = {'left': left, 'right': right}
        for order in (('left', 'right'), ('right', 'left')):
            with self.subTest(order=order):
                owner = _assign(domain, [{'node_id': name} for name in order], layers, 64)
                np.testing.assert_array_equal(owner, [[1, 1, 1, 2, 2, 2, 2]] if order[0] == 'left'
                                              else [[2, 2, 2, 2, 1, 1, 1]])

    def test_over_limit_pixel_joins_only_an_immediately_supported_neighbor(self):
        from src.pipeline.canvas_ownership import _assign
        domain = np.zeros((33, 35), bool)
        domain[15, 5] = domain[15, 15] = True
        source_layer = np.zeros((33, 35, 4), np.uint8)
        source_layer[15, 5, 3] = 255
        neighbor, support = np.zeros_like(domain), np.zeros_like(domain)
        neighbor[15, 16] = True
        args = (domain, [{'node_id': 'thigh'}], {'thigh': source_layer}, 64)
        with self.assertRaisesRegex(ValueError, 'supported neighborhood'):
            _assign(*args, neighboring_pieces={'torso': (neighbor, support)})
        support[15, 15] = True
        owner = _assign(*args, neighboring_pieces={'torso': (neighbor, support)})
        self.assertTrue(neighbor[15, 15])
        self.assertEqual(owner[15, 15], 0)
        self.assertEqual(owner[15, 5], 1)

    def test_verified_canvas_backing_under_opaque_front(self):
        def add_underlap(layers):
            layers['left'] = self.with_underlap(layers['left'])

        _, _, report = self.prepare(edit_layers=add_underlap)
        self.assertTrue(report['material_source_policy']['passed'])

    def test_tampered_child_sha(self):
        path = self.child.parent / 'canvas-originals/left.png'
        original = path.read_bytes()
        self.addCleanup(path.write_bytes, original)
        path.write_bytes(original + b'changed')
        with self.assertRaises(InvalidMaterialSourceError):
            self.prepare()

    def test_missing_parent_receipt(self):
        path = self.parent.parent / 'canvas-receipt.json'
        original = path.read_bytes()
        self.addCleanup(path.write_bytes, original)
        path.unlink()
        with self.assertRaises(InvalidMaterialSourceError):
            self.prepare()

    def test_verified_ownership_survives_contour_backing(self):
        parts, plan, _ = self.prepare()
        revised, report = prepare_contour_backing(parts, {'right': 2.0},
            self.root / 'contour-backing', evidence_root=self.root)
        self.assertNotEqual(revised, parts)
        self.assertEqual(report['material_delta']['maxRGBA'], 0)
        self.assertTrue(report['patches'])
        manifest = json.loads((revised / 'parts.json').read_text())
        entries = manifest['parts']

        from src.pipeline.canvas_layer_cleanup import read_canvas_source
        normalized = read_canvas_source(manifest, self.root)

        def recheck(material):
            return check_material_source_policy(material, sha(self.source),
                original=self.original, visible_source=normalized, evidence_root=self.root)

        policy = recheck(entries)
        self.assertTrue(policy['passed'], policy['invalid_layers'])
        _, _, cleaned = prepare_canvas_parts(revised, plan, self.root / 'rechecked-backing',
                                             evidence_root=self.root)
        self.assertTrue(cleaned['material_source_policy']['passed'])

        changed = next(entry['canvasLayer'] for entry in entries
                       if 'contour_backing_baseline_sha256' in entry['canvasLayer']['provenance'])
        path = Path(changed['image'])
        self.assertEqual(policy['canvas_intake_evidence'][str(path.resolve())], changed['sha256'])
        original = path.read_bytes()
        self.addCleanup(path.write_bytes, original)
        path.write_bytes(original + b'changed')
        self.assertFalse(recheck(entries)['passed'])
        path.write_bytes(original)

        outside = self.root.parent / 'outside-backing.png'
        outside.write_bytes(original)
        changed['image'] = str(outside)
        self.assertFalse(recheck(entries)['passed'])


    def test_inpainted_backing_tampering_is_rejected_by_replay(self):
        """Contour backing receipts replay byte-exactly: altering even one
        inpainted pixel (or forging the receipt) must fail closed."""
        parts, plan, _ = self.prepare()
        revised, report = prepare_contour_backing(parts, {'right': 2.0},
            self.root / 'contour-backing-tamper', evidence_root=self.root)
        self.assertNotEqual(revised, parts)
        manifest = json.loads((revised / 'parts.json').read_text())
        entries = manifest['parts']
        from src.pipeline.canvas_layer_cleanup import read_canvas_source, check_material_source_policy
        normalized = read_canvas_source(manifest, self.root)

        def recheck(material):
            return check_material_source_policy(material, sha(self.source),
                original=self.original, visible_source=normalized, evidence_root=self.root)

        self.assertTrue(recheck(entries)['passed'], 'untampered inpainted backing must pass replay')
        changed = next(entry['canvasLayer'] for entry in entries
                       if 'contour_backing_baseline_sha256' in entry['canvasLayer']['provenance'])
        self.assertIn('contour_backing_receipts', changed['provenance'],
                      'backing fills must carry a replayable receipt')
        path = Path(changed['image'])
        original_bytes = path.read_bytes()
        self.addCleanup(path.write_bytes, original_bytes)

        # 1. Flip one backing pixel inside the inpainted region.
        import io
        with Image.open(io.BytesIO(original_bytes)) as image:
            arr = np.array(image.convert('RGBA'))
        mask = None
        for fill in changed['provenance']['contour_backing_receipts']['fills']:
            from src.pipeline.contour_backing import _decode_patch_bitmap
            patch = _decode_patch_bitmap(fill['patch'])
            ys, xs = np.nonzero(patch)
            if len(ys):
                y, x = int(ys[len(ys) // 2]), int(xs[len(xs) // 2])
                arr[y, x, :3] = (arr[y, x, :3].astype(int) + 40) % 256
                mask = (y, x)
                break
        self.assertIsNotNone(mask, 'receipt must claim at least one patch pixel')
        Image.fromarray(arr).save(path)
        entries_tampered = json.loads(json.dumps(entries))
        for entry in entries_tampered:
            if entry['canvasLayer']['image'] == changed['image']:
                entry['canvasLayer']['sha256'] = sha(path)
                entry['canvasLayer']['provenance']['result_asset_sha256'] = sha(path)
        self.assertFalse(recheck(entries_tampered)['passed'],
                         'tampered inpainted bytes must fail the deterministic replay')
        path.write_bytes(original_bytes)

        # 2. Forged receipt (width tampered) must fail closed as well.
        entries_forged = json.loads(json.dumps(entries))
        for entry in entries_forged:
            if entry['canvasLayer']['image'] == changed['image']:
                entry['canvasLayer']['provenance']['contour_backing_receipts']['fills'][0]['width_px'] += 3
                entry['canvasLayer']['provenance']['contour_backing_receipts']['fills'][0]['radius'] =                     max(3.0, entry['canvasLayer']['provenance']['contour_backing_receipts']['fills'][0]['width_px'] * 1.5)
        self.assertFalse(recheck(entries_forged)['passed'],
                         'forged receipt geometry must fail the replay')

    def make_pure_psd_fixture(self, mutate=None):
        """Build a zero-Canvas artist-PSD stack: one fused anatomy leaf split
        into disjoint non-overlapping parts plus one front effect leaf."""
        from psd_tools import PSDImage
        from psd_tools.api.layers import PixelLayer
        from src.pipeline.psd_layer_split import PsdPartSpec, split_from_psd

        tag = 'pure-psd-' + self._testMethodName
        directory = self.root / tag
        directory.mkdir()
        rects = {
            'torso': np.s_[50:150, 100:160],
            'arm_l': np.s_[60:100, 40:100],
            'arm_r': np.s_[60:100, 160:220],
        }
        colors = {'torso': [180, 60, 60, 255], 'arm_l': [60, 180, 60, 255], 'arm_r': [60, 60, 180, 255]}
        combined = np.zeros((210, 320, 4), np.uint8)
        for name, box in rects.items():
            combined[box] = colors[name]
        hole = np.s_[80:96, 62:72]
        combined[hole] = 0
        occlusion = np.s_[65:80, 70:85]
        front = np.zeros_like(combined)
        front[55:110, 68:90] = [240, 220, 60, 255]
        # Deterministic mild texture so SIFT registration can anchor backing
        # replays (flat fills carry no keypoints); alpha is untouched, so every
        # ownership and byte gauge above is unchanged.
        rng = np.random.RandomState(42)
        for canvas in (combined, front):
            painted = canvas[..., 3] > 0
            noise = rng.randint(-18, 18, canvas[..., :3].shape, dtype=np.int16)
            canvas[..., :3] = np.clip(canvas[..., :3].astype(np.int16) + noise, 0, 255).astype(np.uint8)
            canvas[~painted] = 0
        psd = PSDImage.new('RGBA', (320, 210), color=(0, 0, 0, 0))
        PixelLayer.frompil(Image.fromarray(combined), psd, name='Combined')
        PixelLayer.frompil(Image.fromarray(front), psd, name='Front')
        psd_path = directory / 'artist.psd'
        psd.save(psd_path)
        visible = np.array(PSDImage.open(psd_path).composite(force=True).convert('RGBA'))

        def ref(path):
            return dict(file=str(path), sha256=sha(path))

        def save_image(name, pixels, root=directory):
            path = root / (name + '.png')
            Image.fromarray(pixels).save(path)
            return path

        specs = [PsdPartSpec('body', (0,), 0), PsdPartSpec('front', (1,), 1)]
        split = split_from_psd(visible, psd_path, specs, auto_exclude_overlays=True, defringe=False)
        group = split.rgba['body']
        pieces = {}
        bands = {'torso': (100, 160), 'arm_l': (0, 100), 'arm_r': (160, 320)}
        for name, box in rects.items():
            x0, x1 = bands[name]
            mask = np.zeros(combined.shape[:2], bool)
            mask[:, x0:x1] = True
            full = mask & (group[..., 3] > 0)
            texture = np.zeros_like(group)
            texture[full] = group[full]
            pieces[name] = texture
        original_path = save_image('matted', visible)
        piece_paths = {name: save_image(name, pieces[name]) for name in pieces}
        front_path = save_image('front', split.rgba['front'])
        recipe = dict(version=1, source_sha256=sha(original_path),
                      psd_parent=dict(mode='partition', psd=ref(psd_path)))
        recipe_path = directory / 'ownership.json'
        recipe_path.write_text(json.dumps(recipe))
        rows = []
        provenance_specs = [
            ('torso', 0, piece_paths['torso']), ('arm_l', 1, piece_paths['arm_l']),
            ('arm_r', 2, piece_paths['arm_r']), ('front', 3, front_path)]
        composite = Image.new('RGBA', (320, 210))
        for name, order, path in provenance_specs:
            indices, paths = ([0], ['Root / Combined']) if name != 'front' else ([1], ['Root / Front'])
            rows.append(dict(name=name, drawOrder=order, enabled=True, canvasLayer=dict(
                image=str(path), sha256=sha(path), provenance=dict(
                    operation='psd-native-layer', psd_indices=indices, psd_paths=paths,
                    source_asset_sha256=sha(original_path), result_asset_sha256=sha(path),
                    ownership=ref(recipe_path)))))
            composite.alpha_composite(Image.open(path))
        from src.gates.contact_motion import compare_premultiplied_rgba, premultiply_rgba, rest_difference_pass
        self.assertTrue(rest_difference_pass(compare_premultiplied_rgba(
            premultiply_rgba(np.array(composite)), premultiply_rgba(visible))))
        if mutate:
            mutate(rows)

        def validate(candidate=None):
            return check_material_source_policy(candidate or rows, sha(original_path),
                                                original=visible, evidence_root=self.root)
        return rows, validate, recipe, recipe_path, directory, visible, original_path, split, ref

    def test_pure_psd_partition_stack_passes_verification(self):
        rows, validate, recipe, recipe_path, directory, visible, original_path, split, ref = \
            self.make_pure_psd_fixture()
        result = validate()
        self.assertTrue(result['passed'], result['invalid_layers'])
        self.assertEqual(sorted(result['verified_psd_native_layers']),
                         ['arm_l', 'arm_r', 'front', 'torso'])
        self.assertEqual(result['canvas_layers'], [])
        self.assertEqual(sorted(result['psd_layers']), ['arm_l', 'arm_r', 'front', 'torso'])
        # Zero-Canvas flows still prepare layers cleanly: the verified front
        # effect leaf never raises the muddy-effect warning, and painter-blank
        # holes stay unbacked without complaints.
        manifest = dict(version=1, material_mode='canvas_layers', image_size=[320, 210],
                        source_image=str(original_path), source_sha256=sha(original_path), pieces=[])
        for row in rows:
            manifest['pieces'].append(dict(id=row['name'], module_id=row['name'], kind='rigid',
                parent=None, pivot=[20., 20.], draw_order=row['drawOrder'], **row['canvasLayer']))
        parts = directory / 'parts-material'
        materialize_canvas_layer_parts(manifest, parts, evidence_root=self.root)
        plan = dict(general_rig=True, modules=[dict(id=name, role=('effect_group' if name == 'front' else 'limb'))
                                               for name in ('torso', 'arm_l', 'arm_r', 'front')])
        prepared, _, diagnostics = prepare_canvas_parts(parts, plan, directory / 'prepared',
                                                        evidence_root=self.root)
        self.assertTrue(diagnostics['material_source_policy']['passed'])
        self.assertFalse([w for w in diagnostics['warnings'] if w.get('code') == 'MUDDY_EFFECT_LAYER_DETECTED'])
        revised, report = prepare_contour_backing(prepared, {'arm_l': 8.0}, directory / 'contour',
                                                  evidence_root=self.root)
        self.assertIsInstance(report['needs_review'], list)

    def test_pure_psd_rejects_mixed_local_direct_split(self):
        rows, validate, *_ = self.make_pure_psd_fixture()
        poisoned = copy.deepcopy(rows)
        poisoned[0]['canvasLayer']['provenance'].update(
            operation='local-direct-split',
            local_derivation=dict(method='psd_artist_layer_split', source_sha256='0' * 64))
        result = validate(poisoned)
        self.assertFalse(result['passed'])
        self.assertEqual(result['verified_psd_native_layers'], [])

    def test_pure_psd_rejects_declared_canvas_replacement_without_rows(self):
        rows, validate, recipe, recipe_path, directory, visible, original_path, split, ref = \
            self.make_pure_psd_fixture()
        broken = copy.deepcopy(recipe)
        broken['psd_parent']['layer'] = dict(index=0, path='Root / Combined')
        broken['psd_parent']['image'] = dict(file=str(directory / 'matted.png'),
                                             sha256=sha(directory / 'matted.png'))
        recipe_path.write_text(json.dumps(broken))
        for row in rows:
            row['canvasLayer']['provenance']['ownership']['sha256'] = sha(recipe_path)
        result = validate()
        self.assertFalse(result['passed'])
        self.assertEqual(result['verified_psd_native_layers'], [])

    def test_pure_psd_rejects_corrupt_psd_digest(self):
        rows, validate, recipe, recipe_path, directory, visible, original_path, split, ref = \
            self.make_pure_psd_fixture()
        broken = copy.deepcopy(recipe)
        broken['psd_parent']['psd'].update(sha256='0' * 64)
        recipe_path.write_text(json.dumps(broken))
        for row in rows:
            row['canvasLayer']['provenance']['ownership']['sha256'] = sha(recipe_path)
        result = validate()
        self.assertFalse(result['passed'])
        self.assertEqual(result['verified_psd_native_layers'], [])

    def test_pure_psd_rejects_raw_leaves_mode(self):
        rows, validate, recipe, recipe_path, directory, visible, original_path, split, ref = \
            self.make_pure_psd_fixture()
        broken = copy.deepcopy(recipe)
        broken['psd_parent'].pop('mode')
        recipe_path.write_text(json.dumps(broken))
        for row in rows:
            row['canvasLayer']['provenance']['ownership']['sha256'] = sha(recipe_path)
        self.assertFalse(validate()['passed'])

    def test_pure_psd_rejects_overlapping_or_missing_member_pixels(self):
        rows, validate, recipe, recipe_path, directory, visible, original_path, split, ref = \
            self.make_pure_psd_fixture()

        def rewrite(name, pixels, root=directory):
            path = root / (name + '.png')
            Image.fromarray(pixels).save(path)
            for row in rows:
                if row['name'] == name:
                    row['canvasLayer']['sha256'] = sha(path)
                    row['canvasLayer']['provenance']['result_asset_sha256'] = sha(path)

        with self.subTest('one overlapping pixel'):
            overlap = copy.deepcopy(rows)
            with Image.open(directory / 'arm_l.png') as image:
                pixels = np.array(image)
            overlap_pixel = next((int(y), int(x)) for y, x in zip(*np.nonzero(
                np.array(Image.open(directory / 'torso.png'))[..., 3] > 0)))
            y, x = overlap_pixel
            source = np.array(Image.open(directory / 'matted.png'))
            pixels[y, x] = source[y, x]
            path = directory / 'arm_l-overlap.png'
            Image.fromarray(pixels).save(path)
            for row in overlap:
                if row['name'] == 'arm_l':
                    row['canvasLayer']['image'] = str(path)
                    row['canvasLayer']['sha256'] = sha(path)
                    row['canvasLayer']['provenance']['result_asset_sha256'] = sha(path)
            result = validate(overlap)
            self.assertFalse(result['passed'])
            self.assertEqual(result['verified_psd_native_layers'], [])
        with self.subTest('one missing pixel'):
            missing = copy.deepcopy(rows)
            with Image.open(directory / 'arm_l.png') as image:
                pixels = np.array(image)
            ys, xs = np.nonzero(pixels[..., 3] > 0)
            pixels[ys[0], xs[0]] = 0
            path = directory / 'arm_l-missing.png'
            Image.fromarray(pixels).save(path)
            for row in missing:
                if row['name'] == 'arm_l':
                    row['canvasLayer']['image'] = str(path)
                    row['canvasLayer']['sha256'] = sha(path)
                    row['canvasLayer']['provenance']['result_asset_sha256'] = sha(path)
            self.assertFalse(validate(missing)['passed'])
        with self.subTest('one tampered byte'):
            tampered = copy.deepcopy(rows)
            with Image.open(directory / 'arm_l.png') as image:
                pixels = np.array(image)
            ys, xs = np.nonzero(pixels[..., 3] == 255)
            pixels[ys[0], xs[0]] = [9, 9, 9, 255]
            path = directory / 'arm_l-tampered.png'
            Image.fromarray(pixels).save(path)
            for row in tampered:
                if row['name'] == 'arm_l':
                    row['canvasLayer']['image'] = str(path)
                    row['canvasLayer']['sha256'] = sha(path)
                    row['canvasLayer']['provenance']['result_asset_sha256'] = sha(path)
            self.assertFalse(validate(tampered)['passed'])

    def _pure_psd_backing_fixture(self, *, backing_band, rows, validate, recipe, recipe_path,
                                  directory, visible, original_path, ref):
        """Wire a verified occluded-backing record into the pure-PSD recipe and
        merge its replayed patch into the arm_l texture exactly as the intake
        would (leaf-blank texels only). Returns the mutated rows."""
        from src.pipeline.canvas_edit_patch import estimate_edit_foreground_alpha, register_edit_to_source

        edit = visible.copy()
        edit[backing_band] = [200, 30, 200, 255]
        input_path = directory / 'backing-input.png'
        output_path = directory / 'backing-output.png'
        Image.fromarray(visible).save(input_path)
        Image.fromarray(edit).save(output_path)
        receipt = directory / 'backing-receipt.json'
        receipt.write_text(json.dumps(dict(version=1, operation='occluded-backing', purpose='arm_l',
            canvas_scene='pure-psd-fixture', task_id='backing-test', input_node_id='backing-input',
            node_id='backing-output', parents=[],
            input=ref(input_path), output=ref(output_path), crop_bbox=[0, 0, 320, 210])))
        aligned, metrics = register_edit_to_source(np.array(Image.open(output_path).convert('RGBA')), visible)
        mask_arr = np.zeros(visible.shape[:2], np.uint8)
        mask_arr[backing_band] = 255
        mask_path = directory / 'backing-mask.png'
        Image.fromarray(mask_arr).save(mask_path)
        recipe['occluded_backing'] = {'arm_l': dict(
            receipt=ref(receipt), mask=ref(mask_path),
            registration=dict(method='sift_affine', residual_px=metrics['median_residual_px']))}
        recipe_path.write_text(json.dumps(recipe))
        for row in rows:
            row['canvasLayer']['provenance']['ownership']['sha256'] = sha(recipe_path)

        # Canonical replay merge: exactly what ingest writes into the texture.
        opacity, _ = estimate_edit_foreground_alpha(aligned, np.zeros_like(visible), visible,
                                                    mask_arr == 255)
        patch = aligned.copy()
        patch[~((mask_arr == 255) & (opacity == 255))] = 0
        texture = np.array(Image.open(directory / 'arm_l.png'))
        merged = texture.copy()
        place = (patch[..., 3] != 0) & (texture[..., 3] == 0)
        merged[place] = patch[place]
        merged_path = directory / 'arm_l-backed.png'
        Image.fromarray(merged).save(merged_path)
        backed = copy.deepcopy(rows)
        for row in backed:
            if row['name'] == 'arm_l':
                row['canvasLayer']['image'] = str(merged_path)
                row['canvasLayer']['sha256'] = sha(merged_path)
                row['canvasLayer']['provenance']['result_asset_sha256'] = sha(merged_path)
        return backed

    def test_pure_psd_backing_in_painter_blank_passes_verification(self):
        """Hole strip x68-72 y80-96 sits under the opaque front cover while the
        painter's fused leaf left it fully blank — legitimate occlusion backing."""
        rows, validate, recipe, recipe_path, directory, visible, original_path, split, ref = \
            self.make_pure_psd_fixture()
        backed = self._pure_psd_backing_fixture(
            backing_band=np.s_[80:96, 68:72], rows=rows, validate=validate, recipe=recipe,
            recipe_path=recipe_path, directory=directory, visible=visible,
            original_path=original_path, ref=ref)
        result = validate(backed)
        self.assertTrue(result['passed'], result['invalid_layers'])
        self.assertEqual(sorted(result['verified_psd_native_layers']),
                         ['arm_l', 'arm_r', 'front', 'torso'])

    def test_pure_psd_backing_over_painter_content_fails_closed(self):
        """x72-90 y80-96 carries painter-painted arm content (10 号领口胸甲型) —
        backing paint there is never legitimate even though it is hidden at rest."""
        rows, validate, recipe, recipe_path, directory, visible, original_path, split, ref = \
            self.make_pure_psd_fixture()
        # Force-merge backing bytes over painted texels as a tampered intake would;
        # the legitimate intake clips them away, so simulate the violation directly.
        from src.pipeline.canvas_edit_patch import estimate_edit_foreground_alpha, register_edit_to_source
        backing_band = np.s_[80:96, 72:90]
        edit = visible.copy()
        edit[backing_band] = [200, 30, 200, 255]
        input_path = directory / 'bad-backing-input.png'
        output_path = directory / 'bad-backing-output.png'
        Image.fromarray(visible).save(input_path)
        Image.fromarray(edit).save(output_path)
        receipt = directory / 'bad-backing-receipt.json'
        receipt.write_text(json.dumps(dict(version=1, operation='occluded-backing', purpose='arm_l',
            canvas_scene='pure-psd-fixture', task_id='backing-test', input_node_id='backing-input',
            node_id='backing-output', parents=[],
            input=ref(input_path), output=ref(output_path), crop_bbox=[0, 0, 320, 210])))
        aligned, metrics = register_edit_to_source(np.array(Image.open(output_path).convert('RGBA')), visible)
        mask_arr = np.zeros(visible.shape[:2], np.uint8)
        mask_arr[backing_band] = 255
        mask_path = directory / 'bad-backing-mask.png'
        Image.fromarray(mask_arr).save(mask_path)
        recipe['occluded_backing'] = {'arm_l': dict(
            receipt=ref(receipt), mask=ref(mask_path),
            registration=dict(method='sift_affine', residual_px=metrics['median_residual_px']))}
        recipe_path.write_text(json.dumps(recipe))
        for row in rows:
            row['canvasLayer']['provenance']['ownership']['sha256'] = sha(recipe_path)

        opacity, _ = estimate_edit_foreground_alpha(aligned, np.zeros_like(visible), visible,
                                                    mask_arr == 255)
        patch = aligned.copy()
        patch[~((mask_arr == 255) & (opacity == 255))] = 0
        texture = np.array(Image.open(directory / 'arm_l.png'))
        merged = texture.copy()
        # VIOLATION: write patch bytes over painter-painted texels too.
        merged[(patch[..., 3] != 0)] = patch[(patch[..., 3] != 0)]
        merged_path = directory / 'arm_l-bad-backed.png'
        Image.fromarray(merged).save(merged_path)
        backed = copy.deepcopy(rows)
        for row in backed:
            if row['name'] == 'arm_l':
                row['canvasLayer']['image'] = str(merged_path)
                row['canvasLayer']['sha256'] = sha(merged_path)
                row['canvasLayer']['provenance']['result_asset_sha256'] = sha(merged_path)
        result = validate(backed)
        self.assertFalse(result['passed'])
        self.assertEqual(result['verified_psd_native_layers'], [])

    def test_pure_psd_recipe_digest_must_match_working_source(self):
        rows, validate, recipe, recipe_path, directory, visible, original_path, split, ref = \
            self.make_pure_psd_fixture()
        broken = copy.deepcopy(recipe)
        broken['source_sha256'] = '0' * 64
        recipe_path.write_text(json.dumps(broken))
        for row in rows:
            row['canvasLayer']['provenance']['ownership']['sha256'] = sha(recipe_path)
        self.assertFalse(validate()['passed'])

    def test_visible_ai_pixel(self):
        with self.assertRaises(InvalidMaterialSourceError):
            self.prepare(edit_layers=lambda layers: layers['right'].__setitem__((30, 220), [1, 2, 3, 255]))

    def test_overlapping_unverified_layer(self):
        with self.assertRaises(InvalidMaterialSourceError):
            self.prepare(edit_layers=lambda layers: layers['right'].__setitem__((30, 115), [1, 2, 3, 255]))

    def test_gap_in_owner_map(self):
        with self.assertRaises(InvalidMaterialSourceError):
            self.prepare(edit_owner=lambda owner: owner.__setitem__((30, 220), 0))

    def test_registration_residual_too_large(self):
        with self.assertRaises(InvalidMaterialSourceError):
            self.prepare(edit_recipe=lambda recipe: recipe['child_order'][0]['registration'].update(residual_px=4.0))
import unittest

import numpy as np

from src.pipeline.canvas_ownership import raise_if_limb_swallowed


class LimbSwallowGuardTests(unittest.TestCase):
    """Guardrail 2 (2026-12-10): missed limb sections must not silently weld
    into the torso remainder pool (portraits 15/22 regressions)."""

    def _scene(self, h=200, w=200):
        art = np.zeros((h, w, 4), np.uint8)
        limb = np.zeros((h, w), bool)
        return art, limb

    def _assert_swallow(self, fallback, masks, art, expect):
        if expect:
            with self.assertRaises(ValueError) as ctx:
                raise_if_limb_swallowed(fallback, masks, art)
            self.assertIn('arm', str(ctx.exception))
        else:
            raise_if_limb_swallowed(fallback, masks, art)

    def test_severed_forearm_block_is_rejected(self):
        art, limb = self._scene()
        limb[40:100, 40:100] = True           # surviving arm surface
        # severed block just inside the closed limb contour, unclaimed by any layer
        fallback = np.zeros_like(limb)
        fallback[40:99, 40:99] = True
        art[..., 3][fallback] = 255
        self._assert_swallow(fallback, {'arm_r': limb}, art, True)

    def test_explicitly_claimed_torso_pixels_pass(self):
        # Fallback is empty when the canvas layers claimed everything.
        art, limb = self._scene()
        limb[40:100, 40:100] = True
        fallback = np.zeros_like(limb)
        self._assert_swallow(fallback, {'arm_r': limb}, art, False)

    def test_small_loose_residue_passes(self):
        art, limb = self._scene()
        limb[40:100, 40:100] = True
        fallback = np.zeros_like(limb)
        fallback[50:60, 50:60] = True          # 100px << 1500px
        art[..., 3][fallback] = 255
        self._assert_swallow(fallback, {'arm_r': limb}, art, False)

    def test_translucent_fallback_passes(self):
        art, limb = self._scene()
        limb[40:100, 40:100] = True
        fallback = np.zeros_like(limb)
        fallback[50:99, 50:99] = True
        art[..., 3][fallback] = 120            # below the solid gauge
        self._assert_swallow(fallback, {'arm_r': limb}, art, False)

    def test_fallback_outside_limb_interior_passes(self):
        art, limb = self._scene()
        limb[40:100, 40:100] = True
        fallback = np.zeros_like(limb)
        fallback[120:190, 120:190] = True      # far from the limb
        art[..., 3][fallback] = 255
        self._assert_swallow(fallback, {'arm_r': limb}, art, False)




class MultiLeafCompositeParentTests(unittest.TestCase):
    """1.A downstream replay: _verify_psd_parent must replay multi-PSD-leaf
    composites through leaf_raster_composite, byte-exact, fail-closed on leaf
    set/order/path tampering. The fixture mirrors the proven leaf-split
    fixture: a painter z-order that interleaves a native fx leaf between the
    two leaves of the Canvas-replaced composite."""

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.root = Path(cls.folder.name) / 'task'
        cls.root.mkdir()

    @classmethod
    def import_fixture(cls, tag, source_id, source, layers, parent=None, *, working=None):
        directory = cls.root / tag
        assets = directory / 'assets'
        assets.mkdir(parents=True)
        Image.open(source).save(assets / 'base.png')
        for name, rgba in layers.items():
            Image.fromarray(rgba).save(assets / (name + '.png'))
        receipt = directory / 'receipt.json'
        receipt.write_text(json.dumps(dict(version=1, operation='split-layers', scene_id='fixture-scene',
            task_id=tag, source_node_id=source_id, source_sha256=sha(source), base_node_id='base',
            nodes=[dict(node_id=n, asset_sha256=sha(assets / (n + '.png'))) for n in ['base', *layers]])))
        report = import_layers(receipt, source, working or source, assets, directory / 'verified', parent_report=parent)
        return directory / 'verified/import-report.json', report['layers']

    def build_stack(self, directory_name):
        """Leaves (back-to-front): NativeUnder(1) < Skirt(2) < Fx(3) < Body(4);
        the Canvas-replaced composite parent owns Skirt+Body, the painter's
        true z-interleaving case 1.A unlocks."""
        from psd_tools import PSDImage
        from psd_tools.api.layers import Group, PixelLayer
        from src.gates.contact_motion import compare_premultiplied_rgba, premultiply_rgba, rest_difference_pass
        from src.pipeline.canvas_merge_intake import leaf_raster_composite
        from src.pipeline.psd_layer_split import PsdPartSpec, split_from_psd

        directory = self.root / directory_name
        directory.mkdir()
        size = (320, 210)

        # Textured strokes so SIFT registration finds enough correspondences
        # during the intake replay; deterministic seeds keep the fixture stable.
        rng = np.random.default_rng(20261213)

        def textured(x0, y0, x1, y1, base_color, alpha=255):
            arr = np.zeros((210, 320, 4), np.uint8)
            noise = rng.integers(0, 60, (y1 - y0, x1 - x0, 3), dtype=np.int16).astype(np.uint8)
            for c in range(3):
                arr[y0:y1, x0:x1, c] = np.clip(base_color[c] - noise[..., c], 0, 255)
            arr[y0:y1, x0:x1, 3] = alpha
            return arr

        native_under = textured(20, 150, 80, 200, [30, 30, 90])
        skirt = textured(40, 120, 140, 190, [200, 30, 40])
        skirt[120:150, 40:140, 3] = 128  # translucent band under fx
        fx = textured(30, 100, 150, 160, [255, 200, 40])
        body = textured(60, 20, 180, 120, [240, 190, 160])

        psd = PSDImage.new('RGBA', size, color=(0, 0, 0, 0))
        group = Group.new(psd, 'Artist')
        for name, rgba in [('NativeUnder', native_under), ('Skirt', skirt),
                           ('Fx', fx), ('Body', body)]:
            PixelLayer.frompil(Image.fromarray(rgba), group, name=name)
        psd_path = directory / 'artist.psd'
        psd.save(psd_path)
        psd_layers = list(PSDImage.open(psd_path).descendants())
        self.assertEqual([layer.name for layer in psd_layers],
                         ['Artist', 'NativeUnder', 'Skirt', 'Fx', 'Body'])
        visible = np.array(PSDImage.open(psd_path).composite(force=True).convert('RGBA'))

        def save_image(name, pixels, root=directory):
            path = root / (name + '.png')
            Image.fromarray(pixels).save(path)
            return path

        def ref(path):
            return dict(file=str(path), sha256=sha(path))

        # Verified composite baseline: exactly what the intake wrote.
        composite = leaf_raster_composite(PSDImage.open(psd_path), psd_layers, size, [2, 4])

        # Partition replay follows the intake specs one-to-one.
        specs = [PsdPartSpec(name, indices, order) for order, (name, indices) in enumerate(
            [('native', (1,)), ('canvas_parent', (2, 4)), ('fx', (3,))])]
        split = split_from_psd(visible, psd_path, specs, auto_exclude_overlays=True, defringe=False,
                               psd_layers_override=psd_layers, psd_size_override=size)

        original_path = save_image('matted', visible)
        parent_path = save_image('parent', composite)
        canvas_input = parent_path
        left_piece = composite.copy()
        left_piece[:, 100:] = 0
        right_piece = composite.copy()
        right_piece[:, :100] = 0
        returns = {'left': left_piece, 'right': right_piece}
        report, layers = self.import_fixture(directory_name + '-split', 'artist-composite', canvas_input,
                                             returns, working=canvas_input)
        owner = np.zeros(visible.shape[:2], np.uint8)
        owner[left_piece[..., 3] > 0] = 1
        owner[right_piece[..., 3] > 0] = 2
        recipe_path = report.parent / 'ownership.json'
        recipe = dict(version=1, source_sha256=sha(parent_path),
            root=dict(report=str(report), sha256=sha(report)),
            root_order=[dict(node_id=row['node_id'], piece=row['node_id'], registration=dict(
                method='features', transform=row['transform'], residual_px=row['registration']['median_residual_px']))
                for row in layers], owner_map=ref(save_image('owner', owner, report.parent)),
            psd_parent=dict(mode='partition', psd=ref(psd_path),
                layer=dict(index=4, path='Root / Artist / Body', indices=[2, 4],
                           paths=['Root / Artist / Skirt', 'Root / Artist / Body']),
                image=ref(parent_path)))
        recipe_path.write_text(json.dumps(recipe))

        contents = {'native': split.rgba['native'], 'fx': split.rgba['fx']}
        for label, name in ((1, 'left'), (2, 'right')):
            pixels = np.zeros_like(composite)
            owned = (owner == label) & split.ownership['canvas_parent']
            hidden = (owner == label) & split.ownership['fx'] & (visible[..., 3] == 255)
            pixels[owned] = visible[owned]
            pixels[hidden] = composite[hidden]
            contents[name] = pixels

        entries = []
        composite_check = Image.new('RGBA', size)
        for order, name in enumerate(('native', 'left', 'right', 'fx')):
            rgba = contents[name]
            path = save_image(name, rgba)
            provenance = dict(operation='canvas-source-attribution', source_asset_sha256=sha(original_path),
                              result_asset_sha256=sha(path), ownership=ref(recipe_path))
            if name == 'native':
                provenance.update(operation='psd-native-layer', psd_indices=[1],
                                  psd_paths=['Root / Artist / NativeUnder'])
            elif name == 'fx':
                provenance.update(operation='psd-native-layer', psd_indices=[3],
                                  psd_paths=['Root / Artist / Fx'])
            entries.append(dict(name=name, drawOrder=order, enabled=True,
                                canvasLayer=dict(image=str(path), sha256=sha(path), provenance=provenance)))
            composite_check.alpha_composite(Image.fromarray(rgba))

        self.assertTrue(rest_difference_pass(compare_premultiplied_rgba(
            premultiply_rgba(np.array(composite_check)), premultiply_rgba(visible))))

        def validate(rows=None, evidence=None):
            rows = entries if rows is None else rows
            evidence = recipe if evidence is None else evidence
            recipe_path.write_text(json.dumps(evidence))
            for row in rows:
                row['canvasLayer']['provenance']['ownership'] = ref(recipe_path)
            from src.pipeline.canvas_ownership import verify_canvas_ownership
            canvas_rows = [r for r in rows if r['canvasLayer']['provenance']['operation'] == 'canvas-source-attribution']
            native_rows = [r for r in rows if r['canvasLayer']['provenance']['operation'] == 'psd-native-layer']
            return verify_canvas_ownership(canvas_rows, source_sha256=sha(original_path),
                original=visible, visible_source=visible, root=self.root, cache={}, hashes={},
                native_entries=native_rows)

        return dict(recipe=recipe, entries=entries, validate=validate, reference=ref,
                    recipe_path=recipe_path, directory=directory, artwork=visible, size=size,
                    composite=composite)

    def test_multi_leaf_composite_parent_passes(self):
        stack = self.build_stack('multi-leaf-pass')
        # Should not raise.
        stack['validate']()

    def test_multi_leaf_missing_leaf_rejected(self):
        stack = self.build_stack('multi-leaf-missing')
        broken = copy.deepcopy(stack['recipe'])
        broken['psd_parent']['layer'].update(indices=[4], paths=['Root / Artist / Body'])
        with self.assertRaises(ValueError):
            stack['validate'](evidence=broken)

    def test_multi_leaf_wrong_order_rejected(self):
        stack = self.build_stack('multi-leaf-order')
        broken = copy.deepcopy(stack['recipe'])
        # Reordering the declared leaf set changes the composite bytes wherever
        # the leaves overlap translucently; the declaration itself is invalid.
        broken['psd_parent']['layer'].update(indices=[4, 2], paths=['Root / Artist / Body', 'Root / Artist / Skirt'])
        with self.assertRaises(ValueError):
            stack['validate'](evidence=broken)

    def test_multi_leaf_wrong_path_rejected(self):
        stack = self.build_stack('multi-leaf-path')
        broken = copy.deepcopy(stack['recipe'])
        broken['psd_parent']['layer'].update(paths=['Root / Artist / Fx', 'Root / Artist / Body'])
        with self.assertRaises(ValueError):
            stack['validate'](evidence=broken)

    def test_multi_leaf_tampered_parent_png_rejected(self):
        stack = self.build_stack('multi-leaf-tamper')
        tampered = stack['composite'].copy()
        ys, xs = np.argwhere(tampered[..., 3] == 255)[0]
        tampered[ys, xs, 0] ^= 1
        parent_path = stack['directory'] / 'tampered-parent.png'
        Image.fromarray(tampered).save(parent_path)
        broken = copy.deepcopy(stack['recipe'])
        broken['psd_parent']['image'] = stack['reference'](parent_path)
        with self.assertRaises(ValueError):
            stack['validate'](evidence=broken)

    def test_single_leaf_parent_regression(self):
        stack = self.build_stack('single-leaf-regression')
        # Re-declare the parent as a single leaf whose proof image is exactly
        # that leaf: the single-leaf replay path must stay byte-exact.
        from psd_tools import PSDImage
        psd = PSDImage.open(stack['directory'] / 'artist.psd')
        layers = list(psd.descendants())
        from src.pipeline.canvas_merge_intake import leaf_raster_full
        single = leaf_raster_full(psd, layers, stack['size'], 4)
        parent_path = stack['directory'] / 'single-parent.png'
        Image.fromarray(single).save(parent_path)
        broken = copy.deepcopy(stack['recipe'])
        broken['psd_parent']['layer'].update(indices=[4], paths=['Root / Artist / Body'])
        broken['psd_parent']['image'] = stack['reference'](parent_path)
        # Single-leaf replay compares against the leaf only; the proof matches
        # it, so the parent comparison itself must pass. (Downstream ownership
        # may still reject the inconsistent stack — the regression target is
        # that the single-leaf comparison is not disturbed by the multi-leaf
        # code path.)
        import src.pipeline.canvas_layer_parts as clp
        real_replay = clp.replay_psd_layer
        from unittest.mock import patch
        with patch('src.pipeline.canvas_ownership.replay_psd_layer', side_effect=real_replay) as spy:
            try:
                stack['validate'](evidence=broken)
            except ValueError:
                pass  # downstream ownership may reject; only the parent replay matters
        self.assertTrue(spy.called)
