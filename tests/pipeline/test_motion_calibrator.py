"""Deterministic amplitude calibration: rules and iteration loop."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.pipeline.motion_calibrator import (calibrate_general_plan, decide_adjustments,
                                            MAX_CALIBRATION_ROUNDS, WEAPON_TARGET_DEG)

ROOT = Path(__file__).resolve().parents[2]
POLICY = json.loads((ROOT / 'docs/contracts/torchlight-2d-motion-reference.json')
                    .read_text())['acceptance']['motion_floor']


def module(mid, role, **extra):
    row = {'id': mid, 'role': role, 'motionProfile': 'sway', 'motion_scale': 1.0,
           'pieces': [{'id': mid}], 'parent': 'torso'}
    row.update(extra)
    return row


def floor_row(mid, role, angle, tip, meets, *, category=None, scale=1.0, support=False,
              integrated=False):
    return {'id': mid, 'role': role, 'category': category, 'motion_scale': scale,
            'angle_peak_to_peak_deg': angle, 'tip_peak_from_rest_px': tip,
            'support': support, 'meets_reference': meets, 'moving': True,
            'integrated_sway': integrated}


def state(modules, *, violations=None, floor_modules=None, needs_review=None, status='fail'):
    floor = None
    if floor_modules is not None:
        floor = {'status': status, 'modules': floor_modules,
                 'categories': {}, 'issues': [], 'body_height_px': 1000}
    return {'modules': modules, 'hardware_violations': violations or [],
            'needs_review': needs_review or [], 'floor': floor}


class DecideAdjustmentTests(unittest.TestCase):
    def test_weapon_over_rotation_presses_to_safe_band(self):
        modules = [module('torso', 'torso', motionProfile='breath', parent=None),
                   module('weapon', 'weapon', shape='rigid')]
        snapshot = state(modules, violations=[{'module': 'weapon', 'degrees': 2.9, 'time': 1.}])
        scales, actions, unresolved, _ceil = decide_adjustments(snapshot, POLICY, 48, 1000)
        self.assertAlmostEqual(scales['weapon'], round(WEAPON_TARGET_DEG / 2.9, 4), places=4)
        self.assertFalse(unresolved)
        self.assertEqual(actions['weapon'][0]['kind'], 'hardware_press')
        # The torso keeps its amplitude; only the violating weapon is pressed.
        self.assertEqual(scales['torso'], 1.0)

    def test_below_floor_limb_and_soft_raise_with_margin(self):
        modules = [module('arm', 'arm'), module('hair', 'hair')]
        rows = [floor_row('arm', 'arm', 1.0, 1.4, False, category='limbs'),
                floor_row('hair', 'hair', 0.9, 2.4, False, category='soft')]
        scales, actions, unresolved, _ceil = decide_adjustments(
            state(modules, floor_modules=rows), POLICY, 48, 1000)
        limbs = POLICY['categories']['limbs']
        expected = min(2.0, 1.5 * max(limbs['angle_peak_to_peak_deg'] / 1.0,
                                       limbs['tip_peak_from_rest_height_pct'] / (1.4 / 10)))
        self.assertAlmostEqual(scales['arm'], round(min(2.0, expected), 4), places=3)
        self.assertEqual(actions['arm'][0]['kind'], 'floor_raise')
        self.assertEqual(actions['hair'][0]['kind'], 'floor_raise')
        self.assertGreater(scales['hair'], 1.0)
        self.assertFalse(unresolved)

    def test_integrated_sway_weapon_raise_is_capped_below_hardware_limit(self):
        modules = [module('weapon', 'weapon', shape='rigid')]
        rows = [floor_row('weapon', 'weapon', 0.5, 20.0, False, category='weapon',
                          integrated=True)]
        scales, _act, _unr, _ceil = decide_adjustments(state(modules, floor_modules=rows), POLICY, 48, 1000,
                                          sway_weapon_ids={'weapon'})
        # 1.0deg floor with 1.5 margin would target 1.5/0.5 = 3.0x (1.5deg),
        # but the raise must never aim beyond the 1.8deg hardware ceiling.
        self.assertAlmostEqual(scales['weapon'], round(1.8 / 0.5, 4) if 1.8 / 0.5 < 2.0 else 2.0,
                               places=4)
        self.assertLessEqual(scales['weapon'] * 0.5, 1.8 + 1e-9)

    def test_real_motion_floor_rows_drive_integrated_sway_via_contract_ids(self):
        """inspect/evaluate_motion_floor rows never carry `integrated_sway`; the
        calibrator must classify sway weapons from the contract id set."""
        from src.gates.motion_floor import evaluate_motion_floor

        def measured(angle, tip):
            return dict(angle_peak_to_peak_deg=angle, tip_peak_from_rest_px=tip,
                        relative_to_torso_px=10.0, absolute_tip_peak_px=max(tip, 1.0))

        contract_modules = [dict(id='weapon', role='weapon', motion='required',
                                 effective_scale=1.0, generalRig=True, integrated_sway=True,
                                 pieces=['weapon'])]
        weapons = {'weapon'}
        # 1.5deg + sufficient tip: meets the 1.0deg integrated floor. A misread
        # as a regular 2.9deg weapon would drag it upward toward the 2.0deg red line.
        floor = evaluate_motion_floor(copy.deepcopy(contract_modules),
                                      {'weapon': measured(1.5, 5.0)}, 1000, POLICY, {})
        row = next(r for r in floor['modules'] if r['id'] == 'weapon')
        self.assertTrue(row['meets_reference'])
        self.assertNotIn('integrated_sway', row)
        scales, actions, unresolved, _ceil = decide_adjustments(
            state([module('weapon', 'weapon', shape='rigid')], floor_modules=floor['modules']),
            POLICY, 48, 1000, sway_weapon_ids=weapons)
        self.assertEqual(scales['weapon'], 1.0)
        self.assertNotIn('weapon', actions)

        # Same 1.5deg angle but a tip deficit: raise is capped at 1.8deg ceiling,
        # never pushed beyond the 2.0deg hardware red line.
        floor = evaluate_motion_floor(copy.deepcopy(contract_modules),
                                      {'weapon': measured(1.5, 2.0)}, 1000, POLICY, {})
        row = next(r for r in floor['modules'] if r['id'] == 'weapon')
        self.assertFalse(row['meets_reference'])
        self.assertNotIn('integrated_sway', row)
        scales, actions, _unr, _ceil = decide_adjustments(
            state([module('weapon', 'weapon', shape='rigid')], floor_modules=floor['modules']),
            POLICY, 48, 1000, sway_weapon_ids=weapons)
        self.assertAlmostEqual(scales['weapon'], round(1.8 / 1.5, 4), places=4)
        self.assertLessEqual(scales['weapon'] * 1.5, 1.8 + 1e-9)

    def test_over_limit_seam_presses_lively_side_without_breaking_floor(self):
        modules = [module('cape', 'cape'), module('arm', 'arm')]
        rows = [floor_row('cape', 'cape', 3.9, 15.0, True, category='soft'),
                floor_row('arm', 'arm', 2.1, 3.0, True, category='limbs')]
        seam = {'rear': 'cape', 'front': 'arm', 'required_width_px': 40}
        scales, actions, unresolved, _ceil = decide_adjustments(
            state(modules, floor_modules=rows, needs_review=[seam]), POLICY, 24, 1000)
        # cape margin = min(3.9/1.9, 15*100/1000/0.483) = min(2.05, 3.1) = 2.05
        # arm margin = min(2.1/2.06, 3.0/2.83) = min(1.019, 1.06) = 1.019 -> not pressable
        # under the 1.4x floor cushion (allowed 1.4/1.019 > 1).
        # The seam target 0.92*24/40 = 0.552 undercuts the cape cushion itself
        # (1.4/2.0526 = 0.6821): the press lands ON the cushion, never below it.
        target = 0.92 * 24 / 40
        cushion = 1.4 / 2.0526
        self.assertGreater(cushion, target)
        self.assertAlmostEqual(scales['cape'], round(cushion, 4), places=3)
        self.assertEqual(actions['cape'][0]['kind'], 'seam_press')
        self.assertEqual(scales['arm'], 1.0)
        pressed = [mid for mid in ('cape', 'arm') if scales[mid] < 1.0]
        self.assertEqual(len(pressed), 1)
        self.assertFalse(unresolved)

    def test_unpressable_seam_stays_unresolved_instead_of_breaking_floor(self):
        modules = [module('cape', 'cape'), module('arm', 'arm')]
        rows = [floor_row('cape', 'cape', 1.93, 5.0, True, category='soft'),
                floor_row('arm', 'arm', 2.08, 2.85, True, category='limbs')]
        seam = {'rear': 'cape', 'front': 'arm', 'required_width_px': 60}
        scales, actions, unresolved, _ceil = decide_adjustments(
            state(modules, floor_modules=rows, needs_review=[seam]), POLICY, 24, 1000)
        # cape margin 1.93/1.9 = 1.016 -> allowed 1.063 > 0.98 (no headroom)
        # arm margin min(2.08/2.06, 2.85/2.83) = 1.007 -> no headroom either
        self.assertEqual(scales['cape'], 1.0)
        self.assertEqual(scales['arm'], 1.0)
        self.assertEqual(len(unresolved), 1)
        self.assertEqual(unresolved[0]['reason'], 'no_side_pressable_above_floor')

    def test_seam_press_prefers_the_side_with_more_floor_headroom(self):
        # Regression: max() used to pick the side with the LARGEST allowed
        # factor, which is the module already hugging its floor; min() must
        # press the livelier side instead.
        modules = [module('cape', 'cape'), module('arm', 'arm')]
        rows = [floor_row('cape', 'cape', 3.9, 15.0, True, category='soft'),
                floor_row('arm', 'arm', 2.7, 4.5, True, category='limbs')]
        seam = {'rear': 'cape', 'front': 'arm', 'required_width_px': 200}
        scales, actions, unresolved, _ceil = decide_adjustments(
            state(modules, floor_modules=rows, needs_review=[seam]), POLICY, 24, 1000)
        # ratio = 0.92*24/200 = 0.1104; cape margin min(2.05, 8.28) = 2.05 -> allowed 0.526
        # arm margin min(1.31, 1.59) = 1.31 -> allowed 0.824; both are pressable, but the
        # cape carries far more headroom, so it must absorb the press alone.
        self.assertLess(scales['cape'], 1.0)
        self.assertAlmostEqual(scales['cape'], round(1.4 / 2.0526, 4), places=3)
        self.assertEqual(scales['arm'], 1.0)
        self.assertFalse(unresolved)

    def test_seam_presses_compose_by_minimum_not_by_multiplication(self):
        # Regression: a module named by several seams must take the tightest
        # single factor, never a compounding product of all of them.
        modules = [module('tail', 'tail'), module('fin', 'fin'), module('stream', 'stream')]
        rows = [floor_row('tail', 'tail', 6.0, 40.0, True, category='soft'),
                floor_row('fin', 'fin', 2.6, 3.0, True, category='soft'),
                floor_row('stream', 'stream', 2.6, 3.0, True, category='soft')]
        seams = [{'rear': 'fin', 'front': 'tail', 'required_width_px': 100},
                 {'rear': 'stream', 'front': 'tail', 'required_width_px': 160},
                 {'rear': 'fin', 'front': 'tail', 'required_width_px': 120}]
        scales, actions, unresolved, _ceil = decide_adjustments(
            state(modules, floor_modules=rows, needs_review=seams), POLICY, 24, 1000)
        # The tail has huge headroom (allowed ~0.342) while the fins hug their
        # floor (allowed ~0.79): the tail absorbs every press. Its factor must
        # be the tightest single seam press (ratio 0.92*24/160 = 0.138 is below
        # its floor cushion, so the cushion 0.342 governs for that seam, while
        # ratio 0.92*24/100 = 0.2208 < 0.342 also cushions; the tightest press
        # across the three seams is max(0.184, 0.342)=0.342 vs 0.138->0.342 vs
        # 0.2208->0.342 -> exactly the 1.4x floor cushion) and never the
        # compounding product 0.342^3.
        self.assertAlmostEqual(scales['tail'], round(1.4 / (6.0 / 1.9), 4), places=4)
        self.assertGreater(scales['tail'], 0.3)
        presses = [a for a in actions['tail'] if a['kind'] == 'seam_press']
        self.assertEqual(len(presses), 3)
        # The floor cushion guarantees the press can never break the floor.
        self.assertGreaterEqual(scales['tail'] * 6.0 / 1.9, 1.08 - 1e-6)

    def test_gentle_press_walks_down_to_the_floor_cushion_when_ratio_outreaches_headroom(self):
        # Regression: when the required press factor is smaller than the
        # floor-safe factor, the module still eases down toward the cushion
        # instead of the seam being abandoned as unresolvable.
        modules = [module('cape', 'cape'), module('arm', 'arm')]
        rows = [floor_row('cape', 'cape', 4.5, 20.0, True, category='soft'),
                floor_row('arm', 'arm', 2.7, 4.5, True, category='limbs')]
        seam = {'rear': 'cape', 'front': 'arm', 'required_width_px': 120}
        scales, actions, unresolved, _ceil = decide_adjustments(
            state(modules, floor_modules=rows, needs_review=[seam]), POLICY, 24, 1000)
        # ratio = 0.92*24/120 = 0.184; cape margin min(4.5/1.9, 20/4.83) = 2.368
        # -> pressable under the 1.4x cushion since 1.4/2.368 = 0.591 < 0.98;
        # ratio < cushion, so the press lands ON the floor-safe cushion 0.591
        # rather than giving up (and never below it).
        self.assertAlmostEqual(scales['cape'], round(1.4 / (4.5 / 1.9), 4), places=3)
        self.assertEqual(scales['arm'], 1.0)
        self.assertFalse(unresolved)

    def test_hardware_press_module_is_never_seam_pressed_on_stale_metrics(self):
        # Regression: a module already pressed for a hardware violation in the
        # same round was measured against pre-press floor metrics; pressing it
        # again for a seam on those stale metrics can crush it below its floor.
        # It must defer to the next round instead of compounding both presses.
        modules = [module('cape', 'cape'), module('weapon', 'weapon', shape='rigid')]
        rows = [floor_row('cape', 'cape', 2.0, 5.0, True, category='soft'),
                floor_row('weapon', 'weapon', 1.5, 20.0, True, category='weapon')]
        seam = {'rear': 'cape', 'front': 'weapon', 'required_width_px': 120}
        scales, actions, unresolved, _ceil = decide_adjustments(
            state(modules, violations=[{'module': 'weapon', 'degrees': 2.9, 'time': 1.}],
                  floor_modules=rows, needs_review=[seam]), POLICY, 24, 1000)
        # The weapon takes exactly one hardware press this round...
        self.assertEqual([a['kind'] for a in actions.get('weapon', [])], ['hardware_press'])
        self.assertAlmostEqual(scales['weapon'], round(WEAPON_TARGET_DEG / 2.9, 4), places=4)
        # ...the cape hugs its floor (margin 2.0/1.9 = 1.05 -> no headroom), so
        # neither side can absorb the seam: it defers unresolved instead of
        # compounding a seam press onto the freshly hardware-pressed weapon.
        self.assertFalse(any(a['kind'] == 'seam_press' for acts in actions.values() for a in acts))
        self.assertEqual(len(unresolved), 1)
        self.assertEqual(unresolved[0]['reason'], 'conflict_hardware_press_vs_press')
        self.assertEqual(unresolved[0]['module'], 'weapon')

    def test_hardware_press_conflict_does_not_block_the_pressable_side(self):
        # The hardware-pressed side is excluded from candidates, but the seam
        # still converges by pressing the other side when it has headroom.
        modules = [module('cape', 'cape'), module('weapon', 'weapon', shape='rigid')]
        rows = [floor_row('cape', 'cape', 6.0, 20.0, True, category='soft'),
                floor_row('weapon', 'weapon', 1.5, 20.0, True, category='weapon')]
        seam = {'rear': 'cape', 'front': 'weapon', 'required_width_px': 120}
        scales, actions, unresolved, _ceil = decide_adjustments(
            state(modules, violations=[{'module': 'weapon', 'degrees': 2.9, 'time': 1.}],
                  floor_modules=rows, needs_review=[seam]), POLICY, 24, 1000)
        self.assertEqual([a['kind'] for a in actions.get('weapon', [])], ['hardware_press'])
        self.assertEqual([a['kind'] for a in actions.get('cape', [])], ['seam_press'])
        self.assertAlmostEqual(scales['cape'], round(1.4 / (6.0 / 1.9), 4), places=3)
        self.assertFalse(unresolved)

    def test_sway_weapon_ancestor_seam_presses_weapon_not_ancestor(self):
        # Regression (portrait 19 scythe): a rigid integrated sway weapon rotates
        # around its own pivot regardless of torso scaling, so pressing the torso
        # side of the weapon-body seam never reduces their separation. The old
        # min-headroom pick crushed the torso from 1.0 toward 0.39 across six
        # rounds while the seam width stayed constant. Only the weapon side may
        # absorb the press.
        modules = [module('torso', 'torso', motionProfile='breath', parent=None),
                   module('weapon', 'weapon', shape='rigid')]
        rows = [floor_row('torso', 'torso', 2.5, 30.0, True, category='limbs'),
                floor_row('weapon', 'weapon', 3.2, 50.0, True, category='weapon')]
        seam = {'rear': 'weapon', 'front': 'torso', 'required_width_px': 52}
        scales, actions, unresolved, _ceil = decide_adjustments(
            state(modules, floor_modules=rows, needs_review=[seam]), POLICY, 47, 3942,
            sway_weapon_ids={'weapon'})
        self.assertEqual(scales['torso'], 1.0)
        self.assertLess(scales['weapon'], 1.0)
        self.assertEqual(actions['weapon'][0]['kind'], 'seam_press')
        # ratio = 0.92*47/52 = 0.8315; weapon margin is generous so the press
        # lands near that ratio rather than the floor cushion.
        self.assertAlmostEqual(scales['weapon'], round(max(0.92 * 47 / 52, 0.0), 4), places=3)
        self.assertFalse(unresolved)

    def test_sway_weapon_ancestor_seam_unpressable_reports_honestly(self):
        # When the sway weapon itself hugs its floor, the seam must surface as
        # unresolved instead of silently crushing the ineffective ancestor.
        modules = [module('torso', 'torso', motionProfile='breath', parent=None),
                   module('weapon', 'weapon', shape='rigid')]
        rows = [floor_row('torso', 'torso', 2.5, 18.0, True, category='limbs'),
                floor_row('weapon', 'weapon', 1.02, 10.2, True, category='weapon')]
        seam = {'rear': 'weapon', 'front': 'torso', 'required_width_px': 80}
        scales, actions, unresolved, _ceil = decide_adjustments(
            state(modules, floor_modules=rows, needs_review=[seam]), POLICY, 47, 1000,
            sway_weapon_ids={'weapon'})
        self.assertEqual(scales['torso'], 1.0)
        self.assertEqual(scales['weapon'], 1.0)
        self.assertEqual(len(unresolved), 1)
        self.assertEqual(unresolved[0]['reason'], 'sway_weapon_not_pressable_above_floor')
        self.assertEqual(unresolved[0]['module'], 'weapon')

    def test_sway_restriction_does_not_apply_to_non_ancestor_seams(self):
        # A sway weapon pressed against an unrelated module keeps the ordinary
        # min-headroom selection: both sides move independently there.
        modules = [module('cape', 'cape', parent=None),
                   module('weapon', 'weapon', shape='rigid', parent=None)]
        rows = [floor_row('cape', 'cape', 3.9, 15.0, True, category='soft'),
                floor_row('weapon', 'weapon', 1.5, 20.0, True, category='weapon')]
        seam = {'rear': 'weapon', 'front': 'cape', 'required_width_px': 200}
        scales, actions, unresolved, _ceil = decide_adjustments(
            state(modules, floor_modules=rows, needs_review=[seam]), POLICY, 24, 1000,
            sway_weapon_ids={'weapon'})
        # The cape carries far more headroom; with no ancestor relation the
        # ordinary rule presses the livelier side.
        self.assertLess(scales['cape'], 1.0)
        self.assertEqual(scales['weapon'], 1.0)
        self.assertFalse(unresolved)

    def test_sway_unpressable_not_shadowed_by_ancestor_conflict(self):
        # Regression: when the sway weapon has no floor headroom AND its excluded
        # ancestor side happens to take a floor_raise the same round, the report
        # must still be sway_weapon_not_pressable_above_floor — the ancestor's
        # conflict is irrelevant to a seam only the weapon can close.
        modules = [module('torso', 'torso', motionProfile='breath', parent=None),
                   module('weapon', 'weapon', shape='rigid')]
        rows = [floor_row('torso', 'torso', 1.0, 1.4, False, category='limbs'),
                floor_row('weapon', 'weapon', 1.02, 10.2, True, category='weapon')]
        seam = {'rear': 'weapon', 'front': 'torso', 'required_width_px': 80}
        scales, actions, unresolved, _ceil = decide_adjustments(
            state(modules, floor_modules=rows, needs_review=[seam]), POLICY, 47, 1000,
            sway_weapon_ids={'weapon'})
        # The torso was floor-raised this round (sanity: the conflict exists)...
        self.assertEqual(actions['torso'][0]['kind'], 'floor_raise')
        # ...but the seam must still be attributed to the weapon honestly.
        self.assertEqual(len(unresolved), 1)
        self.assertEqual(unresolved[0]['reason'], 'sway_weapon_not_pressable_above_floor')
        self.assertEqual(unresolved[0]['module'], 'weapon')
        self.assertEqual(scales['torso'], round(scales['torso'], 4))  # only the floor_raise applies
        self.assertFalse(any(a['kind'] == 'seam_press' for acts in actions.values() for a in acts))

    def test_sway_restriction_covers_multi_hop_ancestor_chains(self):
        # Regression: weapon -> grip host -> torso — a seam against any rigid
        # ancestor in the chain may only be closed by pressing the weapon.
        modules = [module('torso', 'torso', motionProfile='breath', parent=None),
                   module('grip_arm', 'arm', parent='torso'),
                   module('weapon', 'weapon', shape='rigid', parent='grip_arm')]
        rows = [floor_row('torso', 'torso', 2.5, 18.0, True, category='limbs'),
                floor_row('grip_arm', 'arm', 2.5, 4.0, True, category='limbs'),
                floor_row('weapon', 'weapon', 3.2, 50.0, True, category='weapon')]
        seam = {'rear': 'weapon', 'front': 'torso', 'required_width_px': 52}
        scales, actions, unresolved, _ceil = decide_adjustments(
            state(modules, floor_modules=rows, needs_review=[seam]), POLICY, 47, 3942,
            sway_weapon_ids={'weapon'})
        self.assertEqual(scales['torso'], 1.0)
        self.assertEqual(scales['grip_arm'], 1.0)
        self.assertLess(scales['weapon'], 1.0)
        self.assertEqual(actions['weapon'][0]['kind'], 'seam_press')
        self.assertFalse(unresolved)
        # Same for the direct grip host seam.
        seam2 = {'rear': 'weapon', 'front': 'grip_arm', 'required_width_px': 52}
        scales2, actions2, unresolved2, _c2 = decide_adjustments(
            state(modules, floor_modules=rows, needs_review=[seam2]), POLICY, 47, 3942,
            sway_weapon_ids={'weapon'})
        self.assertEqual(scales2['grip_arm'], 1.0)
        self.assertLess(scales2['weapon'], 1.0)
        self.assertFalse(unresolved2)

    def test_effect_group_modules_are_never_seam_pressed_below_floor(self):
        # Shape-preserved locked effects ride the parent chain: pressing their
        # motion_scale does not reduce seam travel, so it must never be applied
        # (it would only crush them below the motion floor).
        modules = [module('spray', 'effect_group', motionProfile='soft_bend'),
                   module('tail', 'tail')]
        rows = [floor_row('spray', 'effect_group', 3.6, 56.0, True, category='effects'),
                floor_row('tail', 'tail', 3.0, 18.0, True, category='soft', scale=1.0)]
        seam = {'rear': 'spray', 'front': 'tail', 'required_width_px': 120}
        scales, actions, unresolved, _ceil = decide_adjustments(
            state(modules, floor_modules=rows, needs_review=[seam]), POLICY, 48, 1000)
        self.assertEqual(scales['spray'], 1.0)
        self.assertNotIn('spray', actions)
        self.assertEqual([a['kind'] for a in actions.get('tail', [])], ['seam_press'])
        self.assertFalse(unresolved)

        # When the only pressable side is the effect itself the seam stays
        # unresolved instead of crushing the effect below its floor.
        no_headroom = [floor_row('spray', 'effect_group', 2.5, 25.0, True, category='effects'),
                       floor_row('tail', 'tail', 1.9, 19.5, True, category='soft')]
        scales, actions, unresolved, _ceil = decide_adjustments(
            state(modules, floor_modules=no_headroom, needs_review=[seam]), POLICY, 48, 1000)
        self.assertEqual(scales['spray'], 1.0)
        self.assertEqual(scales['tail'], 1.0)
        self.assertEqual(unresolved[0]['reason'], 'no_side_pressable_above_floor')

        # partClass-based effect rows are excluded the same way.
        pieces = [module('mist', 'effect_group', motionProfile='soft_bend', partClass='effect')]
        rows = [floor_row('mist', 'effect_group', 3.6, 56.0, True, category='effects')]
        seam = {'rear': 'mist', 'front': 'tail', 'required_width_px': 120}
        mods = pieces + [module('tail', 'tail')]
        rows.append(floor_row('tail', 'tail', 1.9, 19.5, True, category='soft'))
        scales, actions, unresolved, _ceil = decide_adjustments(
            state(mods, floor_modules=rows, needs_review=[seam]), POLICY, 48, 1000)
        self.assertEqual(scales['mist'], 1.0)
        self.assertNotIn('mist', actions)

    def test_ceiling_press_reins_in_overflung_soft_fins(self):
        # Regression: a translucent fin at 15deg / 20% body height (far beyond
        # the healthy idle envelope of the official references) must be pressed
        # into the ceiling band, clamped at the 1.4x floor cushion and never
        # crushed below it.
        modules = [module('fin', 'fin')]
        rows = [floor_row('fin', 'fin', 15.0, 200.0, True, category='soft')]
        scales, actions, unresolved, ceiling = decide_adjustments(
            state(modules, floor_modules=rows), POLICY, 48, 1000)
        kinds = [a['kind'] for a in actions.get('fin', [])]
        self.assertIn('ceiling_press', kinds)
        self.assertEqual(len(ceiling), 1)
        self.assertEqual(ceiling[0]['module'], 'fin')
        # The 20% tip demands factor 0.095, but the floor cushion clamps the
        # press at 1.4/margin so the fin is never crushed below its floor:
        # margin = min(15/1.9, 200*100/1000/0.483) = min(7.89, 41.4) = 7.89.
        cushion = 1.4 / (15.0 / 1.9)
        self.assertAlmostEqual(scales['fin'], round(cushion, 4), places=3)
        pressed_angle = 15.0 * scales['fin']
        self.assertGreaterEqual(pressed_angle, 1.9 * 1.4 - 1.5e-3)
        self.assertLess(pressed_angle, 15.0 / 2)
        self.assertFalse(unresolved)

        # A module already inside the healthy band is untouched.
        healthy = [floor_row('fin', 'fin', 3.0, 15.0, True, category='soft')]
        scales, actions, unresolved, ceiling = decide_adjustments(
            state(modules, floor_modules=healthy), POLICY, 48, 1000)
        self.assertEqual(scales['fin'], 1.0)
        self.assertNotIn('fin', actions)
        self.assertFalse(ceiling)

    def test_ceiling_press_merges_with_seams_as_single_factor_above_floor(self):
        # An overflung limb facing several seams must receive exactly one
        # tightest factor (never compounded) and stay above the floor cushion.
        modules = [module('arm', 'arm'), module('cloth', 'cloth')]
        rows = [floor_row('arm', 'arm', 10.3, 20.0, True, category='limbs'),
                floor_row('cloth', 'cloth', 3.0, 15.0, True, category='soft')]
        seams = [{'rear': 'arm', 'front': 'cloth', 'required_width_px': 60},
                 {'rear': 'cloth', 'front': 'arm', 'required_width_px': 80}]
        scales, actions, unresolved, ceiling = decide_adjustments(
            state(modules, floor_modules=rows, needs_review=seams), POLICY, 24, 1000)
        arm_actions = [a['kind'] for a in actions.get('arm', [])]
        self.assertIn('ceiling_press', arm_actions)
        self.assertEqual(arm_actions.count('seam_press'), 2)
        kinds_applied = [a for a in actions['arm'] if a['kind'] in ('seam_press', 'ceiling_press')]
        tightest = min(a['factor'] for a in kinds_applied)
        # limb margin 10.3/2.06 = 5.0 -> cushion at 1.4/5.0 = 0.28;
        # ceiling target 0.95*8.0/10.3 = 0.7379 -> final scale == tightest factor.
        cushion = 1.4 / (10.3 / 2.06)
        expected = max(tightest, cushion)
        self.assertAlmostEqual(scales['arm'], round(expected, 4), places=3)
        self.assertGreaterEqual(10.3 * scales['arm'], 2.06 * 1.4 - 1.5e-3)
        # One application only: without merging, two seam factors plus the
        # ceiling factor would compound far below this value.
        self.assertGreater(scales['arm'], tightest * 0.5)
        self.assertFalse(unresolved)

    def test_bias_aware_ceiling_press_converges_inherited_motion(self):
        # A child soft module measuring bias + own * scale (parent-inherited
        # fixed sway) never converges under purely proportional pressing:
        # each round only removes part of the excess. With two measurement
        # points the bias-aware press solves the target scale in one step.
        modules = [module('tail', 'tail', motion_scale=0.318)]
        rows = [floor_row('tail', 'tail', 13.08, 25.0, True, category='soft', scale=0.318)]
        # measured = 1.8 + 35.3774 * scale  ->  scale 0.318 gives 13.05
        prior = {'tail': {'scale': 0.448, 'angle': 17.65, 'tip': 100.0, 'pressed': True}}
        scales, actions, unresolved, ceiling = decide_adjustments(
            state(modules, floor_modules=rows), POLICY, 48, 1000, prior=prior)
        kinds = [a['kind'] for a in actions.get('tail', [])]
        self.assertIn('ceiling_press', kinds)
        # own = (17.65 - 13.08) / (0.448 - 0.318) = 35.15, bias = 1.80
        # target_scale = (0.95*9.5 - 1.8) / own
        own = (17.65 - 13.08) / (0.448 - 0.318)
        self.assertAlmostEqual(scales['tail'], round((0.95 * 9.5 - 1.8) / own, 4), places=2)
        predicted = 1.8 + own * scales['tail']
        self.assertLessEqual(predicted, 9.5 + 1e-6)
        self.assertGreaterEqual(predicted, 1.9 * 1.4 - 1e-9)
        self.assertFalse(unresolved)

        # First press without prior measurements stays proportional: the
        # factor multiplies the module's base scale of 0.318.
        proportional = 0.318 * 0.95 * 9.5 / 13.08
        scales, actions, _, _ = decide_adjustments(
            state(modules, floor_modules=rows), POLICY, 48, 1000)
        self.assertAlmostEqual(scales['tail'], round(proportional, 4), places=3)

        # Degenerate estimates (own <= 0) fall back to proportional pressing
        # instead of dividing by noise.
        bad_prior = {'tail': {'scale': 0.448, 'value': 8.08, 'pressed': True}}
        scales, actions, _, _ = decide_adjustments(
            state(modules, floor_modules=rows), POLICY, 48, 1000, prior=bad_prior)
        self.assertAlmostEqual(scales['tail'], round(proportional, 4), places=3)

    def test_bias_press_simulated_loop_converges_within_four_rounds(self):
        # Simulate the full driver loop for measured = 1.5 + 10 * scale
        # (soft angle). Proportional-only pressing cannot drop below 6deg in
        # six rounds; bias-aware pressing must converge in at most four.
        def measured(scale):
            return 1.5 + 10.0 * scale
        scale = 1.0
        history = []
        converged_round = None
        for iteration in range(1, 7):
            angle = measured(scale)
            modules = [module('tail', 'tail', motion_scale=scale)]
            rows = [floor_row('tail', 'tail', angle, 25.0, angle >= 1.9, category='soft', scale=scale)]
            prior = history[-1] if history else None
            scales, actions, unresolved, ceiling = decide_adjustments(
                state(modules, floor_modules=rows), POLICY, 48, 1000, prior=prior)
            if angle <= 9.5 and angle >= 1.9:
                converged_round = iteration
                break
            history.append({'tail': {'scale': scale, 'angle': angle, 'tip': 25.0,
                                     'pressed': any(a['kind'] == 'ceiling_press'
                                                    for a in actions.get('tail', []))}})
            scale = scales['tail']
        self.assertIsNotNone(converged_round)
        self.assertLessEqual(converged_round, 4)
        self.assertGreaterEqual(measured(scale), 1.9 * 1.4 - 1.5e-3)

    def test_tip_bias_press_simulated_loop_converges_within_four_rounds(self):
        # Same parent-inherited bias, but the tip displacement (not the angle)
        # dominates the ceiling excess: tip(scale) = 6.0 + 42.0 * scale px at
        # body height 1000. The secant must read the tip component from the
        # prior round; mixing in the angle would mis-scale the solve entirely.
        def tip_measured(scale):
            return 6.0 + 62.0 * scale
        def angle_measured(scale):
            # The angle stays comfortably above its 1.9deg floor across the
            # whole press range, so floor headroom never blocks convergence.
            return 4.2 + 0.4 * scale
        scale = 1.0
        history = []
        converged_round = None
        for iteration in range(1, 7):
            tip = tip_measured(scale)
            angle = angle_measured(scale)
            modules = [module('tail', 'tail', motion_scale=scale)]
            rows = [floor_row('tail', 'tail', angle, tip, angle >= 1.9 and tip >= 4.83,
                              category='soft', scale=scale)]
            prior = history[-1] if history else None
            scales, actions, unresolved, ceiling = decide_adjustments(
                state(modules, floor_modules=rows), POLICY, 48, 1000, prior=prior)
            if tip <= 34.0 and angle >= 1.9 and tip >= 4.83:
                converged_round = iteration
                break
            history.append({'tail': {'scale': scale, 'angle': angle, 'tip': tip,
                                     'pressed': any(a['kind'] == 'ceiling_press'
                                                    for a in actions.get('tail', []))}})
            scale = scales['tail']
        self.assertIsNotNone(converged_round)
        self.assertLessEqual(converged_round, 4)
        # Never crushed below the 1.08x floor safety cushion: the angle floor
        # (1.9deg) binds first, so the final angle stays above 1.9 * 1.4.
        self.assertGreaterEqual(angle_measured(scale), 1.9 * 1.4 - 1.5e-3)
        self.assertGreaterEqual(tip_measured(scale), 4.83 * 1.4 - 1e-9)

    def test_static_and_follow_modules_are_never_adjusted(self):
        modules = [module('stand', 'lower_body', motionProfile='static', motion='static'),
                   module('weapon', 'weapon', motionProfile='follow', shape='rigid')]
        rows = [floor_row('stand', 'lower_body', 0.1, 0.2, False, category='limbs'),
                floor_row('weapon', 'weapon', 0.2, 1.0, False, category='weapon')]
        scales, actions, unresolved, _ceil = decide_adjustments(
            state(modules, floor_modules=rows), POLICY, 48, 1000)
        self.assertNotIn('floor_raise', [a['kind'] for acts in actions.values() for a in acts])


class CalibrateDriverTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT / '.studio-work', prefix='calibrate-test-')
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        parts = self.root / 'parts'
        parts.mkdir()
        (parts / 'parts.json').write_text(json.dumps(
            {'materialMode': 'canvas_layers', 'canvas': [4096, 4096], 'parts': [],
             'originalSource': str(self.root / 'src.png'), 'originalSourceSHA256': 'x'}))
        self.parts = parts
        self.plan = {'general_rig': True, 'pose_type': 'airborne',
                     'modules': [dict(id='torso', role='torso', motionProfile='breath',
                                      parent=None, pivot=[.5, .5], motion_scale=1.0),
                                 dict(id='weapon', role='weapon', motionProfile='sway',
                                      parent='torso', pivot=[.5, .5], motion_scale=1.0)]}

    def driver(self, outcomes, backing=None, tolerate=False):
        """Run the driver with compile/build/measure patched to scripted outcomes."""
        from src.studio.vision_schema import VisionReviewRequired

        contract_modules = [dict(m, pieces=[{'id': m['id']}], bone=m['id'], motionProfile=m['motionProfile'])
                            for m in self.plan['modules']]
        spec = {'moduleContract': {'generalRig': True, 'modules': contract_modules, 'contacts': []},
                'duration': 8., 'fps': 30, 'character': 'test'}

        calls = {'round': 0}

        def fake_compile(parts_dir, plan, out_dir, **kwargs):
            calls['round'] += 1
            modules = copy.deepcopy(contract_modules)
            scales = {m['id']: m.get('motion_scale', 1.) for m in plan['modules']}
            for row in modules:
                row['motion_scale'] = scales.get(row['id'], 1.)
            compiled = dict(spec)
            compiled['moduleContract'] = dict(spec['moduleContract'], modules=modules)
            return compiled

        def fake_build(parts_dir, spec_arg, rig_dir, **kwargs):
            round_index = calls['round'] - 1
            outcome = outcomes[min(round_index, len(outcomes) - 1)]
            rig_dir.mkdir(parents=True, exist_ok=True)
            (rig_dir / 'test.spine.json').write_text('{}')
            if outcome.get('violation'):
                error = VisionReviewRequired('hardware')
                error.code = 'HARDWARE_WORLD_ROTATION'
                error.details = {'violations': outcome['violation']}
                raise error

        pass_floor = {'status': 'pass', 'modules': [], 'categories': {}, 'issues': [],
                      'body_height_px': 1000}

        def fake_floor(*args, **kwargs):
            return dict(pass_floor)

        def fake_backing(*args, **kwargs):
            return self.parts, backing if backing is not None else {'needs_review': [], 'patches': []}

        with patch('src.pipeline.canvas_layer_rig.compile_canvas_layer_bindings', side_effect=fake_compile), \
             patch('src.pipeline.build_rig.build_rig', side_effect=fake_build), \
             patch('src.pipeline.motion_calibrator.measure_slot_travel', return_value={}), \
             patch('src.pipeline.motion_calibrator.measure_contact_travel', return_value={}), \
             patch('src.pipeline.motion_calibrator.prepare_contour_backing', side_effect=fake_backing), \
             patch('src.pipeline.motion_calibrator.inspect_motion_floor', side_effect=fake_floor), \
             patch('src.pipeline.motion_calibrator.SpineRenderer') as renderer:
            renderer.return_value.sk = None
            renderer.return_value.origin_x = renderer.return_value.origin_y = 0.
            return calibrate_general_plan(self.parts, self.plan, self.root / 'work',
                evidence_root=self.root, character='test', preset='agile_full',
                tolerate_backing_needs_review=tolerate)

    def test_weapon_violation_converges_and_plan_is_copied(self):
        outcomes = [{'violation': [{'module': 'weapon', 'degrees': 2.9, 'time': 1.0}]}, {}]
        calibrated, report = self.driver(outcomes)
        self.assertTrue(report['converged'])
        self.assertEqual(len(report['rounds']), 2)
        weapon = next(m for m in calibrated['modules'] if m['id'] == 'weapon')
        self.assertAlmostEqual(weapon['motion_scale'], round(WEAPON_TARGET_DEG / 2.9, 4), places=4)
        # The caller's plan object is never mutated.
        original = next(m for m in self.plan['modules'] if m['id'] == 'weapon')
        self.assertEqual(original['motion_scale'], 1.0)
        torso = next(m for m in calibrated['modules'] if m['id'] == 'torso')
        self.assertEqual(torso.get('motion_scale', 1.0), 1.0)

    def test_default_calibration_needs_review_blocks_convergence(self):
        # Default contract: backing width over the contour limit blocks
        # convergence on every ordinary general-rig path.
        backing = {'needs_review': [{'rear': 'cape', 'front': 'body_core', 'required_width_px': 57}],
                   'patches': []}
        calibrated, report = self.driver([{}], backing=backing)
        self.assertFalse(report['converged'])
        self.assertNotIn('final_scales', report)

    def test_p4_tolerance_lets_needs_review_converge(self):
        # Explicit P4-batch exemption: only with tolerate_backing_needs_review
        # does the same input converge, with the advisory entries still
        # recorded on the converged round itself.
        backing = {'needs_review': [{'rear': 'cape', 'front': 'body_core', 'required_width_px': 57}],
                   'patches': []}
        calibrated, report = self.driver([{}], backing=backing, tolerate=True)
        self.assertTrue(report['converged'])
        self.assertIn('final_scales', report)
        self.assertEqual(report['rounds'][0]['needs_review'],
                         [{'rear': 'cape', 'front': 'body_core', 'required_width_px': 57}])

    def test_unresolvable_conflict_stops_fail_closed_within_four_rounds(self):
        outcomes = [{'violation': [{'module': 'weapon', 'degrees': 2.9, 'time': 1.0}]}]
        calibrated, report = self.driver(outcomes)
        self.assertFalse(report['converged'])
        self.assertLessEqual(len(report['rounds']), MAX_CALIBRATION_ROUNDS)
        self.assertEqual(len(report['rounds']), MAX_CALIBRATION_ROUNDS)
        self.assertNotIn('final_scales', report)


if __name__ == '__main__':
    unittest.main()
