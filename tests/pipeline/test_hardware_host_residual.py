"""Hardware rigid-body gate: host-attached pieces are measured by residual
rotation and travel against their host, not absolute world motion; body parts
at grip endpoints keep their normal body budget."""
import copy
import unittest

from src.pipeline.build_rig import _hardware_modules, hardware_world_violations


def rig(bones, idle):
    return {'bones': bones, 'slots': [], 'skins': [{'name': 'default', 'attachments': {}}],
            'animations': {'idle': {'bones': idle}}}


def rotate_keys(*pairs):
    return [{'time': t, 'value': v} for t, v in pairs]


def contract(modules, contacts):
    return {'generalRig': True, 'modules': modules, 'contacts': contacts}


WEAPON = dict(id='blade', bone='blade', role='weapon', shape='rigid', motionProfile='sway',
              partClass='hardware', parent='arm')
ARM = dict(id='arm', bone='arm', role='arm', shape='rigid', motionProfile='sway',
           partClass='regular', parent=None)
TORSO = dict(id='torso', bone='torso', role='torso', shape='rigid', motionProfile='breath',
             partClass='regular', parent=None)
ARMOR = dict(id='waist', bone='waist', role='armor', shape='rigid', motionProfile='follow',
             partClass='hardware', parent='torso')


def grip(a, b):
    return {'type': 'grip', 'a': {'module': a}, 'b': {'module': b}}


def attachment(a, b):
    return {'type': 'attachment', 'a': {'module': a}, 'b': {'module': b}}


class HardwareGroupingTests(unittest.TestCase):
    def test_grip_endpoints_stay_out_of_the_hardware_group(self):
        spec = contract([ARM, WEAPON], [grip('arm', 'blade')])
        measured = _hardware_modules(spec)
        self.assertEqual(sorted(measured), ['blade'])
        # A hardware endpoint is still measured — but the arm never is.
        spec_hw = contract([dict(ARM, partClass='hardware'), WEAPON], [grip('arm', 'blade')])
        self.assertIn('blade', _hardware_modules(spec_hw))

    def test_attachment_endpoints_stay_out(self):
        spec = contract([TORSO, ARMOR], [attachment('torso', 'waist')])
        self.assertEqual(sorted(_hardware_modules(spec)), ['waist'])

    def test_role_fallback_for_contracts_without_part_class(self):
        legacy_armor = {key: value for key, value in ARMOR.items() if key != 'partClass'}
        legacy_torso = {key: value for key, value in TORSO.items() if key != 'partClass'}
        spec = contract([legacy_torso, legacy_armor], [attachment('torso', 'waist')])
        self.assertEqual(sorted(_hardware_modules(spec)), ['waist'])
        # Props are free-floating props, not strapped rigid hardware.
        prop = dict(id='book', bone='book', role='prop', shape='rigid', motionProfile='sway')
        spec_prop = contract([legacy_torso, prop], [])
        self.assertEqual(_hardware_modules(spec_prop), {})


class HardwareResidualAngleTests(unittest.TestCase):
    def test_carried_weapon_passes_when_host_swings(self):
        """Arm swings 6 deg; blade follows exactly (rigid child). Residual is
        zero, so nothing violates even though the world angle is 6 deg."""
        bones = [{'name': 'arm'}, {'name': 'blade', 'parent': 'arm', 'x': 40}]
        skel = rig(bones, {
            'arm': {'rotate': rotate_keys((0., 0.), (4., 6.))},
            'blade': {},
        })
        spec = contract([ARM, WEAPON], [grip('arm', 'blade')])
        self.assertFalse(hardware_world_violations(skel, spec, 8., 30))

    def test_independent_weapon_rotation_fails(self):
        bones = [{'name': 'arm'}, {'name': 'blade', 'parent': 'arm', 'x': 40}]
        skel = rig(bones, {
            'arm': {'rotate': rotate_keys((0., 0.), (4., 6.))},
            # The blade counter-rotates more than the host: residual rotation.
            'blade': {'rotate': rotate_keys((0., 0.), (4., -3.5))},
        })
        spec = contract([ARM, WEAPON], [grip('arm', 'blade')])
        violations = hardware_world_violations(skel, spec, 8., 30)
        self.assertTrue(any(issue.get('module') == 'blade' and 'degrees' in issue for issue in violations))

    def test_armor_riding_torso_passes_but_slipping_fails(self):
        bones = [{'name': 'torso'}, {'name': 'waist', 'parent': 'torso', 'x': 10, 'y': 30}]
        carried = rig(bones, {
            'torso': {'rotate': rotate_keys((0., 0.), (4., 4.))},
            'waist': {},
        })
        spec = contract([TORSO, ARMOR], [attachment('torso', 'waist')])
        self.assertFalse(hardware_world_violations(carried, spec, 8., 30))
        slipping = copy.deepcopy(carried)
        slipping['animations']['idle']['bones']['waist'] = {
            'rotate': rotate_keys((0., 0.), (4., 3.0))}
        violations = hardware_world_violations(slipping, spec, 8., 30)
        self.assertTrue(any(issue.get('module') == 'waist' and 'degrees' in issue for issue in violations))

    def test_unattached_hardware_keeps_absolute_measurement(self):
        bones = [{'name': 'device'}]
        skel = rig(bones, {'device': {'rotate': rotate_keys((0., 0.), (4., 3.))}})
        spec = contract([dict(ARMOR, id='device', bone='device', parent=None)], [])
        violations = hardware_world_violations(skel, spec, 8., 30)
        self.assertTrue(any('degrees' in issue for issue in violations))


class HardwareResidualTravelTests(unittest.TestCase):
    def test_carried_travel_cancels_in_host_frame(self):
        """Torso translates far; the armor follows rigidly. World travel is
        large but host-frame residual travel is zero."""
        bones = [{'name': 'torso'}, {'name': 'waist', 'parent': 'torso', 'x': 10, 'y': 30}]
        skel = rig(bones, {
            'torso': {'translate': [{'time': 0., 'x': 0., 'y': 0.}, {'time': 4., 'x': 30., 'y': 0.}]},
            'waist': {},
        })
        spec = contract([TORSO, ARMOR], [attachment('torso', 'waist')])
        contours = {'waist-hull': {'module': 'waist', 'bone': 'waist', 'world': [[10., 30.]]}}
        violations = hardware_world_violations(skel, spec, 8., 30, contours)
        self.assertFalse([i for i in violations if 'pixels' in i], violations)

    def test_independent_travel_fails(self):
        bones = [{'name': 'torso'}, {'name': 'waist', 'parent': 'torso', 'x': 10, 'y': 30}]
        skel = rig(bones, {
            'torso': {},
            'waist': {'translate': [{'time': 0., 'x': 0., 'y': 0.}, {'time': 4., 'x': 12., 'y': 0.}]},
        })
        spec = contract([TORSO, ARMOR], [attachment('torso', 'waist')])
        contours = {'waist-hull': {'module': 'waist', 'bone': 'waist', 'world': [[10., 30.]]}}
        violations = hardware_world_violations(skel, spec, 8., 30, contours)
        self.assertTrue(any('pixels' in issue for issue in violations))

    def test_non_hardware_contours_are_ignored(self):
        """Legacy recordings wrote hulls for grip-endpoint body parts. Those
        contours never face the rigid travel cap."""
        bones = [{'name': 'torso'}, {'name': 'arm', 'parent': 'torso', 'x': 10, 'y': 30}]
        skel = rig(bones, {
            'torso': {'translate': [{'time': 0., 'x': 0., 'y': 0.}, {'time': 4., 'x': 40., 'y': 0.}]},
            'arm': {},
        })
        spec = contract([TORSO, ARM], [attachment('torso', 'arm')])
        contours = {'arm-hull': {'module': 'arm', 'bone': 'arm', 'world': [[10., 30.]]}}
        self.assertFalse(hardware_world_violations(skel, spec, 8., 30, contours))


if __name__ == '__main__':
    unittest.main()
