"""Run the renderer's pixel assertions with real Chromium backends."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
BROWSER_REQUIRED = bool(os.environ.get('CI'))


def find_chrome():
    chrome = os.environ.get('CHROME_BIN') or shutil.which('google-chrome') or shutil.which('chromium')
    mac_chrome = Path('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome')
    return chrome or (str(mac_chrome) if mac_chrome.is_file() else None)


class PlayerBrowserPixelsTests(unittest.TestCase):
    def test_canvas2d_and_webgl2_brightness_preserve_alpha(self):
        chrome = find_chrome()
        if not chrome:
            message = 'Chrome unavailable; set CHROME_BIN to run both browser pixel backends'
            if BROWSER_REQUIRED:
                self.fail(message)
            self.skipTest(message)

        folder = ROOT / '.studio-work'
        folder.mkdir(exist_ok=True)
        fixture = (ROOT / 'tests/player/rgb-pixels.html').as_uri()
        with tempfile.TemporaryDirectory(prefix='browser-pixels-', dir=folder) as directory:
            result = subprocess.run([
                chrome, '--headless', '--no-first-run', '--disable-background-networking',
                '--disable-component-update', '--no-default-browser-check', '--use-gl=angle',
                '--use-angle=swiftshader', '--enable-unsafe-swiftshader', f'--user-data-dir={directory}',
                '--allow-file-access-from-files', '--dump-dom', fixture,
            ], capture_output=True, text=True, timeout=60, env={**os.environ, 'TMPDIR': directory})
        output = next((line.strip() for line in result.stdout.splitlines() if '<output' in line), '')
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        self.assertIn('<output id="result">PASS canvas2d + webgl2 241 frames</output>', output)
        print('Browser pixel check: PASS canvas2d + webgl2, 241 frames each', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-browser', action='store_true',
                        help='Fail if Chrome is unavailable (also enabled by CI)')
    options, remaining = parser.parse_known_args()
    BROWSER_REQUIRED = BROWSER_REQUIRED or options.require_browser
    unittest.main(argv=[__file__, *remaining])
