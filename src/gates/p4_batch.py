"""Trusted eligibility and identity binding for the P4 10-31 pending-review batch.

The batch roster is authoritative here, never inferred from diagnostics or
caller-controlled flags alone: membership is bound to the SHA-256 of each
portrait's normalized foreground artwork in docs/contracts/p4-batch-manifest.json,
so a self-reported character name can never borrow another portrait's batch
rights. Signoff, lock and export paths must never consume the lenient
preview-time policy.
"""
import json
from pathlib import Path

P4_REVIEW_POLICY = 'p4-pending-review'
P4_CHARACTERS = frozenset({
    '10', '11', '12', '13', '14', '15', '16', '17', '18',
    '20', '21', '22', '23', '24', '25', '27', '28', '29', '30', '31',
})
P4_HARD_GATE_KEYS = ('original_rest', 'independent_motion')

MANIFEST_PATH = Path(__file__).resolve().parents[2] / 'docs' / 'contracts' / 'p4-batch-manifest.json'


def is_p4_review_character(character):
    """True only for the exact approved P4 batch ids. `19` and `26` are user-
    approved pilots and deliberately excluded; 01-09 never qualify."""
    return character in P4_CHARACTERS


def load_manifest(path=None):
    data = json.loads(Path(path or MANIFEST_PATH).read_text(encoding='utf-8'))
    if data.get('version') != 1 or not isinstance(data.get('characters'), dict):
        raise ValueError('p4 batch manifest is malformed')
    return data['characters']


def verify_p4_material(character, foreground_sha256, *, path=None):
    """Bind the batch identity to the actual material: the normalized foreground
    SHA-256 of the parts being previewed must match the roster entry for this
    exact character. A registered member id with the wrong artwork, or the right
    artwork under another id, both fail closed."""
    if not is_p4_review_character(character):
        raise ValueError('{} is not an approved P4 batch character'.format(character))
    roster = load_manifest(path)
    entry = roster.get(character)
    if entry is None:
        raise ValueError('P4 batch member {} has no registered foreground SHA-256 in {}; '
                         'register the prepared material before previewing'.format(character, MANIFEST_PATH))
    expected = entry.get('foreground_sha256')
    if type(expected) is not str or len(expected) != 64:
        raise ValueError('P4 batch manifest entry for {} is malformed'.format(character))
    if foreground_sha256 != expected:
        raise ValueError('material foreground SHA-256 {} does not match the registered batch '
                         'identity for {} ({})'.format(foreground_sha256, character, expected))
    return True


def p4_hard_gates_pass(diagnostics):
    """The exact P4 blocking contract: review_gates must exist with precisely the
    two hard-gate keys, each a boolean, each true. Missing keys, extra keys,
    non-boolean values or False all fail closed."""
    gates = diagnostics.get('review_gates')
    if not isinstance(gates, dict) or sorted(gates.keys()) != sorted(P4_HARD_GATE_KEYS):
        return False
    return all(type(gates[key]) is bool and gates[key] for key in P4_HARD_GATE_KEYS)


def p4_cli_exit_code(diagnostics):
    """Shared hard-gate exit logic for both CLIs: P4 previews exit non-zero
    unless the two hard gates verifiably passed."""
    return 0 if p4_hard_gates_pass(diagnostics) else 1
