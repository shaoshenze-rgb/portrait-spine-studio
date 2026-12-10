"""Symlink-proof write helpers shared by the batch tooling.

Three guarantees, implemented once instead of patching every write point:

1. atomic_write_bytes / atomic_write_json: the target must not be a symlink,
   its parent must stay inside the given boundary, and the payload is written
   to an exclusively-created random temporary file in the same directory
   before a single atomic rename. A pre-planted predictable temp name can
   never be followed because mkstemp creates its own file with O_EXCL.
2. make_staging_dir: a fresh, randomly-named private staging directory inside
   a confined parent. Never a fixed name an attacker could pre-plant as a
   dangling symlink.
3. open_lock_file: opens a lock file with O_NOFOLLOW (rejecting symlinks),
   verifies it is a regular file inside the boundary, and yields the open
   file object for flock-style serialization.

Scope: new write points of the P4 batch tooling only. Existing historical
write sites keep their behaviour.
"""
import contextlib
import fcntl
import json
import os
import tempfile
from pathlib import Path

_O_NOFOLLOW = getattr(os, 'O_NOFOLLOW', 0)


def _confined(path, within, *, what='path'):
    within = Path(within).resolve()
    if within.is_symlink():
        raise ValueError('{} boundary must not be a symlink: {}'.format(what, within))
    path = Path(path)
    try:
        resolved_parent = path.parent.resolve()
        resolved_parent.relative_to(within)
    except (OSError, ValueError) as exc:
        raise ValueError('{} escapes its boundary: {}'.format(what, path)) from exc
    return path


def atomic_write_bytes(path, data, *, within):
    """Write bytes atomically: refuse a symlink target, confine inside
    `within`, write to an exclusive random temp file, then rename once."""
    path = _confined(path, within, what='write target')
    if os.path.lexists(path) and path.is_symlink():
        raise ValueError('refusing to write through symlink: {}'.format(path))
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix='.{}.'.format(path.name), suffix='.tmp')
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    return path


def atomic_write_json(path, value, *, within):
    data = (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
    return atomic_write_bytes(path, data, within=within)


def make_staging_dir(parent, *, prefix, within):
    """Create a fresh randomly-named staging directory inside `parent`, which
    must resolve inside `within`. The random name defeats pre-planted dangling
    symlinks by construction."""
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    _confined(parent / 'probe', within, what='staging parent')
    staging = Path(tempfile.mkdtemp(prefix=prefix, dir=str(parent)))
    if staging.is_symlink() or not staging.is_dir():
        raise ValueError('staging directory is not a real directory: {}'.format(staging))
    return staging


def rewrite_absolute_path_prefixes(root, old_root, new_root, *, within):
    """Rewrite absolute paths left behind by an atomic directory publish.

    A directory rename is the only atomic publication primitive, but every
    absolute path already serialized inside the renamed tree still points at
    the pre-rename staging location. This helper performs a byte-preserving
    prefix rewrite of JSON/text payloads inside the published tree: bytes
    outside the exact path strings are unchanged, and every write goes
    through atomic_write_bytes. Both the literal spelling passed by the
    caller and its realpath spelling are rewritten, because different
    pipeline stages may serialize either form on platforms where temporary
    roots contain symlinks (notably /var -> /private/var). It refuses
    symlink files and paths outside `within` rather than silently following
    them.

    Returns a report with scanned/rewritten file counts and any remaining
    occurrences of the old root spellings. Callers should treat remaining
    occurrences as a hard failure: the published artifact must not reference
    vanished staging storage.
    """
    root = Path(root).resolve()
    within = Path(within).resolve()
    if root.is_symlink() or not root.is_dir():
        raise ValueError('publish rewrite root is not a real directory: {}'.format(root))
    root.relative_to(within)

    def spellings(value):
        literal = str(value)
        real = os.path.realpath(literal)
        result = []
        for item in (literal, real):
            if item not in result:
                result.append(item)
        return result

    mappings = []
    for old in spellings(old_root):
        for new in spellings(new_root):
            if old != new and (old, new) not in mappings:
                mappings.append((old, new))
    if not mappings:
        return {'scanned': 0, 'rewritten': 0, 'remaining': 0, 'files': []}

    scanned = 0
    rewritten = 0
    remaining = 0
    files = []
    suffixes = {'.json', '.jsonl', '.txt'}
    for path in sorted(root.rglob('*')):
        if not path.is_file():
            continue
        if path.suffix.lower() not in suffixes:
            continue
        if path.is_symlink():
            raise ValueError('refusing to rewrite through symlink: {}'.format(path))
        scanned += 1
        data = path.read_bytes()
        updated = data
        for old, new in mappings:
            updated = updated.replace(old.encode('utf-8'), new.encode('utf-8'))
        if updated == data:
            continue
        atomic_write_bytes(path, updated, within=within)
        leftover = sum(updated.count(old.encode('utf-8')) for old, _ in mappings)
        remaining += leftover
        rewritten += 1
        files.append(str(path.relative_to(root)))
    return {'scanned': scanned, 'rewritten': rewritten, 'remaining': remaining, 'files': files}


@contextlib.contextmanager
def open_lock_file(path, *, within):
    """Open a lock file without following symlinks and hold it for flock
    serialization. Only regular files inside `within` are accepted."""
    path = _confined(path, within, what='lock file')
    flags = os.O_RDWR | os.O_CREAT | _O_NOFOLLOW
    try:
        fd = os.open(str(path), flags, 0o644)
    except OSError as exc:
        raise ValueError('refusing lock file at {}: {}'.format(path, exc)) from exc
    import stat as stat_module
    if not stat_module.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise ValueError('lock file is not a regular file: {}'.format(path))
    with os.fdopen(fd, 'a+') as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        yield stream
