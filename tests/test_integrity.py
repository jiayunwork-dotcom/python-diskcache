"""Test integrity mode for diskcache.Cache and diskcache.FanoutCache."""

import io
import os
import os.path as op
import shutil
import sqlite3
import threading
import time
import tracemalloc

import pytest

import diskcache as dc
from diskcache import IntegrityError, Timeout

SCOPE = b'user-session'
SECRET = b'0123456789abcdef0123456789abcdef'  # 32 bytes


def rmdir(directory):
    try:
        shutil.rmtree(directory)
    except OSError:
        pass


def make_cache(**kwargs):
    kwargs.setdefault('integrity', (SCOPE, SECRET))
    return dc.Cache(**kwargs)


@pytest.fixture
def cache():
    cache = make_cache()
    yield cache
    cache.close()
    rmdir(cache.directory)


@pytest.fixture
def fanout():
    cache = dc.FanoutCache(shards=4, integrity=(SCOPE, SECRET))
    yield cache
    cache.close()
    rmdir(cache.directory)


# Configuration


def test_integrity_default_none():
    with dc.Cache() as cache:
        assert cache.integrity is None
        cache.set('key', 'value')
        assert cache.get('key') == 'value'
    rmdir(cache.directory)


def test_integrity_exposed(cache):
    assert cache.integrity == (SCOPE, SECRET)


@pytest.mark.parametrize(
    'integrity',
    [
        (b'', SECRET),
        ('scope', SECRET),
        (b'ok', b'tooshort'),
        (b'ok', None),
        (b'ok', 's' * 32),
        (b'ok',),
        b'not-a-pair',
        (b'ok', SECRET, b'extra'),
        42,
    ],
)
def test_integrity_bad_config(integrity):
    with pytest.raises(ValueError):
        dc.Cache(integrity=integrity)


@pytest.mark.parametrize(
    'integrity',
    [(b'', SECRET), (b'ok', b'short'), b'bad', 3],
)
def test_fanout_bad_config(integrity):
    with pytest.raises(ValueError):
        dc.FanoutCache(integrity=integrity)


def test_integrity_custom_disk_rejected():
    class OtherDisk(dc.Disk):
        pass

    with pytest.raises(ValueError):
        dc.Cache(integrity=(SCOPE, SECRET), disk=OtherDisk)
    with pytest.raises(ValueError):
        dc.Cache(integrity=(SCOPE, SECRET), disk=dc.JSONDisk)
    with pytest.raises(ValueError):
        dc.FanoutCache(integrity=(SCOPE, SECRET), disk=dc.JSONDisk)


def test_shard_binding_validation():
    from diskcache.integrity import build_config

    config = build_config((SCOPE, SECRET), (4, 1))
    assert config.shard == (4, 1)
    assert config.params == (SCOPE, SECRET)

    config = build_config((SCOPE, SECRET))
    assert config.shard is None

    bad_shards = [
        (4, 4),
        (4, -1),
        (0, 0),
        (4.0, 1),
        (4,),
        (4, 1, 2),
        'bad',
    ]

    for shard in bad_shards:
        with pytest.raises(ValueError):
            build_config((SCOPE, SECRET), shard)

    with pytest.raises(ValueError):
        build_config(None, (4, 1))


def test_invalid_filename_reference(cache):
    cache.set(b'key', b'x' * 2**16)
    cache.close()
    con = sqlite3.connect(db_path(cache))
    con.execute(
        'UPDATE Cache SET filename = ? WHERE key = ? AND raw = 1',
        ('', b'key'),
    )
    con.commit()
    con.close()
    with pytest.raises(IntegrityError):
        cache.get(b'key')


# Types


def test_integrity_key_type(cache):
    with pytest.raises(TypeError):
        cache.set('str-key', b'value')
    with pytest.raises(TypeError):
        cache.get('str-key')
    with pytest.raises(TypeError):
        'str-key' in cache  # pylint: disable=expression-not-assigned
    cache.set(b'bytes-key', b'value')
    assert cache.get(b'bytes-key') == b'value'


def test_integrity_value_type(cache):
    import io

    for value in ['text', 123, 1.5, None, [1, 2], {'a': 1}, io.BytesIO(b'd')]:
        with pytest.raises(TypeError):
            cache.set(b'key', value)


def test_fanout_key_type(fanout):
    with pytest.raises(TypeError):
        fanout.set('str-key', b'value')
    with pytest.raises(TypeError):
        fanout.get('str-key')
    fanout.set(b'bytes-key', b'value')
    assert fanout.get(b'bytes-key') == b'value'


# Round-trip behavior


def test_set_get_both_paths(cache):
    small = b'hello'
    large = b'world' * 2**10
    cache.set(b'small', small)
    cache.set(b'large', large)
    assert cache.get(b'small') == small
    assert cache.get(b'large') == large
    # Small values live inline, large values live in files.
    assert cache.get(b'large', expire_time=True)[0] == large
    with cache.read(b'large') as reader:
        assert reader.read() == large


def test_no_deserialization(cache):
    import pickle

    payload = pickle.dumps({'secret': 'object'})
    cache.set(b'key', payload)
    assert cache.get(b'key') == payload


def test_get_missing_returns_default(cache):
    assert cache.get(b'absent') is None
    assert cache.get(b'absent', b'default') == b'default'


def test_read_returns_stream(cache):
    value = b'x' * 1000
    cache.set(b'key', value)
    with cache.read(b'key') as reader:
        assert reader.read() == value
    with cache.get(b'key', read=True) as reader:
        assert reader.read() == value


def test_read_missing_key(cache):
    with pytest.raises(KeyError):
        with cache.read(b'absent'):
            pass


def test_expire_relative(cache):
    cache.set(b'key', b'value', expire=0.001)
    time.sleep(0.01)
    assert cache.get(b'key') is None
    assert cache.get(b'key', b'default') == b'default'
    with pytest.raises(KeyError):
        cache.read(b'key')


def test_no_expire(cache):
    cache.set(b'key', b'value', expire=None)
    assert cache.get(b'key', expire_time=True) == (b'value', None)


def test_set_twice(cache):
    cache.set(b'key', b'one')
    cache.set(b'key', b'two')
    assert cache.get(b'key') == b'two'


def test_delete(cache):
    cache.set(b'key', b'value')
    assert cache.delete(b'key')
    assert cache.get(b'key') is None
    assert not cache.delete(b'key')


def test_add(cache):
    assert cache.add(b'key', b'one')
    assert not cache.add(b'key', b'two')
    assert cache.get(b'key') == b'one'
    cache.set(b'key', b'one', expire=0.001)
    time.sleep(0.01)
    assert cache.add(b'key', b'three')
    assert cache.get(b'key') == b'three'


def test_add_verifies_existing(cache):
    cache.set(b'key', b'value')
    tamper_value(cache, b'key', b'evil!')
    with pytest.raises(IntegrityError):
        cache.add(b'key', b'other')


def test_pop_verified(cache):
    cache.set(b'key', b'value')
    assert cache.pop(b'key') == b'value'
    assert cache.get(b'key') is None
    cache.set(b'key', b'value')
    tamper_value(cache, b'key', b'evil!')
    with pytest.raises(IntegrityError):
        cache.pop(b'key')


def test_check_after_tamper(cache):
    cache.set(b'key', b'value')
    tamper_value(cache, b'key', b'evil!')
    # check reports consistency issues but does not verify authentication.
    assert isinstance(cache.check(), list)


# Touch


def test_touch_updates_expiry(cache):
    cache.set(b'key', b'value', expire=1)
    before = cache.get(b'key', expire_time=True)[1]
    assert cache.touch(b'key', expire=100)
    after = cache.get(b'key', expire_time=True)[1]
    assert after > before
    assert cache.get(b'key', expire_time=True)[0] == b'value'


def test_touch_clears_expiry(cache):
    cache.set(b'key', b'value', expire=60)
    assert cache.touch(b'key', expire=None)
    assert cache.get(b'key', expire_time=True)[1] is None


def test_touch_missing(cache):
    assert not cache.touch(b'absent')


def test_touch_expired_returns_false(cache):
    cache.set(b'key', b'value', expire=0.001)
    time.sleep(0.01)
    assert not cache.touch(b'key', expire=100)
    assert cache.get(b'key') is None


def test_touch_verified_only(cache):
    cache.set(b'key', b'value')
    tamper_value(cache, b'key', b'evil')
    with pytest.raises(IntegrityError):
        cache.touch(b'key', expire=100)


# Tampering


def db_path(cache):
    return op.join(cache.directory, 'cache.db')


def tamper_value(cache, key, new_value):
    """Rewrite the inline value column for `key` directly in SQLite."""
    cache.close()
    con = sqlite3.connect(db_path(cache))
    con.execute(
        'UPDATE Cache SET value = ? WHERE key = ? AND raw = 1',
        (new_value, key),
    )
    con.commit()
    con.close()


def tamper_tag(cache, key, new_tag):
    cache.close()
    con = sqlite3.connect(db_path(cache))
    con.execute(
        'UPDATE Cache SET tag = ? WHERE key = ? AND raw = 1',
        (new_tag, key),
    )
    con.commit()
    con.close()


def tamper_expire(cache, key, new_expire):
    cache.close()
    con = sqlite3.connect(db_path(cache))
    con.execute(
        'UPDATE Cache SET expire_time = ? WHERE key = ? AND raw = 1',
        (new_expire, key),
    )
    con.commit()
    con.close()


def drop_tag(cache, key):
    cache.close()
    con = sqlite3.connect(db_path(cache))
    con.execute(
        'UPDATE Cache SET tag = NULL WHERE key = ? AND raw = 1', (key,)
    )
    con.commit()
    con.close()


def test_tamper_inline_value(cache):
    cache.set(b'key', b'value')
    tamper_value(cache, b'key', b'evil!')
    with pytest.raises(IntegrityError):
        cache.get(b'key')
    with pytest.raises(IntegrityError):
        cache.get(b'key', b'default')
    with pytest.raises(IntegrityError):
        cache.read(b'key')
    with pytest.raises(IntegrityError):
        b'key' in cache  # pylint: disable=expression-not-assigned


def test_tamper_tag(cache):
    cache.set(b'key', b'value')
    tamper_tag(cache, b'key', b'X' * 32)
    with pytest.raises(IntegrityError):
        cache.get(b'key')


def test_tamper_expire(cache):
    cache.set(b'key', b'value', expire=30)
    tamper_expire(cache, b'key', time.time() + 3600)
    with pytest.raises(IntegrityError):
        cache.get(b'key')


def test_missing_tag(cache):
    cache.set(b'key', b'value')
    drop_tag(cache, b'key')
    with pytest.raises(IntegrityError):
        cache.get(b'key')


def test_expired_beats_corruption(cache):
    cache.set(b'key', b'value', expire=0.001)
    tamper_value(cache, b'key', b'evil!')
    time.sleep(0.01)
    # The item is expired, so it is treated as a miss, not a failure.
    assert cache.get(b'key', b'default') == b'default'
    assert not cache.touch(b'key')


def test_missing_file(cache):
    value = b'x' * 2**16
    cache.set(b'key', value)
    filename = filename_for(cache, b'key')
    full_path = op.join(cache.directory, filename)
    os.remove(full_path)
    with pytest.raises(IntegrityError):
        cache.get(b'key')
    with pytest.raises(IntegrityError):
        cache.read(b'key')


def filename_for(cache, key):
    cache.close()
    con = sqlite3.connect(db_path(cache))
    row = con.execute(
        'SELECT filename FROM Cache WHERE key = ? AND raw = 1', (key,)
    ).fetchone()
    con.close()
    return row[0]


def test_file_content_changed(cache):
    value = b'x' * 2**16
    cache.set(b'key', value)
    filename = filename_for(cache, b'key')
    full_path = op.join(cache.directory, filename)
    with open(full_path, 'wb') as writer:
        writer.write(b'y' * len(value))
    with pytest.raises(IntegrityError):
        cache.get(b'key')
    with pytest.raises(IntegrityError):
        cache.read(b'key')


def test_path_outside_directory(cache):
    cache.set(b'key', b'x' * 2**16)
    cache.close()
    con = sqlite3.connect(db_path(cache))
    con.execute(
        'UPDATE Cache SET filename = ? WHERE key = ? AND raw = 1',
        ('../outside.val', b'key'),
    )
    con.commit()
    con.close()
    os.makedirs(op.join(cache.directory, '..'), exist_ok=True)
    with pytest.raises(IntegrityError):
        cache.get(b'key')


def test_absolute_path_outside(cache):
    cache.set(b'key', b'x' * 2**16)
    cache.close()
    target = op.join(cache.directory, '..', 'absolute-target.val')
    con = sqlite3.connect(db_path(cache))
    con.execute(
        'UPDATE Cache SET filename = ? WHERE key = ? AND raw = 1',
        (target, b'key'),
    )
    con.commit()
    con.close()
    with pytest.raises(IntegrityError):
        cache.get(b'key')


# Scope binding and record replay


def test_scope_binding():
    directory = None
    cache = make_cache()
    directory = cache.directory
    cache.set(b'key', b'value')
    cache.close()

    other = make_cache(directory=directory)  # same scope
    assert other.get(b'key') == b'value'
    other.close()

    wrong_scope = dc.Cache(
        directory,
        integrity=(b'other-scope', SECRET),
    )
    with pytest.raises(IntegrityError):
        wrong_scope.get(b'key')
    wrong_scope.close()

    wrong_secret = dc.Cache(
        directory,
        integrity=(SCOPE, b'Z' * 32),
    )
    with pytest.raises(IntegrityError):
        wrong_secret.get(b'key')
    wrong_secret.close()

    rmdir(directory)


def test_replay_whole_record():
    cache = make_cache()
    cache.set(b'key', b'value', expire=None)
    cache.close()

    con = sqlite3.connect(db_path(cache))
    snapshot = con.execute(
        'SELECT raw, store_time, expire_time, access_time, access_count,'
        ' tag, size, mode, filename, value FROM Cache WHERE key = ?',
        (b'key',),
    ).fetchone()
    con.close()

    cache.set(b'key', b'other', expire=0.001)
    cache.close()
    con = sqlite3.connect(db_path(cache))
    con.execute('DELETE FROM Cache')
    con.execute(
        'INSERT INTO Cache('
        ' key, raw, store_time, expire_time, access_time, access_count,'
        ' tag, size, mode, filename, value'
        ') VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
        (b'key',) + snapshot,
    )
    con.commit()
    con.close()

    # A previously valid record for the same scope/key can be restored.
    assert cache.get(b'key') == b'value'


# FanoutCache


def test_fanout_roundtrip(fanout):
    for count in range(50):
        key = ('key-%d' % count).encode('ascii')
        value = ('value-%d' % count).encode('ascii')
        fanout.set(key, value)
    for count in range(50):
        key = ('key-%d' % count).encode('ascii')
        value = ('value-%d' % count).encode('ascii')
        assert fanout.get(key) == value


def test_fanout_tamper(fanout):
    fanout.set(b'key', b'value')
    index = fanout._hash(b'key') % fanout._count
    shard = fanout._shards[index]
    tamper_value(shard, b'key', b'evil!')
    with pytest.raises(IntegrityError):
        fanout.get(b'key')


def test_fanout_shard_bound():
    fanout = dc.FanoutCache(shards=4, integrity=(SCOPE, SECRET))
    directory = fanout.directory
    fanout.set(b'key', b'value')
    index = fanout._hash(b'key') % 4
    fanout.close()

    # Same routing and scope: readable.
    other = dc.FanoutCache(directory, shards=4, integrity=(SCOPE, SECRET))
    assert other.get(b'key') == b'value'
    other.close()

    # The physically correct shard cannot be read as a plain Cache because
    # the shard count/index binding is missing.
    shard = dc.Cache(
        op.join(directory, '%03d' % index), integrity=(SCOPE, SECRET)
    )
    with pytest.raises(IntegrityError):
        shard.get(b'key')
    shard.close()

    # A shard written by a different fanout width fails authentication when
    # read by a Cache whose binding uses that other width.
    mixed = op.join(directory, '%03d' % index)
    bound = dc.Cache(mixed, integrity=(SCOPE, SECRET), _shard=(8, index))
    with pytest.raises(IntegrityError):
        bound.get(b'key')
    bound.close()

    rmdir(directory)


def test_fanout_unsupported(fanout):
    with pytest.raises(NotImplementedError):
        iter(fanout)
    with pytest.raises(NotImplementedError):
        reversed(fanout)
    with pytest.raises(NotImplementedError):
        fanout.incr(b'key')
    with pytest.raises(NotImplementedError):
        fanout.cache('named')
    with pytest.raises(NotImplementedError):
        fanout.deque('named')
    with pytest.raises(NotImplementedError):
        fanout.index('named')


def test_fanout_pickling_rejected(cache):
    import pickle

    with pytest.raises(TypeError):
        pickle.dumps(cache)


# Reader memory bound


def test_read_memory_bounded():
    cache = make_cache(disk_min_file_size=2**15)
    size = 64 * 2**20
    cache.set(b'big', b'A' * size)

    tracemalloc.start()
    reader = cache.read(b'big')
    total = 0
    while True:
        chunk = reader.read(2**16)
        if not chunk:
            break
        total += len(chunk)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    reader.close()

    assert total == size
    assert peak < 8 * 2**20

    cache.close()
    rmdir(cache.directory)


def test_reader_binds_opened_version(cache):
    value = b'x' * 2**16
    cache.set(b'key', value)
    reader = cache.read(b'key')

    # Replacing the value does not affect an already opened reader.
    cache.set(b'key', b'y' * 2**16)
    assert reader.read() == value
    reader.close()


def test_reader_detects_change(cache):
    value = b'x' * 2**16
    cache.set(b'key', value)
    reader = cache.read(b'key')
    filename = filename_for(cache, b'key')
    full_path = op.join(cache.directory, filename)

    # Change the file content out from under the reader; reading to end
    # verifies the bytes and raises.
    with open(full_path, 'wb') as writer:
        writer.write(b'y' * len(value))
    with pytest.raises(IntegrityError):
        reader.read()
    reader.close()


def test_reader_seek_tell(cache):
    value = b'0123456789' * 5000
    cache.set(b'key', value)
    with cache.read(b'key') as reader:
        assert reader.tell() == 0
        assert reader.readable() and reader.seekable()
        assert reader.read(10) == value[:10]
        assert reader.tell() == 10
        assert reader.seek(0) == 0
        assert reader.read() == value
        assert reader.seek(-10, 2) == len(value) - 10
        assert reader.read() == value[-10:]
        with pytest.raises(ValueError):
            reader.seek(-1, 0)
        with pytest.raises(ValueError):
            reader.seek(0, 3)


def test_reader_readinto(cache):
    import io

    value = b'x' * 2**16
    cache.set(b'key', value)
    with io.BufferedReader(cache.read(b'key')) as reader:
        assert reader.read() == value


def test_reader_partial_large(cache):
    value = b'z' * (2**20)
    cache.set(b'key', value)
    with cache.read(b'key') as reader:
        assert reader.read(1000) == value[:1000]


def test_reader_edge_cases(cache):
    value = b'abcdef' * (2**14)  # File-backed (default 32 KiB threshold).
    cache.set(b'key', value)
    with cache.read(b'key') as reader:
        assert reader.read(None) == value
        assert reader.read() == b''  # Already at end and verified.
        assert reader.read(0) == b''
        reader.seek(2)
        reader.seek(3, 1)
        assert reader.read() == value[5:]
        # Seeking past the end is clamped to the actual size.
        assert reader.seek(len(value) + 100) == len(value)
        assert reader.read() == b''
        reader.seek(0)
        assert reader.read() == value
    reader.close()
    reader.close()  # Closing twice is harmless.


# Transactional value-file lifecycle
#
# A file-backed value is first written to the staging directory and only
# moved into place when the surrounding transaction commits.  The tests in
# this section pin down which files survive a commit, a rollback, a nested
# transaction and an overlapping repair check.

LARGE = b'value' * 8000  # Above the default 32 KiB inline threshold.


def value_files(cache):
    """Return relative paths of every committed value file."""
    result = []
    for root, _dirs, files in os.walk(cache.directory):
        for name in files:
            if name.endswith('.val'):
                result.append(op.relpath(op.join(root, name), cache.directory))
    return sorted(result)


def staging_files(cache):
    """Return relative paths of files waiting in the staging area."""
    incoming = op.join(cache.directory, 'incoming')
    result = []
    for root, _dirs, files in os.walk(incoming):
        for name in files:
            result.append(op.relpath(op.join(root, name), cache.directory))
    return sorted(result)


def test_standalone_set_rolls_back_orphan_on_failure(cache):
    # A standalone set whose transaction body fails leaves no orphan behind
    # and the previous committed version stays readable.
    cache.set(b'key', b'first' * 8000)
    before = value_files(cache)

    with pytest.raises(RuntimeError):
        with cache.transact():
            cache.set(b'key', LARGE)
            raise RuntimeError('aborted')

    assert cache.get(b'key') == b'first' * 8000
    assert value_files(cache) == before
    assert staging_files(cache) == []


def test_rollback_restores_previous_value_and_file(cache):
    cache.set(b'key', b'first' * 8000, expire=60)
    before_expire = cache.get(b'key', expire_time=True)[1]
    before = value_files(cache)

    with pytest.raises(RuntimeError):
        with cache.transact():
            cache.set(b'key', b'second' * 8000)
            # The writing thread observes its own uncommitted change.
            assert cache.get(b'key') == b'second' * 8000
            raise RuntimeError('aborted')

    # The original committed value and its expiration time are restored.
    value, expire_time = cache.get(b'key', expire_time=True)
    assert value == b'first' * 8000
    assert expire_time == before_expire
    assert value_files(cache) == before
    assert staging_files(cache) == []


def test_rollback_survives_reopen(cache):
    directory = cache.directory
    cache.set(b'key', b'first' * 8000)

    with pytest.raises(RuntimeError):
        with cache.transact():
            cache.set(b'key', b'second' * 8000)
            raise RuntimeError('aborted')

    cache.close()
    reopened = dc.Cache(directory, integrity=(SCOPE, SECRET))
    try:
        assert reopened.get(b'key') == b'first' * 8000
        assert staging_files(reopened) == []
    finally:
        reopened.close()


def test_commit_keeps_only_final_version(cache):
    cache.set(b'key', b'first' * 8000)

    with cache.transact():
        cache.set(b'key', b'middle' * 8000)
        cache.set(b'key', b'final' * 8000)

    assert cache.get(b'key') == b'final' * 8000
    # Two intermediate versions were produced but only the final file stays.
    assert len(value_files(cache)) == 1
    assert staging_files(cache) == []


def test_delete_commit_and_rollback(cache):
    cache.set(b'key', b'value' * 8000)
    keep = value_files(cache)

    with cache.transact():
        assert cache.delete(b'key')
        assert cache.get(b'key') is None
    # The committed delete makes the key miss and removes its file.
    assert cache.get(b'key') is None
    assert value_files(cache) == []

    cache.set(b'key', b'again' * 8000)
    keep = value_files(cache)

    with pytest.raises(RuntimeError):
        with cache.transact():
            cache.delete(b'key')
            raise RuntimeError('aborted')

    # A rolled-back delete keeps the value file and the key stays readable.
    assert cache.get(b'key') == b'again' * 8000
    assert value_files(cache) == keep


def test_nested_transaction_joins_outer(cache):
    cache.set(b'key', b'first' * 8000)
    before = value_files(cache)

    # Inner transact() joins the outer transaction; only the outer block can
    # commit or roll back.
    with pytest.raises(RuntimeError):
        with cache.transact():
            with cache.transact():
                cache.set(b'key', b'inner' * 8000)
                assert cache.get(b'key') == b'inner' * 8000
            # Leaving the inner block must not commit or move files.
            assert staging_files(cache)
            assert cache.get(b'key') == b'inner' * 8000
            raise RuntimeError('aborted')

    assert cache.get(b'key') == b'first' * 8000
    assert value_files(cache) == before
    assert staging_files(cache) == []

    with cache.transact():
        with cache.transact():
            cache.set(b'key', b'committed' * 8000)
    assert cache.get(b'key') == b'committed' * 8000
    assert len(value_files(cache)) == 1


def test_add_false_collects_orphan_file(cache):
    cache.set(b'key', b'present' * 8000)
    before = value_files(cache)

    assert cache.add(b'key', b'duplicate' * 8000) is False
    assert cache.get(b'key') == b'present' * 8000
    assert value_files(cache) == before
    assert staging_files(cache) == []

    # The same rule holds when the losing add runs inside a transaction.
    with cache.transact():
        assert cache.add(b'key', b'duplicate' * 8000) is False
    assert value_files(cache) == before
    assert staging_files(cache) == []


def test_failed_read_stream_propagates_and_cleans_up(cache):
    class FailingReader(io.RawIOBase):
        def readable(self):
            return True

        def read(self, size=-1):
            raise ValueError('stream failure')

    with pytest.raises(ValueError, match='stream failure'):
        cache.set(b'key', FailingReader(), read=True)

    assert cache.get(b'key') is None
    assert staging_files(cache) == []
    assert value_files(cache) == []


def test_standalone_set_failure_keeps_previous(cache, monkeypatch):
    cache.set(b'key', b'first' * 8000)
    before = value_files(cache)

    # Simulate another client holding the writer lock: BEGIN IMMEDIATE fails
    # with "database is locked".  Wrapping the connection keeps the test
    # independent of host-level SQLite lock enforcement while exercising the
    # real transaction cleanup path.
    real_con = cache._con

    class LockedConnection:
        def execute(self, statement, *args, **kwargs):
            if str(statement).strip().upper().startswith('BEGIN'):
                raise sqlite3.OperationalError('database is locked')
            return real_con.execute(statement, *args, **kwargs)

        def close(self):
            return real_con.close()

    monkeypatch.setattr(cache._local, 'con', LockedConnection())

    with pytest.raises(Timeout):
        cache.set(b'key', LARGE, retry=False)

    assert cache.get(b'key') == b'first' * 8000
    assert value_files(cache) == before
    assert staging_files(cache) == []


def test_check_fix_removes_orphan_value_file(cache):
    cache.set(b'key', LARGE)
    orphan = op.join(cache.directory, 'ab', 'cd', 'orphan.val')
    os.makedirs(op.dirname(orphan), exist_ok=True)
    with open(orphan, 'wb') as writer:
        writer.write(b'orphan')

    caught = cache.check(fix=True)

    assert not op.exists(orphan)
    assert any('unknown file' in str(item.message) for item in caught)
    assert cache.get(b'key') == LARGE


def test_check_skips_staging_inside_open_transaction(cache):
    cache.set(b'existing', LARGE)

    with cache.transact():
        cache.set(b'pending', LARGE)
        staged = staging_files(cache)
        assert staged

        caught = cache.check(fix=True)

        # The in-flight staging file is neither reported nor removed.
        assert all('incoming' not in str(item.message) for item in caught)
        for name in staged:
            assert op.exists(op.join(cache.directory, name))

    assert cache.get(b'pending') == LARGE
    assert staging_files(cache) == []


def test_concurrent_check_blocks_and_preserves_staging(cache):
    directory = cache.directory
    cache.set(b'key', LARGE)
    checker = dc.Cache(directory, timeout=0.1, integrity=(SCOPE, SECRET))

    barrier = threading.Event()
    proceed = threading.Event()

    def writer():
        with cache.transact():
            cache.set(b'big', LARGE)
            barrier.set()
            proceed.wait(10)

    thread = threading.Thread(target=writer)
    thread.start()
    try:
        assert barrier.wait(10)
        staged = staging_files(cache)
        assert staged

        # The repair check either cannot acquire the writer lock (raising
        # Timeout) or runs while the file is still staged.  In both cases the
        # in-flight bytes must survive and must never be reported as orphans.
        try:
            warns = checker.check(fix=True, retry=False)
        except Timeout:
            warns = []

        assert all('incoming' not in str(item.message) for item in warns)
        for name in staged:
            assert op.exists(op.join(directory, name))
    finally:
        proceed.set()
        thread.join()
        checker.close()

    assert cache.get(b'big') == LARGE
    assert staging_files(cache) == []


def test_concurrent_reader_sees_committed_version(cache):
    directory = cache.directory
    cache.set(b'key', b'old' * 8000, expire=60)
    reader = dc.Cache(directory, timeout=5, integrity=(SCOPE, SECRET))

    barrier = threading.Event()
    proceed = threading.Event()
    seen = {}

    def writer():
        with cache.transact():
            cache.set(b'key', b'new' * 8000)
            barrier.set()
            proceed.wait(10)

    thread = threading.Thread(target=writer)
    thread.start()
    try:
        assert barrier.wait(10)
        # Until the writer commits, another instance reads the old value.
        value, expire_time = reader.get(b'key', expire_time=True)
        seen['value'] = value
        assert value == b'old' * 8000
        assert expire_time is not None
    finally:
        proceed.set()
        thread.join()
        reader.close()

    assert seen['value'] == b'old' * 8000
    # After the commit the new version becomes visible.
    assert cache.get(b'key') == b'new' * 8000


def test_fanout_check_timeout_touches_no_shard(fanout, monkeypatch):
    directory = fanout.directory
    for count in range(20):
        fanout.set(('key-%d' % count).encode(), LARGE)

    # Record every value file that exists before the check.  The check must
    # not remove any of them when a shard lock cannot be acquired.
    before = []
    for root, _dirs, files in os.walk(directory):
        before.extend(
            op.join(root, name) for name in files if name.endswith('.val')
        )

    other = dc.FanoutCache(
        directory, shards=4, timeout=0.05, integrity=(SCOPE, SECRET)
    )

    # Plant an orphan in a shard whose lock is acquired before the failing
    # one.  If any shard ran its fix before every lock was held, this file
    # would be removed.
    early_shard = other._shards[0]
    canary = op.join(early_shard.directory, 'zz', 'zz', 'canary.val')
    os.makedirs(op.dirname(canary), exist_ok=True)
    with open(canary, 'wb') as writer:
        writer.write(b'canary')

    # Make one shard's writer lock fail deterministically, independent of
    # host-level SQLite lock enforcement.
    failing = other._shards[1]
    real_con = failing._con

    class LockedConnection:
        def execute(self, statement, *args, **kwargs):
            if str(statement).strip().upper().startswith('BEGIN'):
                raise sqlite3.OperationalError('database is locked')
            return real_con.execute(statement, *args, **kwargs)

        def close(self):
            return real_con.close()

    monkeypatch.setattr(failing._local, 'con', LockedConnection())

    try:
        with pytest.raises(Timeout):
            other.check(fix=True, retry=False)
    finally:
        other.close()

    # No shard performed any cleanup before all locks were acquired.
    for full_path in before:
        assert op.exists(full_path)
    assert op.exists(canary)


def test_fanout_check_fix_cleans_orphan(fanout):
    fanout.set(b'key', LARGE)
    shard = fanout._shards[fanout._hash(b'key') % fanout._count]
    orphan = op.join(shard.directory, 'ab', 'cd', 'orphan.val')
    os.makedirs(op.dirname(orphan), exist_ok=True)
    with open(orphan, 'wb') as writer:
        writer.write(b'orphan')

    caught = fanout.check(fix=True, retry=True)

    assert not op.exists(orphan)
    assert any('unknown file' in str(item.message) for item in caught)
    assert fanout.get(b'key') == LARGE


def test_fanout_transaction_rollback_restores_files(fanout):
    fanout.set(b'key', b'first' * 8000)
    directory = fanout.directory

    def committed_val_files():
        result = []
        for root, _dirs, files in os.walk(directory):
            result.extend(
                op.relpath(op.join(root, name), directory)
                for name in files
                if name.endswith('.val')
            )
        return sorted(result)

    before = committed_val_files()

    with pytest.raises(RuntimeError):
        with fanout.transact():
            fanout.set(b'key', b'second' * 8000)
            assert fanout.get(b'key') == b'second' * 8000
            raise RuntimeError('aborted')

    assert fanout.get(b'key') == b'first' * 8000
    assert committed_val_files() == before
