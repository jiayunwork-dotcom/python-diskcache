"""Test the directory-wide payload quota (max_payload_bytes)."""

import io
import os
import os.path as op
import shutil
import sqlite3
import subprocess as sp
import sys
import tempfile
import textwrap
import threading
import time

import pytest

import diskcache as dc
from diskcache.quota import (
    QUOTA_DBNAME,
    QuotaManager,
    validate_limit,
)

SCOPE = b'user-session'
SECRET = b'0123456789abcdef0123456789abcdef'  # 32 bytes


def rmdir(directory):
    shutil.rmtree(directory, ignore_errors=True)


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
def quota_cache(tmp_path):
    cache = make_cache(
        directory=str(tmp_path), max_payload_bytes=1000
    )
    yield cache
    cache.close()


@pytest.fixture
def fanout(tmp_path):
    cache = dc.FanoutCache(
        directory=str(tmp_path),
        shards=4,
        integrity=(SCOPE, SECRET),
        max_payload_bytes=1000,
    )
    yield cache
    cache.close()


def count_value_files(directory):
    total = 0
    for _, _, files in os.walk(directory):
        total += sum(1 for name in files if name.endswith('.val'))
    return total


# Configuration -------------------------------------------------------------


@pytest.mark.parametrize('value', [0, -1, -100, True, False, 1.0, '100'])
def test_bad_limit_raises(value):
    directory = tempfile.mkdtemp()
    with pytest.raises(ValueError):
        dc.Cache(
            directory,
            integrity=(SCOPE, SECRET),
            max_payload_bytes=value,
        )
    with pytest.raises(ValueError):
        dc.FanoutCache(
            directory,
            integrity=(SCOPE, SECRET),
            max_payload_bytes=value,
        )
    rmdir(directory)


def test_validate_limit_helper():
    validate_limit(1)
    validate_limit(2**40)
    for value in (0, -1, True, False, 1.5):
        with pytest.raises(ValueError):
            validate_limit(value)


def test_quota_requires_integrity(tmp_path):
    with pytest.raises(ValueError):
        dc.Cache(directory=str(tmp_path), max_payload_bytes=100)
    with pytest.raises(ValueError):
        dc.FanoutCache(directory=str(tmp_path), max_payload_bytes=100)


def test_disabled_directory_usage_raises(cache):
    assert cache.max_payload_bytes is None
    with pytest.raises(ValueError):
        cache.usage_bytes()


def test_disabled_fanout_usage_raises(tmp_path):
    fanout = dc.FanoutCache(directory=str(tmp_path), shards=2)
    try:
        assert fanout.max_payload_bytes is None
        with pytest.raises(ValueError):
            fanout.usage_bytes()
    finally:
        fanout.close()


def test_enable_bills_existing_entries(tmp_path):
    directory = str(tmp_path)
    cache = make_cache(directory=directory)
    cache.set(b'a', b'x' * 10)
    cache.set(b'b', b'y' * 20)
    cache.close()

    cache = dc.Cache(
        directory,
        integrity=(SCOPE, SECRET),
        max_payload_bytes=100,
    )
    assert cache.usage_bytes() == 30
    assert cache.max_payload_bytes == 100
    assert op.exists(op.join(directory, QUOTA_DBNAME))
    cache.close()


def test_enable_over_limit_raises_and_stays_disabled(tmp_path):
    directory = str(tmp_path)
    cache = make_cache(directory=directory)
    cache.set(b'a', b'x' * 50)
    cache.close()

    with pytest.raises(dc.QuotaExceeded):
        dc.Cache(
            directory,
            integrity=(SCOPE, SECRET),
            max_payload_bytes=10,
        )

    # No quota database was created and the directory remains unenabled.
    assert not op.exists(op.join(directory, QUOTA_DBNAME))
    cache = make_cache(directory=directory)
    with pytest.raises(ValueError):
        cache.usage_bytes()
    assert cache.get(b'a') == b'x' * 50
    cache.close()


def test_fanout_enable_bills_all_shards(tmp_path):
    directory = str(tmp_path)
    fanout = dc.FanoutCache(
        directory=directory, shards=4, integrity=(SCOPE, SECRET)
    )
    for num in range(20):
        fanout.set(b'k%d' % num, b'v' * 10)
    fanout.close()

    fanout = dc.FanoutCache(
        directory,
        shards=4,
        integrity=(SCOPE, SECRET),
        max_payload_bytes=1000,
    )
    assert fanout.usage_bytes() == 200
    fanout.close()


def test_fanout_enable_over_limit_stays_disabled(tmp_path):
    directory = str(tmp_path)
    fanout = dc.FanoutCache(
        directory=directory, shards=2, integrity=(SCOPE, SECRET)
    )
    fanout.set(b'k', b'v' * 50)
    fanout.close()

    with pytest.raises(dc.QuotaExceeded):
        dc.FanoutCache(
            directory,
            shards=2,
            integrity=(SCOPE, SECRET),
            max_payload_bytes=10,
        )
    assert not op.exists(op.join(directory, QUOTA_DBNAME))

    fanout = dc.FanoutCache(
        directory=directory, shards=2, integrity=(SCOPE, SECRET)
    )
    with pytest.raises(ValueError):
        fanout.usage_bytes()
    fanout.close()


# Re-opening configuration --------------------------------------------------


def test_reopen_same_config(tmp_path):
    directory = str(tmp_path)
    cache = dc.Cache(
        directory,
        integrity=(SCOPE, SECRET),
        max_payload_bytes=100,
    )
    cache.set(b'a', b'x' * 40)
    cache.close()

    cache = dc.Cache(
        directory,
        integrity=(SCOPE, SECRET),
        max_payload_bytes=100,
    )
    assert cache.usage_bytes() == 40
    cache.close()


@pytest.mark.parametrize(
    'kwargs',
    [
        {},
        {'max_payload_bytes': 99},
        {'integrity': (b'other-scope', SECRET)},
    ],
)
def test_cache_reopen_mismatch_raises(tmp_path, kwargs):
    directory = str(tmp_path)
    cache = dc.Cache(
        directory,
        integrity=(SCOPE, SECRET),
        max_payload_bytes=100,
    )
    cache.close()
    with pytest.raises(ValueError):
        dc.Cache(directory, **kwargs)


def test_fanout_reopen_mismatch_raises(tmp_path):
    directory = str(tmp_path)
    fanout = dc.FanoutCache(
        directory,
        shards=4,
        integrity=(SCOPE, SECRET),
        max_payload_bytes=100,
    )
    fanout.close()

    with pytest.raises(ValueError):
        dc.FanoutCache(
            directory,
            shards=4,
            integrity=(SCOPE, SECRET),
        )
    with pytest.raises(ValueError):
        dc.FanoutCache(
            directory,
            shards=4,
            integrity=(SCOPE, SECRET),
            max_payload_bytes=99,
        )
    with pytest.raises(ValueError):
        dc.FanoutCache(
            directory,
            shards=2,
            integrity=(SCOPE, SECRET),
            max_payload_bytes=100,
        )
    with pytest.raises(ValueError):
        dc.FanoutCache(
            directory,
            shards=4,
            integrity=(b'other-scope', SECRET),
            max_payload_bytes=100,
        )


def test_entry_points_are_not_interchangeable(tmp_path):
    directory = str(tmp_path)
    cache = dc.Cache(
        directory,
        integrity=(SCOPE, SECRET),
        max_payload_bytes=100,
    )
    cache.close()
    with pytest.raises(ValueError):
        dc.FanoutCache(
            directory,
            shards=4,
            integrity=(SCOPE, SECRET),
            max_payload_bytes=100,
        )

    other = tempfile.mkdtemp()
    fanout = dc.FanoutCache(
        other,
        shards=4,
        integrity=(SCOPE, SECRET),
        max_payload_bytes=100,
    )
    fanout.close()
    with pytest.raises(ValueError):
        dc.Cache(
            other,
            integrity=(SCOPE, SECRET),
            max_payload_bytes=100,
        )
    rmdir(other)


# Accounting rules ----------------------------------------------------------


def test_inline_and_file_values_same_rule(tmp_path):
    cache = make_cache(
        directory=str(tmp_path), max_payload_bytes=2**17
    )
    small = b'a' * 10
    large = b'b' * (2**16)  # Larger than disk_min_file_size.

    cache.set(b'small', small)
    assert cache.usage_bytes() == 10

    cache.set(b'large', large)
    assert cache.usage_bytes() == 10 + 2**16
    assert cache.get(b'large') == large
    assert cache.get(b'small') == small
    cache.close()


def test_keys_and_metadata_not_counted(quota_cache):
    cache = quota_cache
    cache.set(b'a-very-long-key-name', b'x' * 5, expire=60)
    assert cache.usage_bytes() == 5


def test_expired_items_still_consume_quota(quota_cache):
    cache = quota_cache
    cache.set(b'e', b'z' * 60, expire=0.01)
    time.sleep(0.05)
    assert cache.get(b'e') is None
    assert cache.usage_bytes() == 60

    with pytest.raises(dc.QuotaExceeded):
        cache.set(b'f', b'z' * 1000)

    assert cache.expire() == 1
    assert cache.usage_bytes() == 0


def test_touch_does_not_change_usage(quota_cache):
    cache = quota_cache
    cache.set(b'k', b'z' * 70)
    cache.touch(b'k', expire=120)
    assert cache.usage_bytes() == 70
    cache.touch(b'k', expire=None)
    assert cache.usage_bytes() == 70


def test_delete_frees_quota(quota_cache):
    cache = quota_cache
    cache.set(b'k', b'z' * 900)
    assert cache.usage_bytes() == 900
    del cache[b'k']
    assert cache.usage_bytes() == 0
    cache.set(b'k2', b'z' * 1000)
    assert cache.usage_bytes() == 1000


def test_pop_and_clear_free_quota(quota_cache):
    cache = quota_cache
    cache.set(b'a', b'z' * 400)
    cache.set(b'b', b'z' * 300)
    assert cache.pop(b'a') == b'z' * 400
    assert cache.usage_bytes() == 300
    cache.clear()
    assert cache.usage_bytes() == 0


def test_same_key_replacement_bills_delta(quota_cache):
    cache = quota_cache
    cache.set(b'k', b'z' * 100)
    assert cache.usage_bytes() == 100

    cache.set(b'k', b'z' * 40)  # Shrinking frees quota.
    assert cache.usage_bytes() == 40

    cache.set(b'k', b'z' * 250)
    assert cache.usage_bytes() == 250


def test_boundary_is_inclusive(quota_cache):
    cache = quota_cache
    cache.set(b'k', b'z' * 1000)
    assert cache.usage_bytes() == 1000
    with pytest.raises(dc.QuotaExceeded):
        cache.set(b'k2', b'z')
    with pytest.raises(dc.QuotaExceeded):
        cache.set(b'k', b'z' * 1001)


# Admission behavior --------------------------------------------------------


def test_set_rejection_preserves_original(quota_cache):
    cache = quota_cache
    cache.set(b'k', b'z' * 950)
    with pytest.raises(dc.QuotaExceeded):
        cache.set(b'k', b'z' * 1001)
    assert cache.get(b'k') == b'z' * 950
    assert cache.usage_bytes() == 950


def test_setitem_rejection_preserves_original(quota_cache):
    cache = quota_cache
    cache[b'k'] = b'z' * 950
    with pytest.raises(dc.QuotaExceeded):
        cache[b'k'] = b'z' * 1001
    assert cache[b'k'] == b'z' * 950


def test_rejected_write_leaves_no_value_file(tmp_path):
    cache = make_cache(
        directory=str(tmp_path), max_payload_bytes=2**16
    )
    big = b'z' * (2**16)
    cache.set(b'old', big)
    before = count_value_files(cache.directory)
    assert before == 1

    with pytest.raises(dc.QuotaExceeded):
        cache.set(b'new', big)
    assert count_value_files(cache.directory) == before

    with pytest.raises(dc.QuotaExceeded):
        cache.set(b'old', b'z' * (2**16 + 1))
    assert count_value_files(cache.directory) == before
    cache.check(fix=True)
    cache.close()


def test_rejected_inline_write_leaves_no_trace(quota_cache):
    cache = quota_cache
    cache.set(b'k', b'z' * 990)
    with pytest.raises(dc.QuotaExceeded):
        cache.set(b'k2', b'z' * 20)
    assert b'k2' not in cache
    assert len(cache) == 1


def test_add_live_key_returns_false_without_quota_change(quota_cache):
    cache = quota_cache
    cache.set(b'k', b'z' * 900)
    assert cache.add(b'k', b'z' * 500) is False
    assert cache.usage_bytes() == 900
    assert cache.get(b'k') == b'z' * 900


def test_add_expired_key_is_admitted(quota_cache):
    cache = quota_cache
    cache.add(b'k', b'z' * 100, expire=0.01)
    time.sleep(0.05)
    assert cache.add(b'k', b'z' * 50) is True
    assert cache.usage_bytes() == 50


def test_add_new_key_rejected_over_quota(quota_cache):
    cache = quota_cache
    cache.set(b'k', b'z' * 990)
    with pytest.raises(dc.QuotaExceeded):
        cache.add(b'k2', b'z' * 20)
    assert b'k2' not in cache


def test_read_stream_is_billed(quota_cache):
    cache = quota_cache
    reader = io.BytesIO(b'q' * 400)
    cache.set(b'stream', reader, read=True)
    assert cache.usage_bytes() == 400

    with pytest.raises(dc.QuotaExceeded):
        cache.set(b'stream2', io.BytesIO(b'q' * 700), read=True)
    assert b'stream2' not in cache
    assert count_value_files(cache.directory) == 1


def test_quota_not_satisfied_by_eviction(quota_cache):
    # cull_limit defaults to 10; the rejected write must not delete other
    # keys to make room.
    cache = quota_cache
    for num in range(20):
        cache.set(b'k%d' % num, b'v' * 40)  # 800 bytes total
    with pytest.raises(dc.QuotaExceeded):
        cache.set(b'big', b'z' * 900)
    assert len(cache) == 20
    assert cache.usage_bytes() == 800


# Fanout behavior -----------------------------------------------------------


def test_fanout_shared_quota(fanout):
    for num in range(10):
        fanout.set(b'k%d' % num, b'v' * 100)
    assert fanout.usage_bytes() == 1000
    with pytest.raises(dc.QuotaExceeded):
        fanout.set(b'extra', b'1')
    assert b'extra' not in fanout


def test_fanout_single_shard_can_consume_quota(fanout):
    # All keys hashing to one shard may use the whole directory quota.
    written = 0
    for num in range(1000):
        key = b'key-%d' % num
        index = fanout._hash(key) % fanout._count
        if index == 0:
            try:
                fanout.set(key, b'v' * 100)
                written += 100
            except dc.QuotaExceeded:
                break
    assert fanout.usage_bytes() == written
    shard_usages = [shard.usage_bytes() for shard in fanout._shards]
    assert sum(shard_usages) == written
    assert max(shard_usages) == written


def test_fanout_reopen_keeps_usage(tmp_path):
    directory = str(tmp_path)
    fanout = dc.FanoutCache(
        directory,
        shards=4,
        integrity=(SCOPE, SECRET),
        max_payload_bytes=1000,
    )
    for num in range(5):
        fanout.set(b'k%d' % num, b'v' * 100)
    fanout.close()

    fanout = dc.FanoutCache(
        directory,
        shards=4,
        integrity=(SCOPE, SECRET),
        max_payload_bytes=1000,
    )
    assert fanout.usage_bytes() == 500
    fanout.close()


def test_fanout_transaction_admits_pending_writes(tmp_path):
    fanout = dc.FanoutCache(
        str(tmp_path),
        shards=4,
        integrity=(SCOPE, SECRET),
        max_payload_bytes=350,
    )
    # Four writes inside one transaction exhaust the shared quota.
    with pytest.raises(dc.QuotaExceeded):
        with fanout.transact():
            for num in range(4):
                fanout.set(b't%d' % num, b'w' * 100)
    assert len(fanout) == 0
    assert fanout.usage_bytes() == 0

    # The pending bookkeeping resets, so a fresh transaction can use the
    # quota up to its limit again (three 100-byte writes fit in 350).
    with fanout.transact():
        for num in range(3):
            fanout.set(b't%d' % num, b'w' * 100)
    assert fanout.usage_bytes() == 300
    with pytest.raises(dc.QuotaExceeded):
        fanout.set(b'overflow', b'w' * 100)
    fanout.close()


def test_fanout_transaction_rollback_leaves_no_usage(tmp_path):
    fanout = dc.FanoutCache(
        str(tmp_path),
        shards=2,
        integrity=(SCOPE, SECRET),
        max_payload_bytes=1000,
    )
    with pytest.raises(RuntimeError):
        with fanout.transact():
            fanout.set(b'r1', b'a' * 100)
            fanout.set(b'r2', b'a' * 200)
            raise RuntimeError('boom')
    assert fanout.usage_bytes() == 0
    fanout.set(b'after', b'z' * 1000)
    assert fanout.usage_bytes() == 1000
    fanout.close()


def test_nested_transactions_share_pending_quota(tmp_path):
    cache = make_cache(
        directory=str(tmp_path), max_payload_bytes=1100
    )
    with cache.transact():
        cache.set(b'a', b'z' * 400)
        cache.set(b'b', b'z' * 400)
        with pytest.raises(dc.QuotaExceeded):
            cache.set(b'c', b'z' * 400)
        # The rejected nested write rolls back only its own change; the
        # outer transaction still commits the first two writes.
    assert cache.usage_bytes() == 800
    cache.close()


# Cross-process safety ------------------------------------------------------


def test_concurrent_processes_cannot_exceed_quota(tmp_path):
    directory = str(tmp_path)
    fanout = dc.FanoutCache(
        directory,
        shards=4,
        integrity=(SCOPE, SECRET),
        max_payload_bytes=20000,
    )
    fanout.close()

    worker = textwrap.dedent(
        """
        import sys
        import diskcache as dc

        directory, worker_id = sys.argv[1], sys.argv[2]
        cache = dc.FanoutCache(
            directory,
            shards=4,
            integrity=(%r, %r),
            max_payload_bytes=20000,
        )
        accepted = 0
        for num in range(200):
            try:
                cache.set(
                    ('w%%s-k%%d' %% (worker_id, num)).encode(),
                    b'x' * 100,
                )
                accepted += 1
            except dc.QuotaExceeded:
                break
        cache.close()
        print(accepted)
        """
        % (SCOPE, SECRET)
    )

    processes = [
        sp.Popen(
            [sys.executable, '-c', worker, directory, str(num)],
            stdout=sp.PIPE,
        )
        for num in range(4)
    ]
    accepted = 0
    for process in processes:
        out, _ = process.communicate(timeout=120)
        assert process.returncode == 0
        accepted += int(out.decode().strip())

    fanout = dc.FanoutCache(
        directory,
        shards=4,
        integrity=(SCOPE, SECRET),
        max_payload_bytes=20000,
    )
    assert accepted * 100 == fanout.usage_bytes()
    assert fanout.usage_bytes() <= 20000
    fanout.close()


def test_process_die_after_rollback_leaves_no_usage(tmp_path):
    directory = str(tmp_path)
    cache = dc.Cache(
        directory,
        integrity=(SCOPE, SECRET),
        max_payload_bytes=1000,
    )
    cache.set(b'committed', b'z' * 100)
    cache.close()

    worker = textwrap.dedent(
        """
        import diskcache as dc

        cache = dc.Cache(
            %r,
            integrity=(%r, %r),
            max_payload_bytes=1000,
        )
        try:
            with cache.transact():
                cache.set(b'rolled-back', b'y' * 200)
                raise RuntimeError('die')
        except RuntimeError:
            pass
        cache.close()
        """
        % (directory, SCOPE, SECRET)
    )
    result = sp.run(
        [sys.executable, '-c', worker], capture_output=True, timeout=60
    )
    assert result.returncode == 0, result.stderr

    cache = dc.Cache(
        directory,
        integrity=(SCOPE, SECRET),
        max_payload_bytes=1000,
    )
    assert cache.usage_bytes() == 100
    assert b'rolled-back' not in cache
    cache.close()


# Persistence internals -----------------------------------------------------


def test_quota_database_persists_configuration(tmp_path):
    directory = str(tmp_path)
    cache = dc.Cache(
        directory,
        integrity=(SCOPE, SECRET),
        max_payload_bytes=1234,
    )
    cache.close()

    con = sqlite3.connect(op.join(directory, QUOTA_DBNAME))
    rows = con.execute(
        'SELECT limit_bytes, kind, shards, scope FROM Quota'
    ).fetchall()
    con.close()
    assert rows == [(1234, 'cache', None, SCOPE)]


def test_fanout_quota_database_persists_configuration(tmp_path):
    directory = str(tmp_path)
    fanout = dc.FanoutCache(
        directory,
        shards=3,
        integrity=(SCOPE, SECRET),
        max_payload_bytes=4321,
    )
    fanout.close()

    con = sqlite3.connect(op.join(directory, QUOTA_DBNAME))
    rows = con.execute(
        'SELECT limit_bytes, kind, shards, scope FROM Quota'
    ).fetchall()
    con.close()
    assert rows == [(4321, 'fanout', 3, SCOPE)]


def test_quota_database_ignored_by_check(quota_cache):
    quota_cache.set(b'k', b'z' * 10)
    warnings = quota_cache.check(fix=False)
    assert [
        warning for warning in warnings
        if QUOTA_DBNAME in str(warning.message)
    ] == []


def test_unrelated_settings_unchanged(quota_cache):
    assert quota_cache.size_limit == dc.DEFAULT_SETTINGS['size_limit']
    # The quota is not stored in the shard Settings table.
    rows = quota_cache._sql(
        'SELECT key FROM Settings WHERE key = ?',
        ('max_payload_bytes',),
    ).fetchall()
    assert rows == []


def test_nested_quota_frames_commit_and_rollback(tmp_path):
    cache = make_cache(
        directory=str(tmp_path), max_payload_bytes=1000
    )
    manager = cache._quota

    # Nested shard transactions reuse the single quota transaction; only
    # the outermost frame begins and ends it.
    with cache.transact():
        assert manager.depth == 1
        cache.set(b'a', b'z' * 100)
        with cache.transact():
            assert manager.depth == 1
            cache.set(b'b', b'z' * 100)
        assert manager.depth == 1
    assert manager.depth == 0
    assert cache.usage_bytes() == 200

    # An exception in the inner frame rolls the whole transaction back.
    with pytest.raises(RuntimeError):
        with cache.transact():
            cache.set(b'c', b'z' * 100)
            with cache.transact():
                cache.set(b'd', b'z' * 100)
                raise RuntimeError('inner failure')
    assert manager.depth == 0
    assert cache.usage_bytes() == 200
    cache.close()


def test_fanout_transaction_uses_one_quota_frame(tmp_path):
    fanout = dc.FanoutCache(
        str(tmp_path),
        shards=2,
        integrity=(SCOPE, SECRET),
        max_payload_bytes=1000,
    )
    manager = fanout._quota
    with fanout.transact():
        # All shard frames share one quota lock held for the transaction.
        assert manager.depth == 1
        fanout.set(b'k', b'z' * 100)
        assert manager.depth == 1
    assert manager.depth == 0
    fanout.close()


def test_stage_requires_open_transaction(quota_cache):
    manager = quota_cache._quota
    with pytest.raises(AssertionError):
        manager.stage(0, 10)


def test_enforce_busy_retry(tmp_path):
    directory = str(tmp_path)
    cache = make_cache(directory=directory, max_payload_bytes=1000)
    manager = cache._quota
    manager.begin()
    try:
        # A contending manager blocks on the lock; retry=True waits for the
        # holder to release instead of raising.
        contender = QuotaManager.open(directory)
        result = {}

        def contend():
            contender.begin()
            contender.rollback()
            contender.close()
            result['done'] = True

        thread = threading.Thread(target=contend)
        thread.start()
        time.sleep(0.2)
        assert thread.is_alive()  # Still waiting on the quota lock.
        manager.rollback()
        thread.join(timeout=10)
        assert result.get('done') is True
    finally:
        if manager.depth:
            manager.rollback()
    cache.close()
