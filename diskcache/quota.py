"""Directory-wide payload quota for :class:`diskcache.Cache`.

A quota, when enabled, caps the total number of *value bytes* committed in a
cache directory.  Unlike ``size_limit`` the cap is shared by every shard and
is checked before a write is admitted instead of being repaired afterwards by
eviction.

The quota configuration lives in a separate ``quota.db`` database at the
root of the cache directory.  A write lock on that database acts as a
cross-process, cross-shard mutex: a writer holds it while mutating a shard so
the total of all committed values, plus the values staged by its own
transaction, can never exceed the limit.
"""

import os
import os.path as op
import sqlite3
import threading
import time

__all__ = [
    'QUOTA_DBNAME',
    'QuotaExceeded',
    'QuotaManager',
    'PAYLOAD_SUM_SQL',
    'validate_limit',
]

QUOTA_DBNAME = 'quota.db'

# Sum of value bytes for every row in a shard's Cache table.  File-backed
# values carry their length in ``size`` (the inline ``value`` is NULL);
# inline values are serialized into the ``value`` column and billed by the
# length of their byte representation.  CAST(... AS BLOB) is a no-op for
# blobs and gives the UTF-8 byte length for text, matching the on-disk
# accounting used when the same value is stored in a separate file.
PAYLOAD_SUM_SQL = (
    'SELECT COALESCE(SUM(CASE WHEN filename IS NOT NULL THEN size'
    ' ELSE LENGTH(CAST(value AS BLOB)) END), 0) FROM Cache'
)


class QuotaExceeded(Exception):
    """A write was rejected because the payload quota would be exceeded."""


def validate_limit(max_payload_bytes):
    """Validate a quota limit.

    The limit must be a positive :class:`int`.  :class:`bool` values are
    rejected even though ``bool`` is a subclass of ``int``.

    :raises ValueError: if the value is not a positive integer

    """
    if type(max_payload_bytes) is not int or max_payload_bytes <= 0:
        raise ValueError(
            'max_payload_bytes must be a positive integer'
        )


class QuotaManager:
    """Shared quota state for one cache directory.

    One manager is shared by every shard of a :class:`diskcache.FanoutCache`
    (or is the single manager of a plain :class:`diskcache.Cache`).  It owns
    the ``quota.db`` connection, the persisted configuration and the
    per-thread bookkeeping of writes staged inside an open transaction.
    """

    def __init__(self, path, limit, scope=None, kind='cache', shards=None):
        """Open the quota database and remember the persisted configuration.

        :param str path: full path of the ``quota.db`` file
        :param int limit: positive payload byte limit
        :param bytes scope: integrity scope bound to the directory or None
        :param str kind: ``'cache'`` or ``'fanout'`` entry point
        :param int shards: persisted shard count for a fanout directory

        """
        self._path = path
        self.limit = limit
        self.scope = scope
        self.kind = kind
        # Filled in by the owning Cache (one shard) or FanoutCache (all
        # shards) before any write reaches :meth:`enforce`.
        self.shards = ()
        self._local = threading.local()

    @classmethod
    def enable(cls, directory, limit, scope=None, kind='cache', shards=None):
        """Create ``quota.db`` in `directory` from the persisted configuration.

        The directory is assumed to be currently unenabled and the caller
        has already verified that existing entries fit within `limit`.

        :return: new :class:`QuotaManager`

        """
        path = op.join(directory, QUOTA_DBNAME)
        manager = cls(path, limit, scope, kind, shards)
        con = manager._connect()
        try:
            con.execute(
                'CREATE TABLE Quota ('
                ' limit_bytes INTEGER NOT NULL,'
                ' kind TEXT NOT NULL,'
                ' shards INTEGER,'
                ' scope BLOB)'
            )
            con.execute(
                'INSERT INTO Quota VALUES (?, ?, ?, ?)',
                (limit, kind, shards, scope),
            )
        finally:
            con.close()
        return manager

    @classmethod
    def open(cls, directory):
        """Open an existing ``quota.db`` and return a manager for it."""
        path = op.join(directory, QUOTA_DBNAME)
        manager = cls(path, 0)
        con = manager._connect()
        try:
            row = con.execute(
                'SELECT limit_bytes, kind, shards, scope FROM Quota'
            ).fetchone()
        finally:
            con.close()
        limit, kind, shards, scope = row
        manager.limit = limit
        manager.kind = kind
        manager.shards = shards
        manager.scope = None if scope is None else bytes(scope)
        return manager

    @staticmethod
    def exists(directory):
        """Return True when ``quota.db`` is present in `directory`."""
        return op.exists(op.join(directory, QUOTA_DBNAME))

    def _connect(self):
        con = sqlite3.connect(self._path, timeout=60, isolation_level=None)
        con.execute('PRAGMA busy_timeout = 60000')
        return con

    @property
    def _con(self):
        # Re-open after a fork: a connection inherited from the parent
        # belongs to another process id.
        pid = getattr(self._local, 'pid', None)
        if pid != os.getpid():
            self._local.con = None
            self._local.pid = os.getpid()
            self._local.depth = 0
            self._local.pending = None

        con = getattr(self._local, 'con', None)
        if con is None:
            con = self._local.con = self._connect()
        return con

    # Transaction bookkeeping ------------------------------------------------

    @property
    def depth(self):
        """Nesting depth of quota transactions on this thread."""
        return getattr(self._local, 'depth', 0)

    def begin(self):
        """Acquire the cross-process quota lock for this thread.

        Only the outermost frame on a thread calls this; nested shard
        frames reuse the open quota transaction.  Pending writes staged by
        the transaction are kept in a thread-local mapping keyed by shard
        index.

        """
        self._con.execute('BEGIN IMMEDIATE')
        self._local.depth = 1
        self._local.pending = {}

    def commit(self):
        """Commit the quota transaction and clear the frame."""
        self._con.execute('COMMIT')
        self._local.depth = 0
        self._local.pending = None

    def rollback(self):
        """Roll back the quota transaction and clear the frame."""
        self._con.execute('ROLLBACK')
        self._local.depth = 0
        self._local.pending = None

    def close(self):
        """Close this thread's quota connection, if any."""
        con = getattr(self._local, 'con', None)
        if con is not None:
            con.close()
            self._local.con = None
            self._local.depth = 0
            self._local.pending = None

    # Admission control -------------------------------------------------------

    def stage(self, shard_index, delta):
        """Record `delta` payload bytes staged by the open transaction."""
        if self.depth == 0:
            raise AssertionError('stage called outside a quota transaction')
        pending = self._local.pending
        pending[shard_index] = pending.get(shard_index, 0) + delta

    def enforce(self, shard, shard_index, delta, retry=False):
        """Admit a write that changes one shard's payload by `delta`.

        Must be called before the write touches the shard.  The quota lock
        guarantees no other writer can commit concurrently.  Every shard is
        read through its own connection while this thread holds that lock;
        each snapshot includes this thread's earlier uncommitted writes to
        that shard, so summing the snapshots already accounts for the whole
        open transaction.  The projected total is that sum plus `delta`.

        :param shard: :class:`diskcache.Cache` shard holding the write
        :param int shard_index: index of `shard` in the fanout (0 for Cache)
        :param int delta: payload change caused by the write
        :param bool retry: retry on a busy database
        :raises QuotaExceeded: if the projected total exceeds the limit

        """
        if delta <= 0:
            # Shrink-only writes free quota and cannot exceed the limit.
            self.stage(shard_index, delta)
            return

        start = time.time()
        while True:
            try:
                snapshots = 0
                for candidate in shard._quota_shards():
                    ((amount,),) = candidate._sql(
                        PAYLOAD_SUM_SQL
                    ).fetchall()
                    snapshots += amount
                break
            except sqlite3.OperationalError as exc:
                if str(exc) != 'database is locked' or not retry:
                    raise
                if time.time() - start > 60:
                    raise
                time.sleep(0.001)

        # Each snapshot includes this thread's uncommitted writes to that
        # shard, so the staged payload is counted in `snapshots`. The
        # projected total is therefore simply snapshots plus the delta.
        projected = snapshots + delta

        if projected > self.limit:
            raise QuotaExceeded(
                'payload quota exceeded: %d + %d > %d'
                % (snapshots, delta, self.limit)
            )

        self.stage(shard_index, delta)
