"""Integrity protected value storage for :class:`diskcache.Cache`.

The helpers in this module are used when a cache is created with the
``integrity=(scope, secret)`` keyword argument.  The secret is kept in memory
only; it is never written to the SQLite database.  Every stored item is
authenticated with a keyed hash that binds the scope, the key, the value and
the absolute expiration time together.
"""

import hashlib
import hmac
import io
import os
import os.path as op
import struct

__all__ = [
    'CHUNK_SIZE',
    'IntegrityConfig',
    'IntegrityError',
    'IntegrityReader',
    'MissingValueFile',
    'build_config',
    'compute_tag',
    'digest_bytes',
    'digest_file',
    'safe_value_path',
]

CHUNK_SIZE = 2**16  # 64 KiB

_DOMAIN = b'diskcache\x00integrity\x00v1\x00'


class IntegrityError(Exception):
    """Stored value failed an integrity check."""


class MissingValueFile(IntegrityError):
    """Internal: value file is not present (possibly due to a race).

    This is a subclass of :exc:`IntegrityError` so it is still reported to
    callers that do not recover from the race.
    """


def _pack_field(data):
    return struct.pack('!Q', len(data)) + data


def _pack_expire_time(expire_time):
    if expire_time is None:
        return b'\x00'
    return b'\x01' + struct.pack('!d', float(expire_time))


class IntegrityConfig:
    """Validated integrity configuration kept in process memory."""

    __slots__ = ('scope', 'secret', 'shard_count', 'shard_index')

    def __init__(self, scope, secret, shard_count=None, shard_index=None):
        self.scope = scope
        self.secret = secret
        self.shard_count = shard_count
        self.shard_index = shard_index

    @property
    def params(self):
        """Return the ``(scope, secret)`` pair."""
        return (self.scope, self.secret)

    @property
    def shard(self):
        """Return the ``(shard_count, shard_index)`` pair or ``None``."""
        if self.shard_count is None:
            return None
        return (self.shard_count, self.shard_index)


def build_config(integrity, shard=None):
    """Validate `integrity` and `shard`, returning an :class:`IntegrityConfig`.

    `integrity` must be ``None`` or a ``(scope, secret)`` pair where scope is
    non-empty :class:`bytes` and secret is exactly 32 :class:`bytes`.  `shard`
    must be ``None`` or a ``(count, index)`` pair of non-negative integers with
    ``index < count``.

    Configuration errors raise :exc:`ValueError`.

    """
    if integrity is None:
        if shard is not None:
            raise ValueError('shard requires integrity configuration')
        return None

    err = 'integrity must be a (scope, secret) pair of bytes'
    try:
        if len(integrity) != 2:
            raise ValueError(err)
        scope, secret = integrity
    except (TypeError, ValueError):
        raise ValueError(err) from None

    if type(scope) is not bytes or not scope:
        raise ValueError('integrity scope must be non-empty bytes')
    if type(secret) is not bytes or len(secret) != 32:
        raise ValueError('integrity secret must be exactly 32 bytes')

    shard_count = shard_index = None

    if shard is not None:
        err = 'shard must be a (count, index) pair of integers'
        try:
            if len(shard) != 2:
                raise ValueError(err)
            shard_count, shard_index = shard
        except (TypeError, ValueError):
            raise ValueError(err) from None

        if type(shard_count) is not int or type(shard_index) is not int:
            raise ValueError(err)
        if shard_count <= 0 or not 0 <= shard_index < shard_count:
            raise ValueError(err)

    return IntegrityConfig(scope, secret, shard_count, shard_index)


def compute_tag(config, key, expire_time, mode, size, value_digest):
    """Return the authentication tag for an item.

    The tag binds the configured scope, the item key, the absolute expiration
    time, the storage mode, the stored size and the digest of the value.  For
    a :class:`diskcache.FanoutCache` the total number of shards and the shard
    index are bound as well.

    :param IntegrityConfig config: validated configuration
    :param bytes key: item key
    :param float expire_time: absolute expiration time or ``None``
    :param int mode: value storage mode
    :param int size: stored value size
    :param bytes value_digest: SHA-256 digest of the value bytes
    :return: authentication tag
    :rtype: bytes

    """
    mac = hmac.new(config.secret, digestmod=hashlib.sha256)
    mac.update(_DOMAIN)
    mac.update(_pack_field(config.scope))
    mac.update(_pack_field(key))
    mac.update(_pack_expire_time(expire_time))
    mac.update(struct.pack('!Q', mode))
    mac.update(struct.pack('!Q', size))
    mac.update(value_digest)

    if config.shard_count is None:
        mac.update(b'\x00')
    else:
        mac.update(b'\x01')
        mac.update(struct.pack('!QQ', config.shard_count, config.shard_index))

    return mac.digest()


def digest_bytes(data):
    """Return the SHA-256 digest of `data`."""
    return hashlib.sha256(data).digest()


def digest_file(reader, collect=False):
    """Read `reader` to EOF computing a SHA-256 digest.

    Reads in chunks of :data:`CHUNK_SIZE` so the extra memory used does not
    grow with the size of the value.  When `collect` is ``True`` the bytes
    are also returned.

    :param reader: binary file-like object positioned at the beginning
    :param bool collect: also return the bytes read
    :return: ``(digest, size)`` or ``(digest, size, data)``

    """
    hasher = hashlib.sha256()
    total = 0
    parts = [] if collect else None

    while True:
        chunk = reader.read(CHUNK_SIZE)
        if not chunk:
            break
        total += len(chunk)
        hasher.update(chunk)
        if collect:
            parts.append(chunk)

    digest = hasher.digest()

    if collect:
        return digest, total, b''.join(parts)

    return digest, total


def safe_value_path(directory, filename):
    """Return the full path for `filename`, checking it stays in `directory`.

    A filename that is absolute, contains ``..`` components or otherwise
    resolves outside of the cache directory is rejected with
    :exc:`IntegrityError`.

    :param str directory: cache directory
    :param str filename: relative filename stored in the database
    :return: full path
    :raises IntegrityError: if the reference leaves the cache directory

    """
    if not isinstance(filename, str) or not filename:
        raise IntegrityError('invalid value filename')

    base = op.realpath(directory)
    full_path = op.realpath(op.join(directory, filename))

    if full_path == base or not full_path.startswith(base + os.sep):
        raise IntegrityError('value file outside cache directory')

    return full_path


class IntegrityReader(io.RawIOBase):
    """Binary reader bound to one verified version of a value.

    The file is verified when the reader is created.  As the reader is
    consumed the bytes are hashed again; reaching the end of the file
    validates that the content did not change in the meantime and raises
    :exc:`IntegrityError` if it did.

    """

    def __init__(self, fileobj, expected_digest, expected_size, name=None):
        """Initialize reader for `fileobj`.

        :param fileobj: binary file object positioned at the beginning
        :param bytes expected_digest: SHA-256 digest verified at open
        :param int expected_size: verified size in bytes
        :param str name: optional file name

        """
        self._file = fileobj
        self._expected_digest = expected_digest
        self._expected_size = expected_size
        self._name = name
        self._hasher = hashlib.sha256()
        self._position = 0
        self._verified = False

    @property
    def name(self):
        """File name for the value, if available."""
        return self._name

    def readable(self):
        """Return True, the reader is readable."""
        return True

    def seekable(self):
        """Return True, the reader is seekable."""
        return True

    def tell(self):
        """Return the current stream position."""
        return self._position

    def _finish(self):
        if self._verified:
            return
        if self._position != self._expected_size:
            raise IntegrityError('value length changed')
        if not hmac.compare_digest(
            self._hasher.digest(), self._expected_digest
        ):
            raise IntegrityError('value content changed')
        self._verified = True

    def read(self, size=-1):
        """Read up to `size` bytes, verifying the value at end of file."""
        if self.closed:
            raise ValueError('I/O operation on closed file')

        if size is None:
            size = -1

        if size == 0:
            return b''

        if size < 0:
            data = self._file.read()
        else:
            data = self._file.read(size)

        if data:
            self._hasher.update(data)
            self._position += len(data)
            if self._position >= self._expected_size:
                # Reaching the end of the value lets us verify that the bytes
                # read match the version checked when the reader was opened.
                self._finish()
            return data

        self._finish()
        return b''

    def readinto(self, buffer):
        """Read bytes into `buffer`, verifying the value at end of file."""
        if self.closed:
            raise ValueError('I/O operation on closed file')

        data = self.read(len(buffer))
        length = len(data)
        buffer[:length] = data
        return length

    def seek(self, offset, whence=0):
        """Change the stream position, rehashing from the beginning."""
        if self.closed:
            raise ValueError('I/O operation on closed file')

        if whence == 0:
            position = offset
        elif whence == 1:
            position = self._position + offset
        elif whence == 2:
            position = self._expected_size + offset
        else:
            raise ValueError('invalid whence')

        if position < 0:
            raise ValueError('negative seek position')

        self._file.seek(0)
        self._hasher = hashlib.sha256()
        self._position = 0
        self._verified = False

        remaining = position

        while remaining > 0:
            chunk = self._file.read(min(CHUNK_SIZE, remaining))
            if not chunk:
                break
            self._hasher.update(chunk)
            self._position += len(chunk)
            remaining -= len(chunk)

        return self._position

    def close(self):
        """Close the reader and the underlying file."""
        if not self.closed:
            self._file.close()
        super().close()
