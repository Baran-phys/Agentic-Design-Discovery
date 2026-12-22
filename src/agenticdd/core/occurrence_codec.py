"""Lossless framing for one occurrence. No shared state across occurrences."""

import json
import re
from struct import Struct
import zlib

from agenticdd.contract import encoded

STORAGE = "compact-v1"
MAX_BYTES = 64 * 1024 * 1024
_HEADER = Struct(">3sBII")
_MAGIC = b"OC1"
_DEFLATE = 1
_SEALED = 2
# The order also determines the order of reconstruction.
_LINKS = (
    (4, "raw_object", "object"),
    (8, "submitted", "object"),
    (16, "submitted", "raw_object"),
    (32, "raw_key", "key"),
    (64, "raw_score", "score"),
)


# Verified observations are trees. Avoid allocating a marker dictionary for
# every nested array. Reject excessive nesting and cycles at this boundary.
_JSON = json.JSONEncoder(sort_keys=True, separators=(",", ":"), allow_nan=False, check_circular=False)


def canonical(row):
    try:
        return _JSON.encode(row).encode()
    except RecursionError as exc:
        raise ValueError("cyclic or deeply nested occurrence") from exc


def _distinct(row):
    fields, flags = row.copy(), 0
    for bit, field, target in _LINKS:
        if field in fields and target in row:
            a, b = row[field], row[target]
            if a is b or encoded(a) == encoded(b):
                flags |= bit
                del fields[field]
    return flags, encoded(fields)


def _restore(data, flags, size):
    row = json.loads(data)
    if not isinstance(row, dict):
        raise ValueError("invalid occurrence body")
    length = len(data)
    for bit, field, target in _LINKS:
        if flags & bit:
            if field in row or target not in row:
                raise ValueError("invalid occurrence field reference")
            # Each reference adds a comma, a quoted ASCII field name and a colon.
            length += len(field) + 4 + len(encoded(row[target]))
            if length > size:
                raise ValueError("occurrence alias expansion exceeds declared size")
            row[field] = row[target]
    return encoded(row)


def _check(flags, raw):
    return zlib.crc32(raw, flags)


def pack(row, *, aliases=False, level=3, fixed=False, compressor=None):
    """Frame canonical JSON. Store aliases only if they reproduce its exact bytes."""
    raw = encoded(row)
    if len(raw) > MAX_BYTES:
        raise ValueError("occurrence exceeds compact storage limit")
    flags, body = 0, raw
    if aliases:
        bits, candidate = _distinct(row)
        # Non-string map keys can change sort order during a JSON round trip.
        if bits and len(candidate) < len(raw) and _restore(candidate, bits, len(raw)) == raw:
            flags, body = bits, candidate
    if row.get("sealed"):
        flags |= _SEALED
    if level is not None:
        if compressor is None:
            strategy = zlib.Z_FIXED if fixed else zlib.Z_DEFAULT_STRATEGY
            obj = zlib.compressobj(level, wbits=12, memLevel=4, strategy=strategy)
            compressed = obj.compress(body) + obj.flush()
        else:
            compressed = compressor(body)
        if len(compressed) < len(body):
            flags |= _DEFLATE
            body = compressed
    return _HEADER.pack(_MAGIC, flags, len(raw), _check(flags, raw)) + body


# On ordinary observations the three references below form two contiguous
# spans in canonical JSON. Work only on that schema. All other observations
# take the general path, including any record with a future field.
_FIELDS = frozenset((
    "design_origin", "key", "object", "origin", "raw", "raw_key", "raw_object",
    "raw_score", "raw_valid", "recipe", "repair_changed", "repair_reason",
    "repair_seed", "score", "sealed", "stage", "submitted", "valid", "witness",
))
_REPEATS = 4 | 8 | 32
# A previous reader parses and re-encodes a referenced body. Non-string map
# keys can change their sort order on that round trip. Treat ambiguous keys
# and escaped spellings conservatively, including Unicode surrogate pairs.
_NUMERIC_KEY = re.compile(rb'"(?=[ntf0-9-])(?:-?[0-9][0-9.e+-]*|true|false|null)":')
_PREFIX = re.compile(rb'\A\{"design_origin":"[^"]*","key":("[^"]*"),"object":')
_BOUNDARIES = re.compile(rb',"(?:origin|raw_key|submitted)":')
_CONFLICT = re.compile(rb'"(?:raw_(?:key|object)|submitted)"\s*:')
_ESCAPED_NAME = re.compile(rb'\\(?:"|u00[0-7])')
# Aim to leave space for a second short record and SQLite metadata in 4 KiB.
_SHORT = 1536
_KEY = b',"key":'
_OBJECT = b',"object":'
_ORIGIN = b',"origin":'
_RAW_KEY = b',"raw_key":'
_RAW_OBJECT = b',"raw_object":'
_RAW_SCORE = b',"raw_score":'
_SUBMITTED = b',"submitted":'
_VALID = b',"valid":'


def _short_body(raw):
    prefix = _PREFIX.match(raw)
    if prefix:
        k, j = prefix.span(1)
    else:
        # Quoted values can contain escapes, but no unescaped key marker.
        k = raw.find(_KEY, len(b'{"design_origin":')) + len(_KEY)
        j = raw.find(_OBJECT, k)
    start = j + len(_OBJECT)
    # _FIELDS guarantees these three boundaries, in order. With nested
    # names keep the original ordered search. For example, a submitted
    # field inside origin precedes raw_key and cannot be the submission.
    positions = [match.start() for match in _BOUNDARIES.finditer(raw, start)]
    if len(positions) == 3:
        end, first, last = positions
    else:
        end = raw.find(_ORIGIN, start)
        first = raw.find(_RAW_KEY, end)
        last = raw.find(_SUBMITTED, first)
        if (min(end, first, last) < 0 or raw.find(_ORIGIN, end + 1) >= 0
                or raw.find(_RAW_KEY, first + 1) >= 0 or raw.find(_SUBMITTED, last + 1) >= 0):
            return None
    obj = raw[start:end]
    pair = _RAW_KEY + raw[k:j] + _RAW_OBJECT + obj
    submission = _SUBMITTED + obj
    if (len(raw) - len(pair) - len(submission) > _SHORT
            or not raw.startswith(pair + _RAW_SCORE, first)
            or not raw.startswith(submission + _VALID, last)):
        return None
    body = raw[:first] + raw[first + len(pair):last] + raw[last + len(submission):]
    if (body.find(b"\\") >= 0 and b"\\ud" in body) or _NUMERIC_KEY.search(body):
        return None
    return body


def _expand_short(data, size):
    # Only use the direct splice for two flat maps followed by a raw
    # value. Ambiguous strings or nested maps take the general parser.
    prefix = _PREFIX.match(data)
    if (not prefix or not data.endswith(b"}")
            or (data.find(b"\\") >= 0 and _ESCAPED_NAME.search(data))):
        return None
    k, j = prefix.span(1)
    start = prefix.end()
    end = data.find(b"}", start) + 1
    origin = end + len(_ORIGIN)
    raw = data.find(b"}", origin) + 1
    if (not data.startswith(b"{", start) or not data.startswith(b',"origin":{', end)
            or not data.startswith(b',"raw":', raw)):
        return None
    first = data.find(_RAW_SCORE, end)
    last = data.find(_VALID, first)
    extra = len(_RAW_KEY) + (j - k) + len(_RAW_OBJECT) + len(_SUBMITTED) + 2 * (end - start)
    # No nested map can supply either insertion point. Ruling out any
    # other opening brace also rejects apparent boundaries inside strings.
    if (first < raw or last < 0 or len(data) + extra != size
            or data.find(b"{", start + 1, last) != origin
            or data.find(b"{", origin + 1, last) >= 0 or _CONFLICT.search(data)):
        return None
    obj = data[start:end]
    return b"".join((data[:first], _RAW_KEY, data[k:j], _RAW_OBJECT, obj,
                     data[first:last], _SUBMITTED, obj, data[last:]))


def pack_active(row):
    """Emit the existing OC1 format with one full canonical serialization."""
    raw = canonical(row)
    if len(raw) > MAX_BYTES:
        raise ValueError("occurrence exceeds compact storage limit")
    flags = _SEALED if row.get("sealed") else 0
    body = None
    if (len(raw) <= 4096 - _SHORT and row.keys() == _FIELDS
            and type(row["key"]) is str and type(row["design_origin"]) is str):
        body = _short_body(raw)
    if body is not None:
        flags |= _REPEATS
    else:
        stream = zlib.compressobj(1, zlib.DEFLATED, 12, 5, zlib.Z_FIXED)
        body = stream.compress(raw) + stream.flush()
        if len(body) < len(raw):
            flags |= _DEFLATE
        else:
            body = raw
    return _HEADER.pack(_MAGIC, flags, len(raw), _check(flags, raw)) + body


def unpack(packet, *, public=False):
    """Return original canonical bytes. The SQLite view additionally guards sealed rows."""
    if type(packet) is not bytes or len(packet) <= _HEADER.size:
        raise ValueError("invalid occurrence packet")
    magic, flags, size, checksum = _HEADER.unpack_from(packet)
    if magic != _MAGIC or flags & 128 or not 2 <= size <= MAX_BYTES or len(packet) > size + _HEADER.size:
        raise ValueError("invalid occurrence version, flags or size")
    if public and flags & _SEALED:
        raise ValueError("sealed occurrence")
    body = packet[_HEADER.size:]
    if flags & _DEFLATE:
        try:
            stream = zlib.decompressobj()
            body = stream.decompress(body, size + 1)
        except zlib.error as exc:
            raise ValueError("damaged occurrence stream") from exc
        if not stream.eof or stream.unused_data or stream.unconsumed_tail or len(body) > size:
            raise ValueError("incomplete, oversized or trailing occurrence stream")
    if flags & ~_SEALED == _REPEATS and len(body) <= _SHORT:
        expanded = _expand_short(body, size)
        if expanded is not None and _check(flags, expanded) == checksum:
            return expanded
    if flags & ~(_DEFLATE | _SEALED):
        body = _restore(body, flags, size)
    if len(body) != size or _check(flags, body) != checksum or not body.startswith(b"{") or not body.endswith(b"}"):
        raise ValueError("occurrence length or checksum mismatch")
    return body
