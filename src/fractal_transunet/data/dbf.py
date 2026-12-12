"""Minimal reader for dBase III attribute tables (`.dbf`) shipped in EMS vector packages."""

import struct

HEADER_SIZE = 32
FIELD_DESCRIPTOR_SIZE = 32
FIELD_TERMINATOR = 0x0D
DELETED_FLAG = ord("*")
FIELD_NAME_LENGTH = 11
FIELD_LENGTH_OFFSET = 16


class DbfFormatError(ValueError):
    """Raised when bytes do not form a readable dBase table."""


def _field_layout(raw: bytes) -> list[tuple[str, int]]:
    fields: list[tuple[str, int]] = []
    offset = HEADER_SIZE
    while offset < len(raw) and raw[offset] != FIELD_TERMINATOR:
        name = raw[offset : offset + FIELD_NAME_LENGTH].split(b"\0")[0].decode("ascii")
        fields.append((name, raw[offset + FIELD_LENGTH_OFFSET]))
        offset += FIELD_DESCRIPTOR_SIZE
    if offset >= len(raw):
        raise DbfFormatError("field descriptor terminator not found")
    return fields


def read_dbf(raw: bytes) -> list[dict[str, str]]:
    """Return the records of a dBase table as stripped strings, skipping deleted rows.

    Raises
    ------
    DbfFormatError
        If the header is truncated or inconsistent with the record count.
    """
    if len(raw) < HEADER_SIZE:
        raise DbfFormatError("file shorter than the dBase header")
    count, header_length, record_length = struct.unpack("<IHH", raw[4:12])
    fields = _field_layout(raw)
    if header_length + count * record_length > len(raw):
        raise DbfFormatError("record area truncated")
    records: list[dict[str, str]] = []
    for index in range(count):
        start = header_length + index * record_length
        record = raw[start : start + record_length]
        if record[0] == DELETED_FLAG:
            continue
        position = 1
        values: dict[str, str] = {}
        for name, length in fields:
            values[name] = record[position : position + length].decode("latin-1").strip()
            position += length
        records.append(values)
    return records
