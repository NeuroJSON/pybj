# Copyright (c) 2020-2025 Qianqian Fang <q.fang at neu.edu>. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/NeuroJSON/pybj/blob/master/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""More tests: corner cases of both the C extension and the pure-Python implementation
(big-endian numbers, every length marker, malformed SOA schemas and payloads, failing
streams, the command line), each run against both like test.py does"""

from sys import path, executable
import os

# Add project_root to sys.path
path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import math
import runpy
import subprocess
import sys
import tempfile
import warnings
from collections import OrderedDict
from decimal import Decimal
from io import BytesIO, StringIO
from struct import pack
from unittest import TestCase, skipUnless

import numpy as np

from bjdata import (
    dump as bjddump,
    dumpb as bjddumpb,
    load as bjdload,
    loadb as bjdloadb,
    EncoderException,
    DecoderException,
    Extension,
    EXTENSION_ENABLED,
)
from bjdata.encoder import dump as bjdpuredump, dumpb as bjdpuredumpb
from bjdata.decoder import load as bjdpureload, loadb as bjdpureloadb

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def key(name):
    """An object key / schema field name: [U][length][name]"""
    raw = name.encode("utf-8")
    return b"U" + pack("<B", len(raw)) + raw


def soa(schema, count, payload, row=False):
    """A SOA container: {${schema}#count payload (column-major) or [${schema}#... (row)"""
    return (b"[" if row else b"{") + b"${" + schema + b"}#" + count + payload


class Stream(object):
    """A file-like input that is not a BytesIO (so neither implementation can tell how much
    of it is left), optionally without seek; with fail_at, a read from that position on
    fails"""

    def __init__(self, raw, seekable=True, fail_at=None):
        self.__io = BytesIO(raw)
        self.__seekable = seekable
        self.__fail_at = fail_at

    def read(self, size=-1):
        if self.__fail_at is not None and self.__io.tell() >= self.__fail_at:
            raise OSError("read failed")
        return self.__io.read(size)

    def seekable(self):
        return self.__seekable

    def seek(self, *args):
        return self.__io.seek(*args)

    def tell(self):
        return self.__io.tell()


class FailingWriter(object):
    """An output whose write always fails"""

    def write(self, raw):
        raise OSError("write failed")


class TestMorePlain(TestCase):
    """Pure-Python implementation"""

    @staticmethod
    def bjdloadb(raw, *args, **kwargs):
        return bjdpureloadb(raw, *args, **kwargs)

    @staticmethod
    def bjddumpb(obj, *args, **kwargs):
        return bjdpuredumpb(obj, *args, **kwargs)

    @staticmethod
    def bjdload(fp, *args, **kwargs):
        return bjdpureload(fp, *args, **kwargs)

    @staticmethod
    def bjddump(obj, fp, *args, **kwargs):
        return bjdpuredump(obj, fp, *args, **kwargs)

    def roundtrip(self, obj, **kwargs):
        return self.bjdloadb(self.bjddumpb(obj, **kwargs), **kwargs)

    # ---------------------------------------------------------------- numbers

    def test_big_endian_numbers(self):
        values = [
            0,
            200,
            -100,
            30000,
            -30000,
            60000,
            2**31 - 1,
            -(2**31),
            2**32 - 1,
            2**40,
            -(2**40),
            2**64 - 1,
            1.5,
            1e300,
            "abc",
            "x" * 300,
            Decimal("1.25"),
            [1, 300, 70000, 2**33],
            {"k": -70000},
        ]
        for value in values:
            raw = self.bjddumpb(value, islittle=False)
            self.assertEqual(self.bjdloadb(raw, islittle=False), value)
        # the same bytes read little-endian are another number
        self.assertEqual(self.bjdloadb(b"I\x01\x00", islittle=False), 256)
        self.assertEqual(self.bjdloadb(b"I\x01\x00"), 1)
        self.assertEqual(self.bjdloadb(b"u\x00\x01", islittle=False), 1)
        self.assertEqual(self.bjdloadb(b"l\xff\xff\xff\xfe", islittle=False), -2)
        self.assertEqual(self.bjdloadb(b"m\x00\x00\x01\x00", islittle=False), 256)
        self.assertEqual(
            self.bjdloadb(b"L" + pack(">q", -(2**40)), islittle=False), -(2**40)
        )
        self.assertEqual(
            self.bjdloadb(b"M" + pack(">Q", 2**63 + 1), islittle=False), 2**63 + 1
        )

    def test_length_markers(self):
        # a string's length may be given by any integer type
        for marker, fmt in (
            (b"i", "<b"),
            (b"U", "<B"),
            (b"B", "<B"),
            (b"I", "<h"),
            (b"u", "<H"),
            (b"l", "<i"),
            (b"m", "<I"),
            (b"L", "<q"),
            (b"M", "<Q"),
        ):
            self.assertEqual(
                self.bjdloadb(b"S" + marker + pack(fmt, 3) + b"abc"), "abc"
            )
            # as may an object key's and a counted container's
            self.assertEqual(
                self.bjdloadb(b"{" + marker + pack(fmt, 1) + b"aT}"), {"a": True}
            )
            self.assertEqual(
                self.bjdloadb(b"[#" + marker + pack(fmt, 2) + b"TF"), [True, False]
            )
        for raw in (b"Si\xffabc", b"SI\xff\xffabc", b"Sl\xff\xff\xff\xffabc"):
            with self.assertRaises(DecoderException):
                self.bjdloadb(raw)
        with self.assertRaises(DecoderException):
            self.bjdloadb(b"SDabc")

    def test_float16_scalars(self):
        self.assertEqual(self.bjdloadb(b"h\x00\x3c"), 1.0)
        self.assertEqual(self.bjdloadb(b"h\x3c\x00", islittle=False), 1.0)
        # subnormal
        self.assertEqual(self.bjdloadb(b"h\x01\x00"), 2.0**-24)
        self.assertEqual(self.bjdloadb(b"h\x00\x00"), 0.0)
        self.assertEqual(self.bjdloadb(b"h\x00\x7c"), float("inf"))
        self.assertEqual(self.bjdloadb(b"h\x00\xfc"), float("-inf"))
        self.assertTrue(math.isnan(self.bjdloadb(b"h\x01\x7c")))
        with self.assertRaises(DecoderException):
            self.bjdloadb(b"h\x00")

    def test_float16_typed_array(self):
        # regression: the pure-Python decoder read [$h arrays as int16 (their raw bits)
        expected = np.array([1.5, 2.0, -0.5], dtype=np.float16)
        for raw in (
            b"[$h#U\x03" + expected.tobytes(),
            b"[$h#[U\x03]" + expected.tobytes(),
        ):
            out = self.bjdloadb(raw)
            self.assertEqual(out.dtype, np.float16)
            self.assertEqual(out.tolist(), expected.tolist())
        out = self.roundtrip(expected.reshape(1, 3))
        self.assertEqual(out.dtype, np.float16)
        self.assertEqual(out.shape, (1, 3))

    def test_char_typed_array(self):
        # regression: the C extension could not decode [$C arrays (no item size)
        for raw, shape in ((b"[$C#U\x02ab", (2,)), (b"[$C#[U\x02U\x01]ab", (2, 1))):
            out = self.bjdloadb(raw)
            self.assertEqual(out.dtype, np.dtype("S1"))
            self.assertEqual(out.shape, shape)
            self.assertEqual(out.ravel().tolist(), [b"a", b"b"])
        out = self.roundtrip(np.array([b"x", b"y", b"z"]))
        self.assertEqual(out.tolist(), [b"x", b"y", b"z"])
        # written row-major and contiguous: strided and transposed char arrays too
        out = self.roundtrip(np.array([b"a", b"b", b"c"])[::2])
        self.assertEqual(out.tolist(), [b"a", b"c"])
        out = self.roundtrip(np.array([[b"a", b"b"], [b"c", b"d"]]).T)
        self.assertEqual(out.tolist(), [[b"a", b"c"], [b"b", b"d"]])
        # a 0-d one: a string
        self.assertEqual(self.roundtrip(np.array(b"ab")), "ab")

    def test_bool_ndarray(self):
        out = self.roundtrip(np.array([[True, False], [False, True]]))
        self.assertEqual(out.tolist(), [[1, 0], [0, 1]])

    def test_numpy_scalars(self):
        for value in (
            np.int8(-3),
            np.uint16(7),
            np.int32(-70000),
            np.uint64(2**60),
            np.float32(1.5),
            np.float64(-2.25),
            np.bool_(True),
        ):
            self.assertEqual(self.roundtrip(value), value)
            self.assertEqual(
                self.bjdloadb(self.bjddumpb(value, islittle=False), islittle=False),
                value,
            )

    def test_numpy_unsupported(self):
        for value in (
            np.array([1, "a"], dtype=object),
            np.array(["2020-01-01"], dtype="M8[D]"),
        ):
            with self.assertRaises(Exception):
                self.bjddumpb(value)

    # ------------------------------------------------------------- extension

    def test_extension(self):
        for ext in (
            Extension(1, b"ab"),
            Extension(300, bytearray(b"xy")),
            Extension(2, b""),
            Extension(70000, b"z" * 300),
        ):
            out = self.roundtrip(ext)
            self.assertEqual(out, Extension(ext.type, bytes(ext.data)))
        # regression: the pure-Python encoder wrote a negative type id (undecodable)
        with self.assertRaises(EncoderException):
            self.bjddumpb(Extension(-1, b"ab"))
        with self.assertRaises(DecoderException):
            self.bjdloadb(b"EU\x01U\x05ab")
        with self.assertRaises(DecoderException):
            self.bjdloadb(b"Ei\xffU\x01a")

    # -------------------------------------------------------------- allroots

    def test_allroots(self):
        self.assertEqual(self.bjdloadb(b"U\x01", allroots=True), [1])
        self.assertEqual(self.bjdloadb(b"U\x01NNU\x02", allroots=True), [1, 2])
        self.assertEqual(self.bjdloadb(b"U\x01N", allroots=True), [1])
        self.assertEqual(
            self.bjdloadb(b"{U\x01aT}[U\x01]SU\x02hi", allroots=True),
            [{"a": True}, [1], "hi"],
        )
        with self.assertRaises(DecoderException):
            self.bjdloadb(b"U\x01Q", allroots=True)
        with self.assertRaises(DecoderException):
            self.bjdloadb(b"U\x01[U\x02", allroots=True)
        self.assertEqual(self.bjdload(Stream(b"U\x01U\x02"), allroots=True), [1, 2])
        self.assertEqual(
            self.bjdload(Stream(b"U\x01U\x02", seekable=False), allroots=True), [1, 2]
        )
        # a failing read after the first root
        for seekable in (True, False):
            with self.assertRaises(OSError):
                self.bjdload(Stream(b"U\x01U\x02", seekable, fail_at=2), allroots=True)

    # ------------------------------------------------------------- arguments

    def test_bad_arguments(self):
        with self.assertRaises(TypeError):
            self.bjddumpb(1, no_such_option=True)
        with self.assertRaises(TypeError):
            self.bjddump(1, BytesIO(), no_such_option=True)
        with self.assertRaises(TypeError):
            self.bjdloadb(b"U\x01", no_such_option=True)
        with self.assertRaises(TypeError):
            self.bjdload(BytesIO(b"U\x01"), no_such_option=True)
        with self.assertRaises(TypeError):
            self.bjdloadb(123)

    # ---------------------------------------------------------------- streams

    def test_streams(self):
        for seekable in (True, False):
            self.assertEqual(self.bjdload(Stream(b"SU\x00", seekable)), "")
            self.assertEqual(self.bjdload(Stream(b"[$B#U\x00", seekable)), b"")
            self.assertEqual(self.bjdload(Stream(b"[$Z#U\x03", seekable)), [None] * 3)
            self.assertEqual(
                self.bjdload(Stream(b"[$h#U\x01\x00\x3c", seekable)).tolist(), [1.0]
            )
            with self.assertRaises(DecoderException):
                self.bjdload(Stream(b"[$T#l\x00\x00\x00\x7f", seekable))
            # (the C extension reports a failing read within a value of an unseekable
            # stream as a decoding failure)
            with self.assertRaises((OSError, DecoderException)):
                self.bjdload(Stream(b"[U\x01U\x02", seekable, fail_at=2))
            with self.assertRaises(DecoderException):
                self.bjdload(Stream(b"SU\x05ab", seekable))

    def test_failing_writer(self):
        values = [
            b"x" * 600,
            bytearray(b"y" * 600),
            "z" * 600,
            np.arange(200, dtype=np.int32),
            np.array(3.5),
            np.str_("abc"),
            np.array("abc"),
            np.array(["ab", "cd"]),
            np.arange(6, dtype=np.uint8).reshape(2, 3),
            Decimal("1." + "5" * 300),
            Decimal("NaN"),
            2**70,
            -(2**70),
            1.5,
            1e300,
            True,
            None,
            [1, 2, [3]],
            {"a": {"b": [1]}},
            Extension(5, b"w" * 300),
        ]
        # a flush (and so the failure) at each write of the value
        for value in values:
            for pad in range(240, 258):
                with self.assertRaises(OSError):
                    self.bjddump(["p" * pad, value], FailingWriter())
                with self.assertRaises(OSError):
                    self.bjddump(
                        ["p" * pad, value], FailingWriter(), container_count=True
                    )

    def test_unencodable_strings(self):
        with self.assertRaises(UnicodeEncodeError):
            self.bjddumpb("\ud800")
        with self.assertRaises(UnicodeEncodeError):
            self.bjddumpb({"\ud800": 1})
        with self.assertRaises(UnicodeEncodeError):
            self.bjddumpb(["a", "b\ud800c"])

    def test_list_of_dicts_with_soa_format(self):
        # regression: the pure-Python encoder raised NameError for a list of dicts when
        # soa_format was set; it is an array of objects, as the C extension writes it
        data = [{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]
        for fmt in ("col", "row", None):
            raw = self.bjddumpb(data, soa_format=fmt)
            self.assertEqual(raw, self.bjddumpb(data))
            self.assertEqual(self.bjdloadb(raw), data)

    def test_object_pairs_hook_types(self):
        raw = self.bjddumpb({"a": [1, {"b": 2}], "c": "d"})
        out = self.bjdloadb(raw, object_pairs_hook=OrderedDict)
        self.assertEqual(out, OrderedDict([("a", [1, {"b": 2}]), ("c", "d")]))
        self.assertIsInstance(out["a"][1], OrderedDict)
        with self.assertRaises(DecoderException):
            self.bjdloadb(b"{$Q#U\x01", object_pairs_hook=OrderedDict)
        with self.assertRaises(DecoderException):
            self.bjdloadb(b"{U\x01a", object_pairs_hook=OrderedDict)

    # -------------------------------------------------------------------- SOA

    def assert_records(self, out, expected, names=None):
        self.assertEqual(out.tolist(), expected)
        if names is not None:
            self.assertEqual(out.dtype.names, names)

    def test_soa_schema_errors(self):
        bad = [
            key("a") + b"H",  # high-precision field
            key("s") + b"[$SU\x02",  # dictionary without its count
            key("s") + b"[$UU",  # offset table type without ]
            key("s") + b"[$d]",  # offset table of a non-integer type
            key("s") + b"[$Z]",
            key("s") + b"[S]",  # array of strings
            key("s") + b"[[UU][U]]",  # ragged
            key("s") + b"[[UU]U]",
            key("s") + b"[UI]",  # mixed types
            key("s") + b"[[S]]",
            key("s") + b"[[UU][II]]",
            key("o") + b"{" + key("s") + b"SD}",  # string length not an integer
            key("s") + b"SD",
        ]
        for schema in bad:
            for row in (False, True):
                with self.assertRaises(DecoderException):
                    self.bjdloadb(soa(schema, b"U\x01", b"\x00" * 8, row=row))
        # the count: an integer or the dimensions
        with self.assertRaises(DecoderException):
            self.bjdloadb(soa(key("a") + b"U", b"[U\x01S]", b"\x00"))
        with self.assertRaises(DecoderException):
            self.bjdloadb(b"{${" + key("a") + b"U}U\x01\x00")

    def test_soa_truncated(self):
        for raw in (
            soa(key("a") + b"l", b"U\x03", b"\x01\x02"),
            soa(key("a") + b"l", b"U\x03", b"\x01\x02", row=True),
            # offset table cut short
            soa(key("s") + b"[$U]", b"U\x02", b"\x00\x01" + b"\x00\x02"),
            soa(key("s") + b"[$U]", b"U\x01", b""),
            # regression: a cut offset table / missing indices crashed the C extension
            soa(key("s") + b"[$U]", b"U\x02", b"\x00\x01\x00"),
            soa(key("s") + b"[$m]", b"U\x01", b"\x00"),
            soa(key("s") + b"[$U]" + key("n") + b"U", b"U\x02", b"\x00", row=True),
        ):
            with self.assertRaises((DecoderException, ValueError)):
                self.bjdloadb(raw)

    def test_soa_dict_strings(self):
        schema = key("s") + b"[$S#U\x02U\x01xU\x02yy" + key("n") + b"U"
        expected = [("x", 7), ("yy", 8), ("x", 9)]
        col = soa(schema, b"U\x03", b"\x00\x01\x00\x07\x08\x09")
        row = soa(schema, b"U\x03", b"\x00\x07\x01\x08\x00\x09", row=True)
        for raw in (col, row):
            self.assert_records(self.bjdloadb(raw), expected, ("s", "n"))
            self.assert_records(
                self.bjdloadb(raw, object_pairs_hook=OrderedDict), expected
            )
        # an index past the dictionary
        with self.assertRaises((DecoderException, IndexError)):
            self.bjdloadb(soa(schema, b"U\x01", b"\x05\x07"))
        # more than 255 entries: 2-byte indices
        data = np.array(
            [("k%d" % (i % 300), i % 7) for i in range(1200)],
            dtype=[("s", "U5"), ("x", "u1")],
        )
        for fmt in ("col", "row"):
            raw = self.bjddumpb(data, soa_format=fmt)
            self.assertIn(b"[$S#u,\x01", raw)
            self.assertEqual(self.bjdloadb(raw).tolist(), data.tolist())

    def test_soa_offset_strings(self):
        schema = key("s") + b"[$U]" + key("n") + b"U"
        col = soa(schema, b"U\x02", b"\x00\x01\x07\x08" + b"\x00\x02\x05abcde")
        row = soa(schema, b"U\x02", b"\x00\x07\x01\x08" + b"\x00\x02\x05abcde", True)
        for raw in (col, row):
            self.assert_records(self.bjdloadb(raw), [("ab", 7), ("cde", 8)])
            self.assert_records(
                self.bjdloadb(raw, object_pairs_hook=OrderedDict),
                [("ab", 7), ("cde", 8)],
            )
        # N-D
        raw = soa(key("s") + b"[$U]", b"[U\x01U\x02]", b"\x00\x01" + b"\x00\x01\x03xyz")
        out = self.bjdloadb(raw)
        self.assertEqual(out.shape, (1, 2))
        self.assertEqual(out.tolist(), [[("x",), ("yz",)]])
        # chosen by the encoder for long, distinct strings
        data = np.array(
            [("a" * 40 + str(i), i) for i in range(4)] + [("b", 9)],
            dtype=[("s", "U50"), ("x", "u1")],
        )
        for fmt in ("col", "row"):
            raw = self.bjddumpb(data, soa_format=fmt)
            self.assertIn(b"[$U]", raw)
            self.assertEqual(self.bjdloadb(raw).tolist(), data.tolist())

    def test_soa_offset_strings_utf8(self):
        # regression: the pure-Python decoder took the (byte) offsets as character offsets
        data = np.array(
            [("\u00e9" * 3, 1), ("\u00fc", 2), ("", 3)],
            dtype=[("s", "U5"), ("x", "u1")],
        )
        for fmt in ("col", "row"):
            for threshold in (0, 0.0):
                raw = self.bjddumpb(data, soa_format=fmt, soa_threshold=threshold)
                self.assertIn(b"[$U]", raw)
                self.assertEqual(self.bjdloadb(raw).tolist(), data.tolist())

    def test_soa_format_and_threshold(self):
        data = np.array([("ab", 1), ("cd", 2)], dtype=[("s", "U2"), ("x", "u1")])
        # an unknown format: column-major, as the default
        self.assertEqual(
            self.bjddumpb(data, soa_format="other"),
            self.bjddumpb(data, soa_format="col"),
        )
        self.assertEqual(
            self.bjddumpb(data, soa_format="r"), self.bjddumpb(data, soa_format="row")
        )
        self.assertEqual(
            self.bjddumpb(data, soa_threshold=0), self.bjddumpb(data, soa_threshold=0.0)
        )
        self.assertEqual(
            self.bjddumpb(data, soa_threshold=1), self.bjddumpb(data, soa_threshold=1.0)
        )
        out = BytesIO()
        self.bjddump(data, out, soa_threshold=0, soa_format="other")
        self.assertEqual(out.getvalue(), self.bjddumpb(data, soa_threshold=0.0))
        out = BytesIO()
        self.bjddump(data, out, soa_threshold=0.0, soa_format="row")
        self.assertEqual(
            out.getvalue(), self.bjddumpb(data, soa_threshold=0, soa_format="r")
        )

    def test_soa_empty(self):
        data = np.zeros(0, dtype=[("s", "U3"), ("x", "u1")])
        for fmt in ("col", "row"):
            raw = self.bjddumpb(data, soa_format=fmt)
            out = self.bjdloadb(raw)
            self.assertEqual(len(out), 0)
            self.assertEqual(out.dtype.names, ("s", "x"))

    def test_soa_noop_and_wide_schemas(self):
        many = b"".join(key("f%d" % i) + b"U" for i in range(20))
        out = self.bjdloadb(soa(b"N" + many + b"N", b"U\x01", bytes(range(20))))
        self.assertEqual(out.tolist(), [tuple(range(20))])
        nested = b"{N" + b"".join(key("f%d" % i) + b"UN" for i in range(10)) + b"}"
        for row in (False, True):
            out = self.bjdloadb(soa(key("o") + nested, b"U\x01", bytes(range(10)), row))
            self.assertEqual(out.tolist(), [(tuple(range(10)),)])

    def test_soa_bool_subarrays(self):
        schema = key("s") + b"[[TF][TT]]" + key("x") + b"U"
        col = soa(schema, b"U\x02", b"TFTTFFFF\x01\x02")
        row = soa(schema, b"U\x02", b"TFTT\x01FFFF\x02", row=True)
        expected_col = [[[True, True], [False, False]], [[False, True], [False, False]]]
        expected_row = [[[True, False], [True, True]], [[False, False], [False, False]]]
        for raw, expected in ((col, expected_col), (row, expected_row)):
            out = self.bjdloadb(raw)
            self.assertEqual(out["s"].tolist(), expected)
            self.assertEqual(out["x"].tolist(), [1, 2])

    def test_soa_unsupported_fields(self):
        for data in (
            np.array([(1, "2020-01-01")], dtype=[("a", "u1"), ("d", "M8[D]")]),
            np.array(
                [((1, "2020-01-01"),)], dtype=[("n", [("b", "u1"), ("d", "M8[D]")])]
            ),
            np.array(
                [(["2020-01-01"] * 2, 1)], dtype=[("s", "M8[D]", (2,)), ("x", "u1")]
            ),
            # regression: the C extension wrote complex fields as floats (half the data)
            np.array([(1j, 1)], dtype=[("c", "c16"), ("x", "u1")]),
            np.array(
                [((1j, 2), 1)], dtype=[("n", [("c", "c8"), ("y", "u1")]), ("x", "u1")]
            ),
            np.array([([1j, 2], 1)], dtype=[("c", "c8", (2,)), ("x", "u1")]),
        ):
            for fmt in ("col", "row"):
                with self.assertRaises(Exception):
                    self.bjddumpb(data, soa_format=fmt)

    def test_soa_nested_and_nd(self):
        data = np.array(
            [[((True, 1), 2, [3, 4]), ((False, 5), 6, [7, 8])]],
            dtype=[("n", [("b", "?"), ("a", "u1")]), ("x", "i2"), ("v", "f4", (2,))],
        )
        for fmt in ("col", "row"):
            for islittle in (True, False):
                raw = self.bjddumpb(data, soa_format=fmt, islittle=islittle)
                out = self.bjdloadb(raw, islittle=islittle)
                self.assertEqual(out.shape, (1, 2))
                for name in ("x", "v"):
                    self.assertEqual(out[name].tolist(), data[name].tolist())
                for name in ("b", "a"):
                    self.assertEqual(out["n"][name].tolist(), data["n"][name].tolist())

    def test_soa_malformed(self):
        # all fail to decode (a ValueError: DecoderException, or one from numpy / utf-8)
        for raw in (
            # a second field of an unsupported type, one within a nested object
            soa(key("a") + b"U" + key("b") + b"H", b"U\x01", b"\x01"),
            soa(key("o") + b"{" + key("a") + b"H}", b"U\x01", b"\x01"),
            # the same field name twice
            soa(key("a") + b"U" + key("a") + b"U", b"U\x01", b"\x01\x02"),
            # a dictionary entry that is no UTF-8
            soa(key("s") + b"[$S#U\x01U\x01\xff", b"U\x01", b"\x00"),
            # column-major nested objects / array fields cut short
            soa(
                key("o") + b"{" + key("a") + b"l}" + key("x") + b"U", b"U\x02", b"\x01"
            ),
            soa(key("a") + b"[ll]", b"U\x02", b"\x01\x00"),
            soa(
                key("o") + b"{" + key("a") + b"l}" + key("s") + b"SU\x02",
                b"U\x02",
                b"\x01",
            ),
        ):
            with self.assertRaises(ValueError):
                self.bjdloadb(raw)
            with self.assertRaises(ValueError):
                self.bjdload(Stream(raw))
        # a failing read of a column (from a stream without seek: read as needed)
        raw = soa(key("a") + b"[ll]", b"U\x02", b"\x01" * 16)
        with self.assertRaises((OSError, DecoderException)):
            self.bjdload(Stream(raw, False, fail_at=len(raw) - 16))

    def test_nd_dimensions_malformed(self):
        for raw in (
            b"[$U#[SU\x01a]\x01",
            b"[$U#[[U\x01U\x02]U\x01",
            b"[$U#[[U\x01U\x02]]\x01",
            b"[$U#[$Q#U\x01\x01",
        ):
            with self.assertRaises(ValueError):
                self.bjdloadb(raw)
        # the dimensions as a typed array
        out = self.bjdloadb(b"[$U#[$U#U\x02\x02\x03" + bytes(range(6)))
        self.assertEqual(out.tolist(), [[0, 1, 2], [3, 4, 5]])
        # the column-major form
        out = self.bjdloadb(b"[$U#[[U\x02U\x03]]" + bytes(range(6)))
        self.assertEqual(out.tolist(), [[0, 2, 4], [1, 3, 5]])
        with self.assertRaises((DecoderException, OverflowError)):
            self.bjdloadb(b"SM" + pack("<Q", 2**63) + b"abc")

    def test_many_dimensions(self):
        # (numpy 1.x allows at most 32 dimensions)
        dims = b"U\x01" * 33
        for raw in (
            b"[$U#[" + dims + b"]\x07",
            soa(key("a") + b"U", b"[" + dims + b"]", b"\x07"),
        ):
            try:
                out = self.bjdloadb(raw)
            except ValueError:
                continue
            self.assertEqual(out.shape, (1,) * 33)
            self.assertEqual(out.ravel().tolist()[0] in (7, (7,)), True)

    def test_soa_big_endian_strings(self):
        data = np.array(
            [("category%d" % (i % 3), "v" * (40 + i), i) for i in range(30)],
            dtype=[("d", "U10"), ("o", "U80"), ("x", "i4")],
        )
        for fmt in ("col", "row"):
            raw = self.bjddumpb(data, soa_format=fmt, islittle=False)
            self.assertIn(b"[$S#", raw)
            self.assertIn(b"[$u]", raw)
            self.assertEqual(self.bjdloadb(raw, islittle=False).tolist(), data.tolist())

    def test_soa_unencodable_strings(self):
        for data in (
            np.array([("a\ud800", 1)], dtype=[("s", "U3"), ("x", "u1")]),
            np.array([("a", 1)], dtype=[("\ud800", "U3"), ("x", "u1")]),
        ):
            for fmt in ("col", "row"):
                with self.assertRaises(UnicodeEncodeError):
                    self.bjddumpb(data, soa_format=fmt)

    def test_soa_failing_writer(self):
        values = [
            np.array(
                [
                    ("k%d" % (i % 3), "v" * (40 + i), "s%d" % i, i, (True, [i, 1]))
                    for i in range(30)
                ],
                dtype=[
                    ("d", "U3"),
                    ("o", "U60"),
                    ("f", "U4"),
                    ("x", "i4"),
                    ("n", [("b", "?"), ("a", "u1", (2,))]),
                ],
            ),
            np.array(
                [([True, False], 1.5)] * 50, dtype=[("b", "?", (2,)), ("f", "f8")]
            ),
        ]
        for value in values:
            for fmt in ("col", "row"):
                for pad in range(0, 260, 3):
                    with self.assertRaises(OSError):
                        self.bjddump(
                            ["p" * pad, value], FailingWriter(), soa_format=fmt
                        )


@skipUnless(EXTENSION_ENABLED, "Extension not enabled")
class TestMoreExt(TestMorePlain):
    """C extension"""

    @staticmethod
    def bjdloadb(raw, *args, **kwargs):
        return bjdloadb(raw, *args, **kwargs)

    @staticmethod
    def bjddumpb(obj, *args, **kwargs):
        return bjddumpb(obj, *args, **kwargs)

    @staticmethod
    def bjdload(fp, *args, **kwargs):
        return bjdload(fp, *args, **kwargs)

    @staticmethod
    def bjddump(obj, fp, *args, **kwargs):
        return bjddump(obj, fp, *args, **kwargs)


class TestMorePurePython(TestCase):
    """What the pure-Python implementation alone supports: SOA null fields and dictionary /
    offset strings within nested objects (the C extension refuses both)"""

    def test_soa_null_fields(self):
        raw = soa(b"N" + key("a") + b"U" + key("z") + b"Z", b"U\x02", b"\x01\x02")
        out = bjdpureloadb(raw)
        self.assertEqual(out.dtype.names, ("a", "z"))
        self.assertEqual(out.tolist(), [(1, None), (2, None)])

    def test_soa_variable_strings_with_other_fields(self):
        schema = (
            key("s")
            + b"[$U]"
            + key("b")
            + b"T"
            + key("z")
            + b"Z"
            + key("a")
            + b"[UU]"
            + key("o")
            + b"{"
            + key("q")
            + b"U"
            + key("d")
            + b"[$S#U\x02U\x01pU\x01q"
            + b"}"
        )
        strings = b"\x00\x01\x03xyz"
        col = soa(
            schema, b"U\x02", b"\x00\x01TF\x01\x03\x02\x04\x05\x06\x01\x00" + strings
        )
        row = soa(
            schema,
            b"U\x02",
            b"\x00T\x01\x02\x05\x01\x01F\x03\x04\x06\x00" + strings,
            True,
        )
        for raw in (col, row):
            out = bjdpureloadb(raw)
            self.assertEqual(out.dtype.names, ("s", "b", "z", "a", "o"))
            self.assertEqual(out["s"].tolist(), ["x", "yz"])
            self.assertEqual(out["b"].tolist(), [True, False])
            self.assertEqual(out["z"].tolist(), [None, None])
            self.assertEqual(out["a"].tolist(), [[1, 2], [3, 4]])
            self.assertEqual(out["o"]["q"].tolist(), [5, 6])
            self.assertEqual(out["o"]["d"].tolist(), ["q", "p"])
        # N-D, and none
        raw = soa(key("s") + b"[$U]", b"[U\x02U\x01]", b"\x00\x01" + strings)
        self.assertEqual(bjdpureloadb(raw).tolist(), [[("x",)], [("yz",)]])
        self.assertEqual(
            len(bjdpureloadb(soa(key("s") + b"[$U]", b"U\x00", b"\x00"))), 0
        )

    def test_soa_nested_only_variable_strings(self):
        schema = (
            key("o") + b"{" + key("a") + b"U" + key("s") + b"[$S#U\x02U\x01xU\x01y}"
        )
        out = bjdpureloadb(soa(schema, b"U\x02", b"\x01\x02\x00\x01"))
        self.assertEqual(out["o"]["a"].tolist(), [1, 2])
        self.assertEqual(out["o"]["s"].tolist(), ["x", "y"])

    def test_numpy_subclass(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            matrix = np.matrix([[1, 2]])
        with self.assertRaises(Exception):
            bjdpuredumpb(matrix)


@skipUnless(EXTENSION_ENABLED, "Extension not enabled")
class TestMoreExtOnly(TestCase):
    """Limits of the C extension's SOA decoder (the pure-Python one accepts these)"""

    def test_soa_nested_variable_strings_refused(self):
        # regression: these crashed the C extension (raw bytes read into object fields)
        nested = (
            key("o") + b"{" + key("a") + b"U" + key("s") + b"[$S#U\x02U\x01xU\x01y}"
        )
        for row, payload in ((False, b"\x01\x02\x00\x01"), (True, b"\x01\x00\x02\x01")):
            with self.assertRaises(DecoderException):
                bjdloadb(soa(nested, b"U\x02", payload, row))
        nested = key("o") + b"{" + key("s") + b"[$U]}"
        with self.assertRaises(DecoderException):
            bjdloadb(soa(nested, b"U\x01", b"\x00\x00\x01a"))

    def test_soa_offsets_out_of_order(self):
        # regression: offsets running backwards crashed the C extension
        raw = soa(key("s") + b"[$U]", b"U\x02", b"\x00\x01\x00\x05\x02ab")
        with self.assertRaises(DecoderException):
            bjdloadb(raw)

    def test_soa_null_field(self):
        # a null field takes no bytes: None in every record
        out = bjdloadb(soa(key("a") + b"U" + key("z") + b"Z", b"U\x02", b"\x05\x06", row=True))
        self.assertEqual(out["a"].tolist(), [5, 6])
        self.assertEqual(out["z"].tolist(), [None, None])

    def test_soa_typed_nd_count(self):
        # the record count as a strongly typed dimension array: [$U#U<n><d1>...
        for decode in (bjdloadb, bjdpureloadb):
            out = decode(soa(key("a") + b"U", b"[$U#U\x02\x02\x02", b"\x01\x02\x03\x04", row=True))
            self.assertEqual(out.shape, (2, 2))
            self.assertEqual(out["a"].tolist(), [[1, 2], [3, 4]])

    def test_bytestream_high_prec(self):
        # JData: a _ByteStream_ written as H by earlier drafts (now [$B) reads as its bytes;
        # elsewhere H stays a number, and its text must be one
        raw = b"{" + key("_ByteStream_") + b"HU\x03\x00\x01\xff}"
        for decode in (bjdloadb, bjdpureloadb):
            self.assertEqual(decode(raw), {"_ByteStream_": b"\x00\x01\xff"})
            with self.assertRaises(DecoderException):
                decode(b"{" + key("x") + b"HU\x03\x00\x01\xff}")

    def test_soa_too_deep(self):
        schema = key("s") + b"[" * 17 + b"U" + b"]" * 17
        with self.assertRaises(DecoderException):
            bjdloadb(soa(schema, b"U\x01", b"\x00"))


class TestCommandLine(TestCase):
    """python -m bjdata (fromjson|tojson) (INFILE|-) [OUTFILE]"""

    def setUp(self):
        import bjdata.__main__ as cli

        self.cli = cli
        tmp = tempfile.TemporaryDirectory(prefix="bjdata_cli_")
        self.addCleanup(tmp.cleanup)
        self.tmpdir = tmp.name

    def path(self, name, content=None):
        name = os.path.join(self.tmpdir, name)
        if content is not None:
            with open(name, "wb") as fp:
                fp.write(content)
        return name

    def main(self, *args, **kwargs):
        """Runs the command line in this process: (exit code, stdout, stderr)"""
        cli = self.cli
        names = ("argv", "stdin", "stdout", "stderr", "STDIN_RAW", "STDOUT_RAW")
        saved = dict((name, getattr(cli, name)) for name in names)
        out_text, out_raw, err = StringIO(), BytesIO(), StringIO()
        cli.argv = ["bjdata"] + list(args)
        cli.stdin = StringIO(kwargs.get("stdin_text", ""))
        cli.STDIN_RAW = BytesIO(kwargs.get("stdin_raw", b""))
        cli.stdout, cli.STDOUT_RAW, cli.stderr = out_text, out_raw, err
        try:
            code = cli.main()
        finally:
            for name in names:
                setattr(cli, name, saved[name])
        return code, out_text.getvalue() or out_raw.getvalue(), err.getvalue()

    def test_usage(self):
        for args in ((), ("fromjson",), ("other", "-"), ("tojson", "a", "b", "c")):
            code, _, err = self.main(*args)
            self.assertEqual(code, 1)
            self.assertIn("USAGE", err)

    def test_files(self):
        obj = OrderedDict([("b", [1, 2.5, None, True]), ("a", "text")])
        src = self.path("in.json", b'{"b": [1, 2.5, null, true], "a": "text"}')
        bjd, back = self.path("out.bjd"), self.path("back.json")
        self.assertEqual(self.main("fromjson", src, bjd)[0], 0)
        with open(bjd, "rb") as fp:
            raw = fp.read()
        self.assertEqual(bjdloadb(raw), obj)
        # keys kept in order
        self.assertLess(raw.index(b"b"), raw.index(b"a"))
        self.assertEqual(self.main("tojson", bjd, back)[0], 0)
        with open(back, "r") as fp:
            self.assertEqual(fp.read(), '{"b":[1,2.5,null,true],"a":"text"}')

    def test_standard_streams(self):
        code, out, _ = self.main("fromjson", "-", stdin_text='{"a": [1, 2]}')
        self.assertEqual(code, 0)
        self.assertEqual(bjdloadb(out), {"a": [1, 2]})
        code, out, _ = self.main("tojson", "-", stdin_raw=bjddumpb({"a": [1, 2]}))
        self.assertEqual(code, 0)
        self.assertEqual(out, '{"a":[1,2]}')
        src = self.path("in2.json", b"[1]")
        code, out, _ = self.main("fromjson", src)
        self.assertEqual((code, out), (0, b"[U\x01]"))

    def test_errors(self):
        missing = os.path.join(self.tmpdir, "missing.json")
        code, _, err = self.main("fromjson", missing)
        self.assertEqual(code, 2)
        self.assertIn("Failed to open input file", err)
        src = self.path("in3.json", b"[1]")
        code, _, err = self.main("fromjson", src, os.path.join(missing, "out.bjd"))
        self.assertEqual(code, 4)
        self.assertIn("Failed to open output file", err)
        code, _, err = self.main("fromjson", "-", stdin_text="{not json")
        self.assertEqual(code, 8)
        self.assertIn("Failed to decode json", err)
        code, _, err = self.main("tojson", "-", stdin_raw=b"[U\x01")
        self.assertEqual(code, 8)
        self.assertIn("Failed to decode bjdata", err)
        # bytes and Decimal have no JSON form
        for raw in (bjddumpb(b"\x01\x02"), bjddumpb(Decimal("1.5"))):
            code, _, err = self.main("tojson", "-", stdin_raw=raw)
            self.assertEqual(code, 16)
            self.assertIn("Failed to encode to json", err)

    def test_encoder_and_io_errors(self):
        cli = self.cli
        saved_dump, saved_load = cli.bjdump, cli.jload

        def failing_dump(*args, **kwargs):
            raise EncoderException("cannot")

        def failing_load(*args, **kwargs):
            raise IOError("cannot read")

        try:
            cli.bjdump = failing_dump
            code, _, err = self.main("fromjson", "-", stdin_text="[1]")
            self.assertEqual(code, 16)
            self.assertIn("Failed to encode to bjdata", err)
            cli.jload = failing_load
            code, _, err = self.main("fromjson", "-", stdin_text="[1]")
            self.assertIsNone(code)
            self.assertIn("I/O failure", err)
        finally:
            cli.bjdump, cli.jload = saved_dump, saved_load

    def test_run_module(self):
        # as python -m bjdata runs it: its exit code is that of main()
        saved = sys.argv
        sys.argv = ["bjdata"]
        saved_stderr = sys.stderr
        sys.stderr = StringIO()
        try:
            with self.assertRaises(SystemExit) as ctx:
                runpy.run_module("bjdata", run_name="__main__", alter_sys=False)
        finally:
            sys.argv = saved
            sys.stderr = saved_stderr
        self.assertEqual(ctx.exception.code, 1)

    def test_subprocess(self):
        src = self.path("in4.json", b'{"x": [1, "two", 3.5]}')
        env = dict(os.environ)
        env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
        out = subprocess.check_output(
            [executable, "-m", "bjdata", "fromjson", src], cwd=ROOT, env=env
        )
        self.assertEqual(bjdloadb(out), {"x": [1, "two", 3.5]})
        back = subprocess.check_output(
            [executable, "-m", "bjdata", "tojson", "-"], input=out, cwd=ROOT, env=env
        )
        self.assertEqual(back.strip(), b'{"x":[1,"two",3.5]}')
