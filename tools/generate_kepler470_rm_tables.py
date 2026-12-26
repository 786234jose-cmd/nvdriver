#!/usr/bin/env python3
"""Generate the offline 470.256.02 RM-control metadata tables.

Input is the committed machine-readable catalogue
``analysis/closed-driver-470/evidence/Kepler470RmControlCatalogue.json``
(decoded by ``analysis/closed-driver-470/tools/decode_rmapi_tables.py`` from
the proprietary 470.256.02 ``nvidia.ko``).  No proprietary binary is needed to
regenerate, so ``--check`` is reproducible in CI.

The catalogue's top-level fields are:

* ``source``: the decoded ``nvidia.ko`` path/size/SHA-256;
* ``layout``: record sizes (resource 56, method 32, class-def 40, export-info 16);
* ``resource_list``: ``{"section", "offset", "count": 216}``;
* ``counts``: ``resource_records``, ``internal_class_definitions``,
  ``exporting_class_definitions``, ``exported_methods``, ``distinct_method_ids``;
* ``classes``: 108 internal class definitions.  Each has
  ``internal_class_id``, ``class_def_offset``, ``object_size``,
  ``external_class_ids``, ``create``, ``destructor``, ``ancestors``
  (NVOC cast-table order, nearest first), ``resource_records`` and
  ``exported_methods``.  Each exported method has ``id``, ``flags``,
  ``access``, ``parameter_size``, ``handler`` (the symbol ``_nv<number>rm``
  as a string) and ``handler_address`` (the ``.text`` offset in 470's
  ``nvidia.ko``).

Field semantics were checked against 470's own code (all addresses are in
``tmp/470extract/kernel/nvidia/nv-kernel.o_binary``, SHA-256
``f1a669292097e62ae6255cf5a62b5068cd5fe8a4157e5d0c38852d57d5038a43``):

* ``_nv032740rm`` (0x761c0c) is ``objGetExportedMethodDef``: it walks a
  class's relative chain, reads each export table's count and then compares
  the **full 32-bit** method ID at record+0x10.  Therefore the 470 lookup key
  is ``(object's class, full method id)``; the upper 16 bits of a method ID
  are only *usually* one of the class's external aliases (e.g. channel class
  exports include 0x506f0105 and 0xa26f0101) and are not a class selector.
* ``_nv036045rm`` (0x75f110) is the prologue's method lookup + parameter-size
  gate: an unknown method returns 0x56 (``NV_ERR_NOT_SUPPORTED``), a
  ``parameterSize`` of 0 skips the size check, and a non-zero ``parameterSize``
  must equal the request's `paramsSize` (``0x18(proc)``) exactly or the
  function returns 0x3A (``NV_ERR_INVALID_PARAM_STRUCT``,
  ``tmp/470extract/kernel/common/inc/nvstatuscodes.h`` line 92; 0x56 is line
  120, 0x1B ``NV_ERR_INSUFFICIENT_PERMISSIONS`` is line 61).
* The 470 method ``flags`` bit layout is not identical to 580's.  Across the
  1,014 shared method IDs: 470 bit 0x4 matches 580 PRIVILEGED 0x4, 470 bit
  0x10 matches 580 NON_PRIVILEGED 0x8 on 641/646 IDs, and 470 bit 0x400
  matches 580 INTERNAL 0x80 on 89/93 IDs.  470 has no 0x8 and no 0x80 bits at
  all.  ``access`` is 0 on 1,628 methods and 2 (RS_ACCESS_NICE) on 5
  (0xa06f0109, 0xa06f0111, 0xa06c0107, 0xa06c0110, 0x20801115).

Every one of the 1,633 ``handler`` symbols exists in the 470
``nv-kernel.o_binary`` and satisfies
``handler_address - st_value == 0x210e0`` (a constant ``.text`` base delta);
``readelf -sW`` was used for ``st_value``/size.  Craft Anything
``native_function_address_show`` / ``native_bytes_show`` sampled 16 symbols
across the catalogue (address and first 16 bytes below).  The MCP evidence
IDs are recorded here for the PR; ``native_function_study`` is only a record
of the extracted address/bytes (its built-in lifter stops at the indirect
tail jump, so it is not cited as handler semantics).

Sample table (handler, class external/internal, method id, st_value,
16-byte head, address evidence id, bytes evidence id):

  _nv028771rm 0x906f/0x5d8d70 0x906f0101 0x3a0ad0
      41574156415541544989fd534883ed30
      ev_960d6197e4e7cef717ec9d876961883a9d94c6d558cf4c61f4f3fd5ed2020c7d
      ev_e5f8d86fd01fbf7fc837c069bb80b335cc9ce593c720f04b8c93faa1dccee25a
  _nv012790rm 0xa06c/0x625588 0xa06c0101 0x3af4d0
      4157415641554154534883ed40488b87
      ev_1a5bc80582a221584b0a5717c337572bd897759a8dc212e0fba0a000bd3e3963
      ev_2aea69de28b5ad5a4e02dfc2e17208860f159d5e28b03817fd15d22569de8d7c
  _nv038606rm 0x2080/0x4b01b3 0x20800801 0x447ef0
      41574156415541544989f553488b87a8
      ev_598912e4b32d102f5f961ce9728fcb15e3d972cb22d72c794a047418da0c7f02
      ev_c4e7b62c8f1492d08a2c5d60523e46c1e427ca69e0b95e9332d9381f909f49a7
  _nv018833rm 0x73/0x41f4f2 0x730101 0x2248b0
      4157415641554154534883ed204885ff
      ev_ca073123a0d839aaa8cc6bd2b8010d5c1bd3276b210550b0023439aaaed4a300
      ev_77b24a0238807d3a347868dcb8137b49b68413b60411292113adde4a332adf5c
  _nv016529rm 0x80/0xe0ac20 0x800102 0xa4850
      415641554154534989fc4889f34883ec
      ev_a8162e4581849738ec7d7f6a71d44ff4d76f7dfdb495cfa043c00054e7b1f1a2
      ev_678c64074043d73275dd501720b7a5e76ddb26c6a44140549624cba7a4817060
  _nv021438rm 0xf/0xdfbd08 0xf0101 0x3ed0
      488b050000000080b8d6000000007507
      ev_618a3b4d2bf7df2bb0eece26114de2f54e80709b1670f4d7367b692123fcd498
      ev_4d373623595a71620c5f71bd523bbb176f602751b637adc563c8c2d9f68fb4d5
  _nv040157rm 0x90f1/0xcd048b 0x90f10101 0x38aa0
      4154534889f34883ec084883ed108b56
      ev_45a81879f6e486cbb0c46f4a4540e5e49304181c2368e51ba6faa763833d42e0
      ev_b9e04fef0a95e988347c9b8e4a1a6632046d90e084ed4e03525c061ade54f716
  _nv019506rm 0x9170/0x6de38f 0x50700101 0x25f2f0
      415641554154534889f34883ec084883
      ev_26914e00600945688b131f21d67b37591506f7e561e620af3f6b921e133369c6
      ev_d5aad2a3e2c12067889fee563e205f5cc3fef97f5bf0815cb8d3ab00a03f58ed
  _nv038206rm 0x83df/0x9afab7 0x83de0403 0x4e8860
      415641554154534989fc4883ec08488b
      ev_13c9ebe6e08a2eb8fda7869ef2f06d75a49e189e664a29fe777059d3aacaf3b4
      ev_5912fdecba2b12995c19dbe4ffdc932347290fdc965719ff456c680f0e0ba393
  _nv028767rm 0x906f/0x5d8d70 0xa26f0101 0x89f110
      488bbf18030000488b8778030000e900
      ev_dc8548a185c5420b3229e88694c4d71d01cbe0e24d7ef2e1973615e67ebc8cc7
      ev_2a14f3985a98d137263d23127f4d17e6eeb2b85130be95cbf938a779709ca58a
  _nv012795rm 0xa06c/0x625588 0xa06c0103 0x3a4a20
      415741564989f6415541544989fc5348
      ev_b337e359d8042e8d49aa2ca9fd051041dd59062e0aea6bf9f7bed3c717f02027
      ev_79d81ebea9145e421bab2dbc826a53c7332f6cdb7f50fcbc58060eeacff9b397
  _nv029529rm ancestor-only 0x4789f2 0x410112 0x3ef90
      415541544989fc534883ed304889f348
      ev_e642ac6b66e0e552293873f92d427ee37e78b893efa9f15dcbed27acdf3d458e
      ev_1de449fef9e6018e8cb03d338fe341c83b402e7dbc4e807716733c9c288f4f24
  _nv035602rm ancestor-only 0x4976fc 0xb0cc0101 0x524100
      488b97f8020000488b87100300004989
      ev_869fb2adf91a0ad32464e3673cd903868a22b0cb81f5384f139b842801b5833a
      ev_ad6f9fff633f00f524e9e9b0e38c0da0d4b4b059b877770fd66d9bf5a064e1da
  _nv003256rm compute/graphics create 0x97648 0x8c1050
      448b014889c84183f82f772a4c8b4910
      ev_7e8dfa14de92bfe2ca000efc1c84c95aaa330257cff600059d66de0cfd1a208c
      ev_0be50a219207c69ca009bc150d96c519748a006992211e344dad7e54afc72c53
  _nv003192rm copy create 0x56ca55 0x787040
      448b014889c84183f82f772a4c8b4910
      ev_a4ab6fd52fdd4e998a4c66fe31ba937c8dfcdea5158e288ff28bc92f91676086
      ev_a8f80defc522e2dd21a744e1691117746b6ecc240a7f6b43a365dcbe3e59d269
  _nv028794rm 0x906f/0x5d8d70 0x506f0105 0x3a09b0
      488b87100300004889fa488bb8c80200
      ev_beca3a8c40c21270cfacc4534d7c37089f0a08db4b99b6a53538114c30c00f37
      ev_7e30219411d921524900da0ed6278a403697f82174a38e64ec4e3f4670aec5a9

The compute (0xa0c0), graphics (0xa097) and copy (0xa0b5) classes export no
methods of their own in the 470 table (internal class 0x97648 / 0x56ca55); any
methods they can reach come from ancestor cast entries that are not part of the
108 recorded class definitions, so this catalogue records zero exported methods
for them.  Their ``create`` handlers (and all other class/ancestor data) are
still recorded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT / "analysis/closed-driver-470/evidence/Kepler470RmControlCatalogue.json"
DEFAULT_OUTPUT = ROOT / "src/nvidia/src/rmapi/kepler470_tables.rs"

# Expected catalogue totals (KEPLER_FACTS.md section 3.2; JSON `counts`).
EXPECTED_COUNTS = {
    "resource_records": 216,
    "internal_class_definitions": 108,
    "exporting_class_definitions": 49,
    "exported_methods": 1633,
    "distinct_method_ids": 1633,
}

HANDLER_RE = re.compile(r"^_nv(\d+)rm$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class GenerationError(RuntimeError):
    """The catalogue does not have the shape this generator expects."""


def require_u32(value: object, what: str) -> int:
    """A catalogue scalar that is rendered as a Rust `u32` literal."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise GenerationError(f"{what} is not an integer: {value!r}")
    if not 0 <= value <= 0xFFFF_FFFF:
        raise GenerationError(f"{what} is outside u32: {value!r}")
    return value


def source_identity(data: dict) -> tuple[str, int]:
    """The decoded-binary identity, validated before it enters Rust text.

    The catalogue is metadata-only input, but its `source` object is rendered
    into comments and constants.  Validate both fields strictly so an
    untrusted catalogue cannot smuggle Rust (or a comment break) into the
    generated driver source or make the size literal malformed.
    """
    source = data.get("source")
    if not isinstance(source, dict):
        raise GenerationError("source is not an object")
    sha256 = source.get("sha256")
    if not isinstance(sha256, str) or SHA256_RE.fullmatch(sha256) is None:
        raise GenerationError(
            f"source.sha256 is not 64 lowercase hex digits: {sha256!r}")
    size = require_u32(source.get("size"), "source.size")
    return sha256, size


def handler_number(symbol: object) -> int:
    """The number in `_nv<number>rm`; 0 for a missing (null) entry."""
    if symbol is None:
        return 0
    if not isinstance(symbol, str):
        raise GenerationError(f"handler is not a string or null: {symbol!r}")
    match = HANDLER_RE.match(symbol)
    if match is None:
        raise GenerationError(f"handler {symbol!r} is not _nv<number>rm")
    return int(match.group(1))


def load_catalogue(path: pathlib.Path) -> tuple[dict, str, str]:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise GenerationError(f"{path}: invalid JSON: {exc}") from exc
    for key in ("source", "layout", "resource_list", "counts", "classes"):
        if key not in data:
            raise GenerationError(f"{path}: missing top-level key {key!r}")
    counts = data["counts"]
    for key, want in EXPECTED_COUNTS.items():
        got = counts.get(key)
        if got != want:
            raise GenerationError(f"counts[{key!r}] = {got}, expected {want}")
    source_identity(data)
    return data, digest, raw.decode("utf-8", "replace")


def classes_of(data: dict) -> list[dict]:
    classes = data["classes"]
    if len(classes) != EXPECTED_COUNTS["internal_class_definitions"]:
        raise GenerationError(
            f"{len(classes)} classes, expected "
            f"{EXPECTED_COUNTS['internal_class_definitions']}")
    seen_internal: set[int] = set()
    for cls in classes:
        for key in ("internal_class_id", "class_def_offset", "object_size",
                    "external_class_ids", "create", "destructor", "ancestors",
                    "exported_methods"):
            if key not in cls:
                raise GenerationError(f"class missing {key!r}: {cls!r}")
        iid = cls["internal_class_id"]
        if iid in seen_internal:
            raise GenerationError(f"duplicate internal class id {iid:#x}")
        seen_internal.add(iid)
    return classes


def build_tables(data: dict) -> dict:
    """Flatten JSON classes into sorted tables with stable indexes."""
    classes = classes_of(data)
    sorted_classes = sorted(classes, key=lambda c: c["internal_class_id"])

    methods: list[dict] = []
    class_rows: list[dict] = []
    external_rows: list[tuple[int, int]] = []
    seen_ids: set[int] = set()
    seen_external: set[int] = set()

    for class_index, cls in enumerate(sorted_classes):
        first_method = len(methods)
        own = sorted(cls["exported_methods"], key=lambda m: m["id"])
        for method in own:
            for key in ("id", "flags", "access", "parameter_size",
                        "handler", "handler_address"):
                if key not in method:
                    raise GenerationError(
                        f"method missing {key!r} in class "
                        f"{cls['internal_class_id']:#x}: {method!r}")
            mid = method["id"]
            if mid in seen_ids:
                raise GenerationError(f"duplicate method id {mid:#x}")
            seen_ids.add(mid)
            if not 0 < mid < 0xFFFFFFFF:
                raise GenerationError(f"invalid method id {mid:#x}")
            if method["access"] > 0xFFFF:
                raise GenerationError(f"invalid access right {method['access']}")
            if method["parameter_size"] > 0x100000:
                raise GenerationError(
                    f"invalid parameter size {method['parameter_size']}")
            methods.append({
                "class": cls["internal_class_id"],
                "id": mid,
                "flags": method["flags"],
                "access_right": method["access"],
                "param_size": method["parameter_size"],
                "handler": handler_number(method["handler"]),
                "handler_address": method["handler_address"],
            })
        count = len(methods) - first_method
        if count > 0xFFFF:
            raise GenerationError("class method count does not fit u16")
        for ext in cls["external_class_ids"]:
            if ext in seen_external:
                raise GenerationError(f"duplicate external class id {ext:#x}")
            seen_external.add(ext)
            external_rows.append((ext, class_index))
        class_rows.append({
            "internal_class_id": cls["internal_class_id"],
            "class_def_offset": cls["class_def_offset"],
            "object_size": cls["object_size"],
            "create": handler_number(cls["create"]),
            "destructor": handler_number(cls["destructor"]),
            "external_ids": list(cls["external_class_ids"]),
            "ancestors": list(cls["ancestors"]),
            "first_method": first_method,
            "method_count": count,
        })

    if len(methods) != EXPECTED_COUNTS["exported_methods"]:
        raise GenerationError(
            f"{len(methods)} methods, expected "
            f"{EXPECTED_COUNTS['exported_methods']}")
    if len(seen_ids) != EXPECTED_COUNTS["distinct_method_ids"]:
        raise GenerationError(
            f"{len(seen_ids)} distinct ids, expected "
            f"{EXPECTED_COUNTS['distinct_method_ids']}")
    exporters = sum(1 for row in class_rows if row["method_count"] > 0)
    if exporters != EXPECTED_COUNTS["exporting_class_definitions"]:
        raise GenerationError(
            f"{exporters} exporting classes, expected "
            f"{EXPECTED_COUNTS['exporting_class_definitions']}")
    if len(external_rows) != EXPECTED_COUNTS["resource_records"]:
        raise GenerationError(
            f"{len(external_rows)} external class ids, expected "
            f"{EXPECTED_COUNTS['resource_records']}")
    if len(methods) > 0xFFFF:
        raise GenerationError("method table does not fit u16 indices")

    external_rows.sort()
    by_id = sorted(range(len(methods)), key=lambda i: methods[i]["id"])
    return {
        "classes": class_rows,
        "methods": methods,
        "external": external_rows,
        "by_id": by_id,
    }


def rust_u32_list(values: list[int]) -> str:
    if not values:
        return "&[]"
    return "&[" + ", ".join(f"0x{v:x}" for v in values) + "]"


def render(data: dict, input_sha256: str) -> str:
    tables = build_tables(data)
    classes = tables["classes"]
    methods = tables["methods"]
    external = tables["external"]
    by_id = tables["by_id"]
    source_sha256, source_size = source_identity(data)

    lines: list[str] = []
    add = lines.append

    add("// Generated by tools/generate_kepler470_rm_tables.py; do not edit")
    add("//! Offline metadata of the NVIDIA 470.256.02 RM-control catalogue: 108")
    add("//! internal NVOC class definitions and 1,633 exported control methods.")
    add("//!")
    add("//! The data is decoded from the proprietary 470.256.02 `nvidia.ko` by")
    add("//! `analysis/closed-driver-470/tools/decode_rmapi_tables.py` and committed as")
    add("//! `analysis/closed-driver-470/evidence/Kepler470RmControlCatalogue.json`;")
    add(f"//! that JSON has SHA-256 `{input_sha256}` and the decoded `nvidia.ko` has")
    add(f"//! SHA-256 `{source_sha256}` ({source_size} bytes).")
    add("//!")
    add("//! Regenerate with `python3 tools/generate_kepler470_rm_tables.py`;")
    add("//! `--check` compares the committed file against a fresh render and needs")
    add("//! no proprietary binary.")
    add("//!")
    add("//! Field notes (470 evidence, see the generator docstring for the function")
    add("//! addresses and the 16-symbol Craft Anything / readelf sample table):")
    add("//! * `handler` is the numeric part of the original symbol `_nv<handler>rm`,")
    add("//!   matching the 580 `ControlMethod::handler` convention; `handler_address`")
    add("//!   is that handler's `.text` offset in 470's `nvidia.ko`.")
    add("//! * `flags` is the 470 `RMCTRL_FLAGS_*` word: `0x4` PRIVILEGED, `0x10`")
    add("//!   NON_PRIVILEGED and `0x400` INTERNAL (470 differs from 580's 0x4/0x8/0x80).")
    add("//! * `access_right` is 0 on 1,628 methods and 2 (`RS_ACCESS_NICE`) on five.")
    add("//! * A method ID is a full 32-bit command; its upper 16 bits are usually one")
    add("//!   of the owning class's external aliases but not always (e.g. 0x506f0105),")
    add("//!   so lookup uses the object's class plus the full method ID (`_nv032740rm`).")
    add("")
    add("/// SHA-256 of the input `Kepler470RmControlCatalogue.json`.")
    add("pub const INPUT_JSON_SHA256: &str =")
    add(f"    \"{input_sha256}\";")
    add("")
    add("/// SHA-256 of the 470.256.02 `nvidia.ko` the catalogue was decoded from.")
    add("pub const SOURCE_KO_SHA256: &str =")
    add(f"    \"{source_sha256}\";")
    add("")
    add("/// Size in bytes of that `nvidia.ko`.")
    add(f"pub const SOURCE_KO_SIZE: u32 = {source_size};")
    add("")
    add("/// One `NVOC_EXPORTED_METHOD_DEF` of the 470.256.02 RM control catalogue.")
    add("#[derive(Clone, Copy, Debug, PartialEq, Eq)]")
    add("pub struct Kepler470ControlMethod {")
    add("    /// Internal NVOC class ID whose export table holds this method.")
    add("    pub class: u32,")
    add("    /// Full 32-bit method ID (`NV_ESC_RM_CONTROL` command word).")
    add("    pub id: u32,")
    add("    /// `NVOC_EXPORTED_METHOD_DEF.flags` (470 bit layout).")
    add("    pub flags: u32,")
    add("    /// `NVOC_EXPORTED_METHOD_DEF.accessRight` (`0` or `2` = RS_ACCESS_NICE).")
    add("    pub access_right: u32,")
    add("    /// Exported parameter-block size in bytes (`0`: no fixed size).")
    add("    pub param_size: u32,")
    add("    /// Numeric part of the handler symbol `_nv<handler>rm`.")
    add("    pub handler: u32,")
    add("    /// Handler `.text` offset in the 470.256.02 `nvidia.ko`.")
    add("    pub handler_address: u32,")
    add("}")
    add("")
    add("const fn m(")
    add("    class: u32,")
    add("    id: u32,")
    add("    flags: u32,")
    add("    access_right: u32,")
    add("    param_size: u32,")
    add("    handler: u32,")
    add("    handler_address: u32,")
    add(") -> Kepler470ControlMethod {")
    add("    Kepler470ControlMethod {")
    add("        class,")
    add("        id,")
    add("        flags,")
    add("        access_right,")
    add("        param_size,")
    add("        handler,")
    add("        handler_address,")
    add("    }")
    add("}")
    add("")
    add("/// One internal NVOC class definition and its cast-chain ancestry.")
    add("#[derive(Clone, Copy, Debug, PartialEq, Eq)]")
    add("pub struct Kepler470Class {")
    add("    /// Internal NVOC class ID (`NVOC_CLASS_DEF +0x4`).")
    add("    pub internal_class_id: u32,")
    add("    /// `.rodata` offset of the `NVOC_CLASS_DEF` in 470's `nvidia.ko`.")
    add("    pub class_def_offset: u32,")
    add("    /// `objectSize` (`NVOC_CLASS_DEF +0x0`).")
    add("    pub object_size: u32,")
    add("    /// Numeric part of the create handler `_nv<create>rm`; 0 when none.")
    add("    pub create: u32,")
    add("    /// Numeric part of the destructor `_nv<destructor>rm`; 0 when none.")
    add("    pub destructor: u32,")
    add("    /// External class IDs (generation aliases) of this definition.")
    add("    pub external_ids: &'static [u32],")
    add("    /// NVOC cast-chain ancestors, nearest first (cast-table order).")
    add("    pub ancestors: &'static [u32],")
    add("    /// Index of this class's first exported method in [`METHODS`].")
    add("    pub first_method: u16,")
    add("    /// Number of this class's exported methods in [`METHODS`].")
    add("    pub method_count: u16,")
    add("}")
    add("")
    add("const fn c(")
    add("    internal_class_id: u32,")
    add("    class_def_offset: u32,")
    add("    object_size: u32,")
    add("    create: u32,")
    add("    destructor: u32,")
    add("    external_ids: &'static [u32],")
    add("    ancestors: &'static [u32],")
    add("    first_method: u16,")
    add("    method_count: u16,")
    add(") -> Kepler470Class {")
    add("    Kepler470Class {")
    add("        internal_class_id,")
    add("        class_def_offset,")
    add("        object_size,")
    add("        create,")
    add("        destructor,")
    add("        external_ids,")
    add("        ancestors,")
    add("        first_method,")
    add("        method_count,")
    add("    }")
    add("}")
    add("")
    add("/// Exported methods grouped by internal class; IDs within a class are sorted.")
    add("#[rustfmt::skip]")
    add(f"pub static METHODS: [Kepler470ControlMethod; {len(methods)}] = [")
    for row in methods:
        add(f"    m(0x{row['class']:x}, 0x{row['id']:x}, 0x{row['flags']:x}, "
            f"{row['access_right']}, {row['param_size']}, {row['handler']}, "
            f"0x{row['handler_address']:x}),")
    add("];")
    add("")
    add("/// Internal classes sorted by `internal_class_id`.")
    add("#[rustfmt::skip]")
    add(f"pub static CLASSES: [Kepler470Class; {len(classes)}] = [")
    for row in classes:
        add(f"    c(0x{row['internal_class_id']:x}, 0x{row['class_def_offset']:x}, "
            f"0x{row['object_size']:x}, {row['create']}, {row['destructor']}, "
            f"{rust_u32_list(row['external_ids'])}, "
            f"{rust_u32_list(row['ancestors'])}, "
            f"{row['first_method']}, {row['method_count']}),")
    add("];")
    add("")
    add("/// `(external class ID, index into CLASSES)`, sorted by external class ID.")
    add("#[rustfmt::skip]")
    add(f"pub static EXTERNAL_CLASSES: [(u32, u16); {len(external)}] = [")
    chunk = 4
    for start in range(0, len(external), chunk):
        part = ", ".join(f"(0x{ext:x}, {idx})" for ext, idx in external[start:start + chunk])
        add(f"    {part},")
    add("];")
    add("")
    add("/// Indices into METHODS sorted by method ID (1,633 distinct IDs).")
    add("#[rustfmt::skip]")
    add(f"pub static BY_ID: [u16; {len(by_id)}] = [")
    chunk = 12
    for start in range(0, len(by_id), chunk):
        part = ", ".join(str(i) for i in by_id[start:start + chunk])
        add(f"    {part},")
    add("];")
    add("")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=pathlib.Path, default=DEFAULT_INPUT,
                        help="Kepler470RmControlCatalogue.json")
    parser.add_argument("--output", type=pathlib.Path, default=DEFAULT_OUTPUT,
                        help="generated Rust file")
    parser.add_argument("--check", action="store_true",
                        help="compare the generated text with --output; exit 1 on drift")
    args = parser.parse_args(argv)

    try:
        data, digest, _raw = load_catalogue(args.input)
        text = render(data, digest)
    except GenerationError as exc:
        print(f"generate_kepler470_rm_tables: {exc}", file=sys.stderr)
        return 2

    if args.check:
        if not args.output.is_file():
            print(f"missing generated file: {args.output}", file=sys.stderr)
            return 1
        current = args.output.read_text(encoding="utf-8")
        if current != text:
            print(f"{args.output} is out of date; run: "
                  f"python3 tools/generate_kepler470_rm_tables.py", file=sys.stderr)
            return 1
        print(f"{args.output}: up to date (input {digest})")
        return 0

    args.output.write_text(text, encoding="utf-8")
    counts = data["counts"]
    print(f"wrote {args.output}: {len(data['classes'])} classes, "
          f"{counts['exported_methods']} methods, input {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
