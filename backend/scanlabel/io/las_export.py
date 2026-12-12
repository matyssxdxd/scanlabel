"""Export a scene to LAS with the edited classification.

LAS/LAZ sources are rewritten chunk by chunk from the source itself, so header, version, point format,
scale/offset, VLRs, EVLRs and extra bytes are kept, and only `classification` changes (deleted points are
dropped). E57/PLY sources become a new LAS file with exact coordinates re-read from the source.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import laspy
import numpy as np

from ..cache import layout
from . import classes_json
from .sources import chunk_size, open_source

UPGRADE_PF = {0: 6, 1: 6, 2: 7, 3: 7, 4: 6, 5: 7}


class ExportError(ValueError):
    pass


def default_path(meta: dict) -> str:
    p = Path(meta["source"]["path"])
    return str(p.with_name(p.stem + "_labeled.las"))


def source_changed(meta: dict) -> bool:
    s = meta["source"]
    try:
        st = os.stat(s["path"])
    except FileNotFoundError:
        return True
    return st.st_size != s["size"] or st.st_mtime != s["mtime"]


def _out_max_id(meta: dict, upgrade: bool) -> int:
    return 255 if upgrade else meta["max_class_id"]


def preflight(d: Path, upgrade: bool = False) -> dict:
    meta = layout.load_meta(d)
    n = meta["points"]
    cls = np.memmap(d / "class.bin", np.uint8, "r", shape=(n,))
    flags = np.memmap(d / "flags.bin", np.uint8, "r", shape=(n,))
    kept = (np.asarray(flags) & layout.DELETED) == 0
    counts = np.bincount(np.asarray(cls)[kept], minlength=256)
    used = np.flatnonzero(counts)
    max_id = _out_max_id(meta, upgrade)
    problems = []
    if source_changed(meta):
        problems.append({"code": "source_changed", "severity": "error", "ids": [],
                         "message": "The source file changed or is missing since it was opened; re-open it to export."})
    over = [int(i) for i in used if i > max_id]
    if over:
        problems.append({"code": "class_overflow", "severity": "error", "ids": over,
                         "message": f"Class ids {over} do not fit this file's point format (max {max_id}). "
                                    "Remap them, or export as LAS 1.4 (upgrade)."})
    if not kept.any():
        problems.append({"code": "no_points", "severity": "error", "ids": [], "message": "Every point is deleted."})
    doc = layout.read_json(d / "classes.json")
    known = {c["id"] for c in doc.get("classes", [])}
    undef = [int(i) for i in used if int(i) not in known]
    if undef:
        problems.append({"code": "undefined_class", "severity": "warning", "ids": undef,
                         "message": f"Class ids {undef} are used but not in the class list."})
    kept_n = int(kept.sum())
    return {
        "points_total": int(n), "points_kept": kept_n, "points_deleted": int(n - kept_n),
        "class_counts": [[int(i), int(counts[i])] for i in used],
        "max_class_id": max_id, "problems": problems, "default_path": default_path(meta),
        "can_upgrade": meta["max_class_id"] < 255, "source_changed": source_changed(meta),
    }


def _check_dst(meta: dict, dst: str, overwrite: bool) -> Path:
    if not dst.lower().endswith((".las", ".laz")):
        raise ExportError("the output must be a .las or .laz file")
    p = Path(dst).expanduser().absolute()
    src = Path(meta["source"]["path"])
    if p.resolve() == src.resolve() or (p.exists() and src.exists() and os.path.samefile(p, src)):
        raise ExportError("refusing to overwrite the source file; choose another name")
    if p.exists() and not overwrite:
        raise ExportError(f"{p} already exists")
    if not p.parent.is_dir():
        raise ExportError(f"folder {p.parent} does not exist")
    return p


def _source_order(d: Path, meta: dict):
    """class and keep arrays indexed by source point index (points not in the cache are not kept)."""
    n, n_src = meta["points"], meta["source"]["point_count"]
    perm = np.memmap(d / "perm.bin", np.uint32, "r", shape=(n,))
    cls = np.memmap(d / "class.bin", np.uint8, "r", shape=(n,))
    flags = np.memmap(d / "flags.bin", np.uint8, "r", shape=(n,))
    cls_src = np.zeros(n_src, np.uint8)
    keep_src = np.zeros(n_src, bool)
    step = 8_000_000
    for s in range(0, n, step):
        p = np.asarray(perm[s:s + step])
        cls_src[p] = cls[s:s + step]
        keep_src[p] = (np.asarray(flags[s:s + step]) & layout.DELETED) == 0
    return cls_src, keep_src


def export(d: Path, dst: str, overwrite: bool = False, upgrade: bool = False, write_classes: bool = True,
           progress=lambda stage, frac: None) -> dict:
    meta = layout.load_meta(d)
    out = _check_dst(meta, dst, overwrite)
    pre = preflight(d, upgrade)
    errors = [p for p in pre["problems"] if p["severity"] == "error"]
    if errors:
        raise ExportError("; ".join(p["message"] for p in errors))
    progress("Preparing", 0.02)
    cls_src, keep_src = _source_order(d, meta)
    part = out.with_name(out.name + ".part")
    try:
        if meta["source"]["format"] in ("las", "laz"):
            count = _export_las(meta, part, cls_src, keep_src, upgrade, progress)
        else:
            count = _export_new(meta, part, cls_src, keep_src, upgrade, progress)
        os.replace(part, out)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    classes_path = None
    if write_classes:
        doc = classes_json.for_export(layout.read_json(d / "classes.json"))
        cp = out.with_name(out.stem + ".classes.json")
        tmp = cp.with_name(cp.name + ".part")
        tmp.write_text(json.dumps(doc, indent=2))
        os.replace(tmp, cp)
        classes_path = str(cp)
    progress("Done", 1.0)
    return {"path": str(out), "points": int(count), "classes_path": classes_path}


def _upgrade_header(h: laspy.LasHeader) -> laspy.LasHeader:
    pf = UPGRADE_PF.get(h.point_format.id, h.point_format.id)
    nh = laspy.LasHeader(version="1.4", point_format=pf)
    for d in h.point_format.extra_dimensions:
        nh.add_extra_dim(laspy.ExtraBytesParams(name=d.name, type=d.dtype if d.num_elements == 1 else
                                                f"{d.num_elements}{np.dtype(d.dtype.base).str[1:]}",
                                                description=d.description or ""))
    nh.scales, nh.offsets = h.scales, h.offsets
    nh.system_identifier = h.system_identifier
    nh.generating_software = h.generating_software
    nh.file_source_id = h.file_source_id
    nh.global_encoding.gps_time_type = h.global_encoding.gps_time_type
    for v in h.vlrs:
        if type(v).__name__ != "ExtraBytesVlr":
            nh.vlrs.append(v)
    return nh


def _convert(pts, nh: laspy.LasHeader):
    """Point record in the upgraded point format, copied field by field."""
    rec = laspy.ScaleAwarePointRecord.zeros(len(pts), header=nh)
    have = set(pts.point_format.dimension_names)
    for name in rec.point_format.dimension_names:
        if name in have and name != "classification":
            rec[name] = pts[name]
    if "scan_angle_rank" in have:
        rec["scan_angle"] = np.round(np.asarray(pts["scan_angle_rank"], np.float64) / 0.006).astype(np.int16)
    return rec


def _export_las(meta, part: Path, cls_src, keep_src, upgrade, progress) -> int:
    src = meta["source"]["path"]
    n_src = meta["source"]["point_count"]
    written = 0
    with laspy.open(src) as r:
        h = r.header
        up = upgrade and h.point_format.id < 6
        oh = _upgrade_header(h) if up else h
        with laspy.open(str(part), mode="w", header=oh, do_compress=part.name.lower().endswith(".laz.part")) as w:
            i0 = 0
            for pts in r.chunk_iterator(chunk_size()):
                n = len(pts)
                keep = keep_src[i0:i0 + n]
                if keep.any():
                    o = pts[keep] if not keep.all() else pts
                    if up:
                        o = _convert(o, oh)
                    o.classification = cls_src[i0:i0 + n][keep]
                    w.write_points(o)
                    written += int(keep.sum())
                i0 += n
                progress("Writing", 0.05 + 0.93 * i0 / max(n_src, 1))
            evlrs = getattr(r, "evlrs", None)
            if evlrs and oh.version.minor >= 4:
                w.write_evlrs(evlrs)
    return written


def _export_new(meta, part: Path, cls_src, keep_src, upgrade, progress) -> int:
    src = open_source(meta["source"]["path"])
    has_rgb = meta["has_rgb"]
    pf = (7 if has_rgb else 6) if upgrade else (3 if has_rgb else 1)
    h = laspy.LasHeader(version="1.4" if upgrade else "1.2", point_format=pf)
    h.scales = [0.001] * 3
    h.offsets = np.floor(np.asarray(meta["center"]) + np.asarray(meta["bbox_min"]))
    h.generating_software = "scanlabel"
    imax = float(meta["source"].get("intensity_max", 0) or 0)
    if imax <= 1.0:
        isc = 65535.0
    elif imax <= 255:
        isc = 257.0
    elif imax <= 65535:
        isc = 1.0
    else:
        isc = 65535.0 / imax
    rgb_scale = 257 if meta["source"].get("rgb_max", 0) <= 255 else 1
    n_src = max(meta["source"]["point_count"], 1)
    written = 0
    with laspy.open(str(part), mode="w", header=h, do_compress=part.name.lower().endswith(".laz.part")) as w:
        for ch in src.chunks(chunk_size(), 1, labels=[], world=True):
            keep = keep_src[ch.idx]
            if keep.any():
                rec = laspy.ScaleAwarePointRecord.zeros(int(keep.sum()), header=h)
                W = ch.world[keep]
                rec.x, rec.y, rec.z = W[:, 0], W[:, 1], W[:, 2]
                rec.classification = cls_src[ch.idx[keep]]
                if ch.intensity is not None:
                    rec.intensity = np.clip(np.asarray(ch.intensity)[keep] * isc, 0, 65535).astype(np.uint16)
                if has_rgb and ch.rgb is not None:
                    c = np.clip(ch.rgb[keep].astype(np.int64) * rgb_scale, 0, 65535).astype(np.uint16)
                    rec.red, rec.green, rec.blue = c[:, 0], c[:, 1], c[:, 2]
                if ch.station is not None:
                    rec.point_source_id = ch.station[keep]
                w.write_points(rec)
                written += int(keep.sum())
            progress("Writing", 0.05 + 0.93 * (ch.start + ch.n) / n_src)
    return written
