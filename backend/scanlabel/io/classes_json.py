"""Class list documents (`classes.json` sidecars, schema of bim_bench/bim_truth/classes.json).
Unknown top-level and per-class keys are preserved."""
from __future__ import annotations

import json
import re
from pathlib import Path

HEX = re.compile(r"^#[0-9a-fA-F]{6}$")
PALETTE = ["#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6",
           "#bfef45", "#fabed4", "#469990", "#dcbeff", "#9a6324", "#fffac8", "#800000", "#aaffc3",
           "#808000", "#ffd8b1", "#000075", "#a9a9a9"]


def sidecar_candidates(src: str) -> list[Path]:
    p = Path(src)
    return [p.with_name(p.stem + ".classes.json"), p.with_name(p.stem + "_classes.json"), p.with_name("classes.json")]


def find_sidecar(src: str) -> dict | None:
    for c in sidecar_candidates(src):
        if c.is_file():
            try:
                doc = json.loads(c.read_text())
                validate(doc, 255)
                return doc
            except (ValueError, json.JSONDecodeError):
                continue
    return None


def validate(doc, max_id: int) -> dict:
    if not isinstance(doc, dict) or not isinstance(doc.get("classes"), list):
        raise ValueError("classes document needs a 'classes' list")
    seen = set()
    for c in doc["classes"]:
        if not isinstance(c, dict):
            raise ValueError("each class must be an object")
        cid = c.get("id")
        if not isinstance(cid, int) or isinstance(cid, bool) or not 0 <= cid <= max_id:
            raise ValueError(f"class id {cid!r} must be an integer in 0..{max_id}")
        if cid in seen:
            raise ValueError(f"duplicate class id {cid}")
        seen.add(cid)
        if not isinstance(c.get("name", ""), str):
            raise ValueError(f"class {cid}: name must be a string")
        if "color" in c and not (isinstance(c["color"], str) and HEX.match(c["color"])):
            raise ValueError(f"class {cid}: color must look like #rrggbb")
    return doc


def default_entry(cid: int) -> dict:
    return {"id": int(cid), "name": f"Class {cid}", "color": PALETTE[cid % len(PALETTE)]}


def build(present_ids, sidecar: dict | None, field: str) -> dict:
    """Class document for a new scene: the sidecar's (if any) plus generated entries for ids it lacks."""
    if sidecar:
        doc = json.loads(json.dumps(sidecar))
        doc.setdefault("version", 1)
    else:
        doc = {"version": 1, "field": field, "classes": []}
    have = {c["id"] for c in doc["classes"]}
    for cid in sorted(int(i) for i in present_ids):
        if cid not in have:
            doc["classes"].append(default_entry(cid))
    for c in doc["classes"]:
        c.setdefault("name", f"Class {c['id']}")
        c.setdefault("color", PALETTE[c["id"] % len(PALETTE)])
    doc["classes"].sort(key=lambda c: c["id"])
    return doc


def for_export(doc: dict) -> dict:
    out = json.loads(json.dumps(doc))
    out["field"] = "classification"
    out.setdefault("version", 1)
    return out
