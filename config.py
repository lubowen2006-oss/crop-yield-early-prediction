# -*- coding: utf-8 -*-
"""Shared path configuration.

Every script in this repository imports its roots from here, so no absolute path
is hard-coded anywhere else.  Override by environment variables if your layout
differs from the default (all roots are created on import if missing).

    CROP_YIELD_WORK_ROOT  ->  repository root (holds ``output/`` and ``temp/``)
    CROP_YIELD_DATA_ROOT  ->  root of the ACYD data tree (default ``<repo>/data/acyd``)
    CROP_YIELD_OUT_DIR    ->  where result JSON/CSV/PNG are written
    CROP_YIELD_TEMP_DIR   ->  scratch space for intermediate artefacts
"""
import os

_HERE = os.path.dirname(os.path.abspath(__file__))

WORK_ROOT = os.environ.get("CROP_YIELD_WORK_ROOT", _HERE)
DATA_ROOT = os.environ.get("CROP_YIELD_DATA_ROOT", os.path.join(_HERE, "data", "acyd"))
OUT_DIR   = os.environ.get("CROP_YIELD_OUT_DIR",   os.path.join(WORK_ROOT, "output"))
TEMP_DIR  = os.environ.get("CROP_YIELD_TEMP_DIR",  os.path.join(WORK_ROOT, "temp"))
PROC_DIR  = os.path.join(DATA_ROOT, "processed")

for _d in (OUT_DIR, TEMP_DIR, PROC_DIR):
    os.makedirs(_d, exist_ok=True)
