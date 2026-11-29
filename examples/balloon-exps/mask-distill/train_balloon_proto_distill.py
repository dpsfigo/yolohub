#!/usr/bin/env python3
"""Launcher: student training must run from the isolated worktree so ultralytics imports that tree."""
import runpy
import sys
from pathlib import Path

SCRIPT = Path("/Users/figo/cv/yolohub-mask-distill/train_balloon_proto_distill.py")
sys.argv[0] = str(SCRIPT)
runpy.run_path(str(SCRIPT), run_name="__main__")
