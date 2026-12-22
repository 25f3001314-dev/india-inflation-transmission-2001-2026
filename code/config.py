"""Paths used by every script. Everything is relative to the repository root."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKDIR = os.path.join(ROOT, 'build', 'work') + os.sep      # intermediate pickles (not committed)
OUTDIR = os.path.join(ROOT, 'outputs') + os.sep            # all results
os.makedirs(WORKDIR, exist_ok=True)
for d in ['audit', 'stats', 'graphs', 'pairwise/stats', 'pairwise/graphs', 'unified/stats', 'unified/graphs', 'scenarios/stats', 'scenarios/graphs', 'policy/stats', 'policy/graphs']:
    os.makedirs(os.path.join(OUTDIR, d), exist_ok=True)
os.makedirs(os.path.join(ROOT, 'data', 'clean'), exist_ok=True)
