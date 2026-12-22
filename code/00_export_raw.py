"""Write every transcribed source series (src_*.py) to data/raw/ as CSV, one file per series.
The src_*.py modules hold the values exactly as read from each source; nothing is interpolated."""
import os, sys, numbers
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import ROOT
import pandas as pd
import src_fred_core, src_india_core, src_extra, src_new
OUT = os.path.join(ROOT, 'data', 'raw'); os.makedirs(OUT, exist_ok=True)
def rows(obj):
    if isinstance(obj, str):
        out = []
        for t in obj.split():
            if '=' in t:
                k, v = t.split('=', 1); out.append((k, None if v == 'nan' else float(v)))
        return out if out else None
    if isinstance(obj, dict):
        out = []
        for k, v in obj.items():
            if isinstance(v, (list, tuple)) and all(isinstance(x, numbers.Number) or x is None for x in v) and isinstance(k, int):
                out += [(f'{k}-{i + 1:02d}', x) for i, x in enumerate(v)]
            elif isinstance(v, numbers.Number) or v is None:
                out.append((str(k), v))
            else:
                return None
        return out
    if isinstance(obj, (list, tuple)) and obj and all(isinstance(x, (list, tuple)) and len(x) == 2 for x in obj):
        return [(str(a), b) for a, b in obj]
    return None
n = 0
for mod in [src_fred_core, src_india_core, src_extra, src_new]:
    for name in dir(mod):
        if name.startswith('_') or not name.isupper(): continue
        r = rows(getattr(mod, name))
        if not r: continue
        pd.DataFrame(r, columns=['period', 'value']).to_csv(os.path.join(OUT, f'{mod.__name__}__{name}.csv'), index=False); n += 1
print(f'{n} raw series written to data/raw/')
