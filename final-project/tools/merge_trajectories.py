#!/usr/bin/env python3
"""Merge examples without replacing the recorded initial set."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--site',type=Path,required=True);p.add_argument('extra',type=Path);a=p.parse_args()
file=a.site/'assets/trajectory-data.js';prefix='window.KWB_TRAJECTORIES = '
old=file.read_text().strip();assert old.startswith(prefix)
d=json.loads(old[len(prefix):].rstrip(';'));new=json.loads(a.extra.read_text());assert d['schema']==new['schema']==1
by_seed={x['seed']:x for x in d['examples']};by_seed.update({x['seed']:x for x in new['examples']});d['examples']=list(by_seed.values());
if d.get('provenance')!=new.get('provenance'):d['provenance']=d.get('provenance','')+' Additional traces: '+new.get('provenance','')
# Prefer an actual adaptive abandonment in the first visible example, if available.
def rejected(e):return any('movement' in m['label'].lower() and any('ABANDON' in f.get('event','') for f in m['frames']) for m in e['methods'])
d['examples'].sort(key=lambda e:(not rejected(e),e['seed']));payload=json.dumps(d,separators=(',',':'),allow_nan=False);file.write_text(prefix+payload+';\n');(file.parent/'trajectories.json').write_text(payload);print('Examples:',len(d['examples']),'with adaptive abandonment:',sum(rejected(e) for e in d['examples']))
