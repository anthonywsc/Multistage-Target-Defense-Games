"""Recompute the global upper bound while retaining the published feasible design."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'research'))
import adaptive_optimum as a
import interval_bounds as bounds

a.state_bounds=bounds.state_bounds
a.eta_upper=bounds.eta_upper
original_constants=a.constants
def outer_constants(s):
    k,lo,hi=original_constants(s)
    return k,lo-1e-12,hi+1e-12
a.constants=outer_constants
s=a.scene(v=.414,rt=.27,ra=.128,b=.116,m=1.135)
template=json.loads((ROOT/'research/blocked_template_optimization.json').read_text())
template['bounds'][2][0]-=1e-12
published=json.loads((ROOT/'qa/primary.json').read_text())
result=a.adaptive_global(s,template,tol=1.95e-4,max_radius_nodes=160,
    incumbent=published['best'],freeze_incumbent=True)
result.update(params=a.params(s),precision_digits=35,
    certificate_target='Published feasible two-template deployment',
    discarded_bounds_retained=True,uniform_witnesses_outward_rounded=True)
(ROOT/'qa/outward_interval_certificate_20261127.json').write_text(json.dumps(result,indent=2))
assert result['status']=='gap_reached'
assert result['upper']<=published['global_upper']
print('REVISION_CERTIFICATE',json.dumps({k:v for k,v in result.items() if k not in ['history','best']}),flush=True)
