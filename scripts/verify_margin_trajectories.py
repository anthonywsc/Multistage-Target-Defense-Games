"""Reproduce the 45 independent continuations in the clearance check."""
from pathlib import Path
import copy,json,math,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'research'))
import independent_recheck_20261127 as m


def main():
    base=copy.deepcopy(m.BEST)
    rows=[]
    for et in [1e-5,1e-4,1e-3]:
        b=copy.deepcopy(base)
        for z in [b['direct'],b['bypass']['state']]:
            z['c']=1+m.RC+et+1e-9
            z.update(m.state(z,b['rho'],et=et))
        b['H']=b['direct']['H']
        b['psi']=b['H']+m.DELTA
        b['p']=(b['rho']*np.array([math.cos(b['psi']),math.sin(b['psi'])])).tolist()
        st=b['bypass']['state']
        q=math.sqrt(st['d']**2+b['rho']**2-2*st['d']*b['rho']*math.cos(b['H']+2*m.DELTA-st['omega']))
        h=m.RE+m.RA-(q-st['L'])/m.BETA
        extra=max(0.,m.DELTA-math.acos(np.clip((h*h+m.RE*m.RE-m.RA*m.RA)/(2*h*m.RE),-1,1)))
        m.BEST=b
        m.P=np.array(b['p'])
        for phi in [.25*m.DELTA,.75*m.DELTA,-.5*extra,b['psi'],b['psi']+b['H']-.02]:
            z=b['bypass']['state'] if phi<0 else b['direct']
            rec=m.terminal(z,phi)
            m.predetection(rec)
            for mode in [0.,'outward','tangent']:
                ret=m.integrate(rec,mode)
                rows.append(dict(epsilon_T=et,phi=phi,mode=mode,**ret))
    out=dict(tests=len(rows),all_capture=all(x['event']=='capture' for x in rows),
        minimum_target_margin=min(x['target_margin'] for x in rows),rows=rows)
    assert out['tests']==45 and out['all_capture']
    (ROOT/'qa/margin_trajectory_checks.json').write_text(json.dumps(out,indent=2))
    print('45 clearance-check continuations captured.')


if __name__=='__main__':main()
