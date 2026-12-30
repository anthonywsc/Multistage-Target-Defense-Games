"""Independent checks supporting the proposed annotation revisions.

The manuscript and its original outputs are opened read-only.
Four Cartesian coordinates are integrated independently from the manuscript's
attacker-coordinate and scalar-separation implementation.
"""
from pathlib import Path
import json
import math
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp

sys.stdout.reconfigure(encoding='utf-8')
PAPER = Path(__file__).resolve().parents[1]
OUT = PAPER/'qa'
DATA = json.loads((PAPER/'qa/primary.json').read_text())
BLOCKED = json.loads((PAPER/'research/round3_obstructed_trajectories.json').read_text())
BEST = DATA['best']
R0, S, VA, VD, RA, M, B = 1., 1.27, .414, 1., .128, 1.135, .116
BETA = VD/VA
K = RA/(BETA*BETA-1)
RC = BETA*K
A = R0-BETA*RA/(BETA+1)
RE = math.hypot(M, B)
DELTA = math.atan2(B, M)
P = np.array(BEST['p'])


def state(z, rho, et=1e-4, eo=1e-5, ep=1e-6, ef=1e-6):
    c, eta = z['c'], z['eta']
    radius = math.sqrt(c*c-K*K*math.sin(eta)**2)-K*math.cos(eta)
    d = math.hypot(radius-RA*math.cos(eta), RA*math.sin(eta))
    omega = math.atan2(RA*math.sin(eta), radius-RA*math.cos(eta))
    ell = BETA*(S-radius)
    theta = math.acos(np.clip((d*d+rho*rho-ell*ell)/(2*d*rho), -1, 1))
    margins = dict(target=c-RC-R0-et, surveillance=S-c-RC,
        obstacle_disk=M-c-RC-eo, endpoint=M-max(rho,d)-RA-ep,
        waiting=radius-rho-RA-ep, projection=radius*math.cos(eta)-rho-RA-ep,
        connected=theta-omega, angular=math.pi/2-omega-2*DELTA-ef)
    return dict(R=radius, d=d, omega=omega, L=ell, theta=theta,
                H=theta+omega, margins=margins)


def terminal(z, phi):
    gamma = math.copysign(DELTA, phi) if abs(phi) < DELTA else phi
    diff = (BEST['psi']-gamma+math.pi)%(2*math.pi)-math.pi
    sign = 1 if diff >= 0 else -1
    st = state(z, BEST['rho'])
    e = np.array([math.cos(gamma-sign*z['eta']), math.sin(gamma-sign*z['eta'])])
    attacker = st['R']*np.array([math.cos(gamma), math.sin(gamma)])
    defender = attacker-RA*e
    extra = 0.
    if abs(phi) < DELTA:
        alpha = DELTA-abs(phi)
        sensed_radius = RE*math.cos(alpha)+math.sqrt(RA*RA-RE*RE*math.sin(alpha)**2)
        extra = RE+RA-sensed_radius
    event_time = (S-st['R']+extra)/VA
    wait = event_time-np.linalg.norm(defender-P)/VD
    assert wait >= -1e-10
    return dict(A=attacker, D=defender, e=e, T=event_time, wait=wait, phi=phi)


def route(phi):
    u = np.array([math.cos(phi), math.sin(phi)])
    if abs(phi) >= DELTA:
        pts = np.array([S*u, R0*u])
    else:
        end = np.array([M, math.copysign(B, phi)])
        dot = end@u
        r = dot+math.sqrt(RA*RA-RE*RE+dot*dot)
        gamma = math.copysign(DELTA, phi)
        pts = np.array([S*u, r*u, end, R0*np.array([math.cos(gamma), math.sin(gamma)])])
    ts = np.r_[0., np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))/VA]
    return pts, ts


def interpolate(pts, ts, t):
    j = max(0, min(len(ts)-2, np.searchsorted(ts,t,side='right')-1))
    return pts[j]+(t-ts[j])/(ts[j+1]-ts[j])*(pts[j+1]-pts[j])


def predetection(rec, common=False):
    pts, ts = route(rec['phi'])
    if common:
        y = np.array(DATA['common']['y'])
        tep = DATA['common']['tep']
        arrive = np.linalg.norm(y-P)/VD
        depart = rec['T']-np.linalg.norm(rec['D']-y)/VD
        def defender(t):
            if t < tep:
                return P+min(1.,t/arrive)*(y-P)
            return y+max(0.,(t-depart)/(rec['T']-depart))*(rec['D']-y)
        breaks = [0., arrive, tep, depart, rec['T']]
    else:
        def defender(t):
            return P+max(0.,t-rec['wait'])/(rec['T']-rec['wait'])*(rec['D']-P)
        breaks = [0., rec['wait'], rec['T']]
    breaks = sorted(set(breaks+[float(t) for t in ts if 0<t<rec['T']]))
    gaps = []
    for t0,t1 in zip(breaks[:-1],breaks[1:]):
        q0 = interpolate(pts,ts,t0)-defender(t0)
        q1 = interpolate(pts,ts,t1)-defender(t1)
        dv = q1-q0
        s = np.clip(-q0@dv/max(dv@dv,1e-50),0,1)
        gaps.append(float(np.linalg.norm(q0+s*dv)-RA))
    assert min(gaps) >= -1e-9
    assert np.linalg.norm(interpolate(pts,ts,rec['T'])-rec['A']) < 1e-9
    assert np.linalg.norm(defender(rec['T'])-rec['D']) < 1e-9
    return min(gaps)


def integrate(rec, mode, tol=1e-10):
    initial_a, initial_d, e = rec['A'],rec['D'],rec['e']
    center = (BETA*BETA*initial_a-initial_d)/(BETA*BETA-1)
    fixed_target = R0*center/np.linalg.norm(center)
    def rhs(t,x):
        a = x[:2]
        if isinstance(mode,(int,float)):
            ang = math.atan2(-initial_a[1],-initial_a[0])+math.radians(mode)
        elif mode == 'inward': ang = math.atan2(-a[1],-a[0])
        elif mode == 'outward': ang = math.atan2(a[1],a[0])
        elif mode == 'tangent': ang = math.atan2(a[1],a[0])+math.pi/2
        elif mode == 'switching': ang = rec['phi']+(math.pi if int(t/.013)%2 else 0)
        elif mode == 'oscillating': ang = rec['phi']+2.3*math.sin(31*t)+.8*math.sin(57*t)
        elif mode == 'closest_target': ang = math.atan2(fixed_target[1]-initial_a[1],fixed_target[0]-initial_a[0])
        else: raise ValueError(mode)
        u = np.array([math.cos(ang), math.sin(ang)])
        zeta = e@u
        lam = math.sqrt(1-BETA**-2+(zeta/BETA)**2)-zeta/BETA
        return np.r_[VA*u, VA*u+VD*lam*e]
    def capture(t,x): return float(e@(x[:2]-x[2:]))
    def target(t,x): return np.linalg.norm(x[:2])-R0
    def escape(t,x): return S-np.linalg.norm(x[:2])
    for f in [capture,target,escape]:
        f.terminal = True
        f.direction = -1
    sol = solve_ivp(rhs,(0,RA/(VD-VA)*1.01),np.r_[initial_a,initial_d],
        rtol=tol,atol=tol*.01,max_step=.0008,dense_output=True,
        events=[capture,target,escape])
    event = next((name for name,t in zip(['capture','target','escape'],sol.t_events) if len(t)),'timeout')
    ts = np.linspace(0,sol.t[-1],801)
    xy = sol.sol(ts).T
    centers = (BETA*BETA*xy[:,:2]-xy[:,2:])/(BETA*BETA-1)
    radii = BETA*np.linalg.norm(xy[:,:2]-xy[:,2:],axis=1)/(BETA*BETA-1)
    radial = np.linalg.norm(xy[:,:2],axis=1)
    result = dict(event=event,duration=float(sol.t[-1]),
        separation=float(np.linalg.norm(xy[-1,:2]-xy[-1,2:])),
        target_margin=float(radial.min()-R0),surveillance_margin=float(S-radial.max()),
        nesting_residual=float(np.max(np.linalg.norm(centers-center,axis=1)+radii-RC)),
        obstacle_halfplane_margin=float(M-max(xy[:,0].max(),xy[:,2].max())))
    assert event=='capture'
    assert result['duration'] <= RA/(VD-VA)+1e-8
    assert result['target_margin'] > 0 and result['surveillance_margin'] > 0
    assert result['obstacle_halfplane_margin'] > 0
    return result


def coverage_checks():
    st = state(BEST['direct'],BEST['rho'])
    bt = state(BEST['bypass']['state'],BEST['rho'])
    grids=[]
    for n in [3600,14400,57600]:
        ph = -math.pi+(np.arange(n)+.5)*2*math.pi/n
        d = np.minimum.reduce([np.sqrt(np.maximum(0,st['d']**2+BEST['rho']**2-2*st['d']*BEST['rho']*np.cos(BEST['psi']-ph-j*st['omega']))) for j in [-1,1]])
        covered = (abs(ph)>=DELTA)&(d<=st['L'])
        for j,z in [(-1,bt),(1,st)]:
            ids = (ph*j>0)&(abs(ph)<DELTA)
            q = min(math.sqrt(z['d']**2+BEST['rho']**2-2*z['d']*BEST['rho']*math.cos(BEST['psi']-j*DELTA-sign*z['omega'])) for sign in [-1,1])
            al = DELTA-abs(ph[ids])
            ds = RE*np.cos(al)+np.sqrt(RA*RA-RE*RE*np.sin(al)**2)
            covered[ids] = q<=z['L']+BETA*(RE+RA-ds)
        val = float(covered.mean()*2*math.pi)
        error = abs(val-BEST['W'])
        assert error<=8*math.pi/n
        grids.append(dict(n=n,W=val,absolute_error=error,relative_error=error/BEST['W'],cell_bound=8*math.pi/n))
    return grids


def margin_sensitivity():
    rows=[]
    def endpoint(q,ell):
        max_extra = BETA*(RE-M+RA-math.sqrt(RA*RA-B*B))
        if q<=ell:return DELTA
        if q>=ell+max_extra:return 0.
        h=RE+RA-(q-ell)/BETA
        return max(0.,DELTA-math.acos(np.clip((h*h+RE*RE-RA*RA)/(2*h*RE),-1,1)))
    for et in [1e-5,1e-4,1e-3]:
        zd=dict(BEST['direct']);zb=dict(BEST['bypass']['state'])
        zd['c']=zb['c']=R0+RC+et+1e-9
        x=state(zd,BEST['rho'],et=et);y=state(zb,BEST['rho'],et=et)
        assert min(x['margins'].values())>=-1e-12
        assert min(y['margins'].values())>=-1e-12
        psi=x['H']+DELTA
        q=math.sqrt(y['d']**2+BEST['rho']**2-2*y['d']*BEST['rho']*math.cos(x['H']+2*DELTA-y['omega']))
        W=2*x['H']+DELTA+endpoint(q,y['L'])
        rows.append(dict(epsilon_T=et,rho=BEST['rho'],psi_degrees=math.degrees(psi),coverage_percent=100*W/(2*math.pi),
            interpretation='Feasible adjusted design with fixed radius and tilt angles, not a fresh global optimum'))
    return rows


def parameter_sweep_checks():
    data=json.loads((PAPER/'qa/sweep.json').read_text())
    checks=[]
    for row in data['rows']:
        beta=1/row['va'];b=row['length']/2;re=math.hypot(M,b)
        delta=math.atan2(b,M);k=RA/(beta*beta-1);rc=beta*k
        a=1-beta*RA/(beta+1)
        ell0=beta*(S-a-RA)
        max_extra=beta*(re-M+RA-math.sqrt(RA*RA-b*b))
        z=row['new'];rho=z['rho'];states=[]
        for template in [z['direct'],z['bypass']['state']]:
            c,eta=template['c'],template['eta']
            r=math.sqrt(c*c-k*k*math.sin(eta)**2)-k*math.cos(eta)
            d=math.hypot(r-RA*math.cos(eta),RA*math.sin(eta))
            w=math.atan2(RA*math.sin(eta),r-RA*math.cos(eta))
            ell=beta*(S-r)
            th=math.acos(np.clip((d*d+rho*rho-ell*ell)/(2*d*rho),-1,1))
            vals=[c-rc-1-1e-4,S-c-rc,M-c-rc-1e-5,
                M-max(rho,d)-RA-1e-6,r-rho-RA-1e-6,
                r*math.cos(eta)-rho-RA-1e-6,th-w,
                math.pi/2-w-2*delta-1e-6,a-rho]
            assert min(vals)>-2e-11
            states.append(dict(d=d,w=w,L=ell,H=th+w))
        assert 0<ell0<ell0+max_extra<a
        assert re+RA<=S and b<RA and delta<math.pi/6
        assert 3*(M*M-b*b)>=4*RA*RA+RA**3/M
        direct,bypass=states
        q=math.sqrt(bypass['d']**2+rho*rho-2*bypass['d']*rho*math.cos(direct['H']+2*delta-bypass['w']))
        if q<=bypass['L']:e=delta
        elif q>=bypass['L']+max_extra:e=0.
        else:
            h=re+RA-(q-bypass['L'])/beta
            e=delta-math.acos(np.clip((h*h+re*re-RA*RA)/(2*h*re),-1,1))
        W=2*direct['H']+delta+e
        err=abs(W-z['W'])
        assert err<1e-10
        checks.append(dict(V_A=row['va'],obstacle_length=row['length'],coverage_error=err))
    return checks


def main():
    start=time.monotonic()
    ell0=BETA*(S-A-RA)
    max0=ell0+BETA*(RE-M+RA-math.sqrt(RA*RA-B*B))
    geometry=dict(a=A,ell0=ell0,M0=max0,delta=DELTA,
        sensing_length_margin=RA-B,sensing_outer_margin=S-RE-RA,
        maximum_distance_margin=A-max0,
        curvature_margin=3*(M*M-B*B)-4*RA*RA-RA**3/M,
        initial_sensing_margin=S-A-RA,
        direct=state(BEST['direct'],BEST['rho']),
        bypass=state(BEST['bypass']['state'],BEST['rho']))
    assert 0<ell0<max0<A and DELTA<math.pi/6
    for key in ['direct','bypass']:
        assert min(geometry[key]['margins'].values())>=-1e-12
    zetas=np.linspace(-1,1,100001)
    lam=np.sqrt(1-BETA**-2+(zetas/BETA)**2)-zetas/BETA
    assert lam.min()>=1-1/BETA-1e-14
    geometry['lambda_min_check']=float(lam.min())
    geometry['capture_time_bound']=RA/(VD-VA)
    grids=coverage_checks()
    jobs=[]
    for saved in BLOCKED['rows']:
        phi=saved['phi'];z=BEST['direct'] if phi>0 else BEST['bypass']['state']
        jobs.append(('endpoint',terminal(z,phi),saved['mode'],saved,False))
    for saved in DATA['direct_runs']:
        jobs.append(('direct',terminal(BEST['direct'],saved['phi']),saved['mode'],saved,False))
    for branch in DATA['common']['results']:
        old=branch['record']
        rec=dict(A=np.array(old['A']),D=np.array(old['D']),e=np.array(old['e']),T=old['T'],wait=old['wait'],phi=old['phi'])
        for saved in branch['runs']:
            jobs.append(('midpoint',rec,saved['mode'],saved,True))
    assert len(jobs)==320
    results=[]
    for i,(group,rec,mode,saved,common) in enumerate(jobs):
        pgap=predetection(rec,common=common)
        actual=integrate(rec,mode)
        err=abs(actual['duration']-saved['duration'])
        assert err<=max(1e-7,abs(saved['duration'])*.1)
        results.append(dict(group=group,phi=rec['phi'],mode=mode,pre_gap=pgap,time_absolute_error=err,**actual))
        if (i+1)%80==0:print('独立四坐标积分完成',i+1,flush=True)
    full=dict(geometry=geometry,grids=grids,margin_sensitivity=margin_sensitivity(),
        parameter_scenarios=parameter_sweep_checks(),
        trajectory_count=len(results),all_capture=all(x['event']=='capture' for x in results),
        maximum_time_absolute_error=max(x['time_absolute_error'] for x in results),
        minimum_target_margin=min(x['target_margin'] for x in results),
        minimum_obstacle_margin=min(x['obstacle_halfplane_margin'] for x in results),
        trajectories=results,seconds=time.monotonic()-start)
    (OUT/'独立核验结果.json').write_text(json.dumps(full,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in full.items() if k!='trajectories'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
