from explore import *
from refine import baseline_mask
from direct_envelope import optimum
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

def attack_route(s,phi):
    if abs(phi)<s.delta:
        sign=1 if phi>=0 else -1;gam=sign*s.delta
        E=np.array([s.m,sign*s.b]);u=np.array([math.cos(phi),math.sin(phi)])
        z=E@u;rr=z+math.sqrt(s.rhoA**2-(s.RE*s.RE-z*z))
        pts=np.array([s.S*u,rr*u,E,s.r0*np.array([math.cos(gam),math.sin(gam)])])
    else:
        u=np.array([math.cos(phi),math.sin(phi)]);pts=np.array([s.S*u,s.r0*u])
    ts=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))/s.va]
    return pts,ts

def interpolate(pts,ts,t):
    i=min(len(ts)-2,max(0,np.searchsorted(ts,t,side='right')-1))
    return pts[i]+(t-ts[i])/(ts[i+1]-ts[i])*(pts[i+1]-pts[i])

def prehistory(s,p,rec):
    pts,ts=attack_route(s,rec['phi']);T=rec['T'];wait=rec['wait'];D=np.array(rec['D'])
    duration=T-wait;vv=(D-p)/max(duration,1e-100)
    def defender(t):return p+max(0,t-wait)*vv
    breaks=sorted(set([0.,T,wait]+[float(t) for t in ts if 0<t<T]))
    mingap=float('inf');early=False
    for left,right in zip(breaks[:-1],breaks[1:]):
        a=interpolate(pts,ts,left)-defender(left)
        b=interpolate(pts,ts,right)-defender(right)
        dv=b-a;f=np.clip(-(a@dv)/max(dv@dv,1e-100),0,1)
        rr=np.linalg.norm(a+f*dv);mingap=min(mingap,rr-s.rhoA)
        if rr < s.rhoA-2e-9:early=True
    err=np.linalg.norm(interpolate(pts,ts,T)-np.array(rec['A']))
    return dict(valid=not early and err<1e-9,min_sensing_gap=mingap,attacker_event_error=err)

def actual_detection_reference(s,p,phi):
    pts,ts=attack_route(s,phi)
    gam=phi if abs(phi)>=s.delta else (s.delta if phi>=0 else -s.delta)
    q=s.a*np.array([math.cos(gam),math.sin(gam)]);dist=np.linalg.norm(q-p)
    def D(t):return p+min(1,t/dist)*(q-p)
    def f(t):return np.linalg.norm(interpolate(pts,ts,t)-D(t))-s.rhoA
    grid=np.unique(np.r_[np.linspace(0,ts[-1],1501),ts,min(dist,ts[-1])])
    ids=[i for i in range(1,len(grid)) if f(grid[i])<=0]
    if not ids:return None
    i=ids[0];t=brentq(f,grid[i-1],grid[i],xtol=1e-14)
    return dict(T=t,A=interpolate(pts,ts,t).tolist(),D=D(t).tolist(),phi=phi)

def simulate(s,rec,mode,tol=1e-10):
    a=np.array(rec['A']);d=np.array(rec['D']);e=(a-d)/s.rhoA;B=s.beta*s.beta-1
    C=(s.beta*s.beta*a-d)/B;rc=s.beta*s.rhoA/B
    def ua(t,x):
        if isinstance(mode,(float,int)):
            aa=math.atan2(-a[1],-a[0])+math.radians(mode)
        elif mode=='inward':aa=math.atan2(-x[1],-x[0])
        elif mode=='outward':aa=math.atan2(x[1],x[0])
        elif mode=='tangent':aa=math.atan2(x[1],x[0])+math.pi/2
        elif mode=='switching':aa=rec['phi']+(math.pi if int(t/.013)%2 else 0)
        elif mode=='oscillating':aa=rec['phi']+2.3*math.sin(31*t)+.8*math.sin(57*t)
        elif mode=='closest_target':
            z=s.r0*C/np.linalg.norm(C);aa=math.atan2(z[1]-a[1],z[0]-a[0])
        else:raise ValueError(mode)
        return np.array([math.cos(aa),math.sin(aa)])
    def rhs(t,y):
        u=ua(t,y[:2]);z=e@u;lam=-z/s.beta+math.sqrt(1-1/s.beta**2+z*z/s.beta**2)
        return [*(s.va*u),-s.vd*lam]
    def capture(t,y):return y[2]
    def target(t,y):return np.linalg.norm(y[:2])-s.r0
    def escape(t,y):return s.S-np.linalg.norm(y[:2])
    for ev in [capture,target,escape]:ev.terminal=True;ev.direction=-1
    sol=solve_ivp(rhs,[0,s.rhoA/(s.vd-s.va)*1.005],[*a,s.rhoA],rtol=tol,atol=tol*.01,events=[capture,target,escape],dense_output=True,max_step=.0008)
    event=next((name for name,tt in zip(['capture','breach','escape'],sol.t_events) if len(tt)), 'timeout')
    tt=np.linspace(0,sol.t[-1],801);yy=sol.sol(tt).T;AA=yy[:,:2];DD=AA-yy[:,2,None]*e
    CC=(s.beta*s.beta*AA-DD)/B;rr=s.beta*yy[:,2]/B
    nesting=np.linalg.norm(CC-C,axis=1)+rr-rc
    # Geometric segment obstacle crossing on the sampled continuous solution.
    def crosses(P):
        lo=P[:-1];hi=P[1:];mask=(lo[:,0]-s.m)*(hi[:,0]-s.m)<0
        frac=(s.m-lo[mask,0])/(hi[mask,0]-lo[mask,0]);yc=lo[mask,1]+frac*(hi[mask,1]-lo[mask,1])
        return bool(np.any(np.abs(yc)<s.b-1e-10))
    result=dict(event=event,duration=float(sol.t[-1]),target_margin=float(np.min(np.linalg.norm(AA,axis=1))-s.r0),surveillance_margin=float(s.S-np.max(np.linalg.norm(AA,axis=1))),separation=float(abs(yy[-1,2])),nesting_violation=float(nesting.max()),collision=crosses(AA) or crosses(DD))
    return result,np.column_stack([tt+rec['T'],AA,DD])

def run():
    s=scene(v=.414,rt=.27,ra=.128,b=.1,m=1.135)
    old=optimize_old_family(s);env=optimum(s)
    conditions=dict(endpoint_sensing=s.S-s.RE-s.rhoA,capture_clearance=s.m-1-2*s.rc,ref35_sensor=s.rhoT/2-s.rhoA,ref35_speed=s.va-s.rhoT,endpoint_length=s.rhoA-s.b)
    assert min(conditions.values())>0
    print('SCENE',json.dumps(dict(params=params(s),conditions=conditions,old=old,envelope=env)),flush=True)
    pp=np.array(old['reference_p']);phis=np.linspace(-math.pi,math.pi,2880,endpoint=False)+math.pi/2880
    trials=[]
    cached='resume' in sys.argv
    finalize='finalize' in sys.argv
    if finalize:
        previous=json.loads((OUT/'round1_geometry.json').read_text())['chosen']
        trial_points=[previous]
        psi=env['H']+s.delta;r=env['radius']
        trial_points.append(dict(radius=r,angle=psi,p=(r*np.array([math.cos(psi),math.sin(psi)])).tolist()))
        for item in trial_points:
            xx=np.array(item['p']);ok=adaptive_candidates(s,xx,phis,nt=301,na=1);base=baseline_mask(s,xx,phis)
            item['P']=float(np.mean(ok|base));trials.append(item)
    radii=[] if cached or finalize else np.unique([env['radius'],s.old*1.03,s.old*1.06,s.old])
    for r in radii:
        for off in np.deg2rad([0,1,2,3,4]):
            psi=float(theta(s,r))+s.delta+off;p=r*np.array([math.cos(psi),math.sin(psi)])
            ok=adaptive_candidates(s,p,phis,nt=151,na=1);base=baseline_mask(s,p,phis)
            trials.append(dict(P=float(np.mean(ok|base)),p=p.tolist(),radius=float(r),angle=float(psi)))
    if cached:
        round1=json.loads((OUT/'round1_geometry.json').read_text());best=round1['chosen']
    else:
        best=max(trials,key=lambda x:x['P'])
        round1=dict(params=params(s),conditions=conditions,reference=old,envelope=env,chosen=best,trials=trials)
        (OUT/'round1_geometry.json').write_text(json.dumps(round1,indent=2))
    p=np.array(best['p']);print('ROUND1',json.dumps(best),flush=True)
    convergence=[];last=None
    for n,nt in ([(11520,601)] if cached else [(2880,151),(5760,301),(11520,601)]):
        # Only the old angular range and its nearby extension can contribute.
        allphi=np.linspace(-math.pi,math.pi,n,endpoint=False)+math.pi/n
        base=baseline_mask(s,p,allphi);ref=baseline_mask(s,pp,allphi)
        possible=(allphi> -s.delta-.15)&(allphi<best['angle']+float(theta(s,best['radius']))+.3)
        selected=allphi[possible];ok,records=adaptive_candidates(s,p,selected,nt=nt,na=1,return_details=True)
        rejected=0
        for j in np.flatnonzero(ok):
            check=prehistory(s,p,records[j])
            if not check['valid']:ok[j]=False;rejected+=1
        new=base.copy();new[possible]|=ok
        row=dict(n=n,radial_nodes=nt,P=float(new.mean()),gain_pp=100*(float(new.mean())-old['reference_W']/(2*math.pi)),rejected_early_contacts=rejected)
        convergence.append(row);print('ROUND2',json.dumps(row),flush=True)
        last=(allphi,new,ref,selected,ok,records)
    if cached:convergence=json.loads((OUT/'round2_convergence.json').read_text())
    else:(OUT/'round2_convergence.json').write_text(json.dumps(convergence,indent=2))
    allphi,new,ref,selected,ok,records=last
    successes=[records[j] for j in np.flatnonzero(ok)]
    rng=np.random.default_rng(619);indices=np.unique(np.linspace(0,len(successes)-1,32,dtype=int))
    rows=[]
    for ix in indices:
        rec=successes[ix]
        for mode in ['inward','outward','tangent','switching','oscillating','closest_target']:
            ret,tr=simulate(s,rec,mode);ret.update(phi=rec['phi'],mode=mode);rows.append(ret)
    bad=[z for z in rows if not(z['event']=='capture' and not z['collision'] and z['target_margin']>=-1e-8 and z['surveillance_margin']>=-1e-8)]
    (OUT/'trajectory_diagnostics.json').write_text(json.dumps(dict(rows=rows,bad=bad),indent=2))
    print('BAD_TRAJECTORIES',json.dumps(bad),flush=True)
    assert not bad
    # Search a visible same-direction result difference, with a common heading law.
    added=[records[j] for j in np.flatnonzero(ok) if not baseline_mask(s,pp,[records[j]['phi']])[0]]
    examples=[]
    for rec in added[::max(1,len(added)//24)]:
        refrec=actual_detection_reference(s,pp,rec['phi'])
        if refrec is None:continue
        for mode in ['closest_target',0.,5.,-5.,10.,-10.]:
            rr,tr=simulate(s,refrec,mode);nn,tn=simulate(s,rec,mode)
            if rr['event']!='capture' and nn['event']=='capture':
                examples.append(dict(phi=rec['phi'],mode=mode,reference=rr,proposed=nn,witness=rec,reference_detection=refrec))
    example=max(examples,key=lambda z:z['reference']['separation']) if examples else None
    if example:
        _,tr=simulate(s,example['reference_detection'],example['mode']);_,tn=simulate(s,example['witness'],example['mode'])
        np.savetxt(OUT/'reference_post.csv',tr,delimiter=',',header='t,Ax,Ay,Dx,Dy',comments='');np.savetxt(OUT/'proposed_post.csv',tn,delimiter=',',header='t,Ax,Ay,Dx,Dy',comments='')
    tolerances=[]
    if example:
        for tol in [1e-8,1e-10,1e-12]:
            rr,_=simulate(s,example['reference_detection'],example['mode'],tol);nn,_=simulate(s,example['witness'],example['mode'],tol)
            tolerances.append(dict(tolerance=tol,reference=rr,proposed=nn))
    round3=dict(count=len(rows),rows=rows,example=example,tolerances=tolerances)
    (OUT/'round3_trajectories.json').write_text(json.dumps(round3,indent=2))
    np.savez(OUT/'coverage_masks.npz',phi=allphi,new=new,reference=ref)
    (OUT/'final_summary.json').write_text(json.dumps(dict(round1=round1,convergence=convergence,trajectory_count=len(rows),example=example,tolerances=tolerances),indent=2))
    print('FINAL',json.dumps(dict(convergence=convergence,trajectory_count=len(rows),example=example,tolerances=tolerances)),flush=True)

if __name__=='__main__':run()
