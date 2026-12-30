"""Independent parameter and response-policy experiments. No manuscript edits."""
from pathlib import Path
import sys,json,math,time
import numpy as np
from scipy.optimize import differential_evolution,minimize_scalar

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(__file__).resolve().parent
from deployment import Scene

def scene(v=.43,rt=.35,ra=.165,b=.133,m=None):
    s=Scene.__new__(Scene)
    s.r0=s.vd=1.;s.va=v;s.rhoT=rt;s.rhoA=ra;s.b=b;s.prep=2.;s.eps_fraction=0.
    s.beta=1/v;s.S=1+rt;s.a=1-ra/(1+v);s.rc=v*ra/(1-v*v)
    s.m=1+rt/2 if m is None else m;s.RE=math.hypot(s.m,b);s.delta=math.atan2(b,s.m)
    s.l=(rt-ra*v/(1+v))/v
    s.M=s.l+(s.RE-s.m+ra-math.sqrt(ra*ra-b*b))/v
    s.Tm=s.M;s.R=s.a;s.old=math.sqrt(max(0,s.a*s.a-s.l*s.l))
    s.q=s.a*np.array([[math.cos(s.delta),-math.sin(s.delta)],[math.cos(s.delta),math.sin(s.delta)]])
    return s

def theta(s,r):
    r=np.asarray(r);z=np.maximum(0,(s.l-s.a+r)*(s.l+s.a-r))
    return 2*np.arctan2(np.sqrt(z),np.sqrt(np.maximum(0,4*s.a*r-z)))

def reduced(s,r):
    th=theta(s,r);d=np.sqrt(s.l*s.l+4*s.a*math.sin(s.delta)*r*np.sin(th+s.delta))
    xi=np.clip((d-s.l)/s.beta,0,(s.M-s.l)/s.beta)
    H=s.RE+s.rhoA-xi;n=np.maximum(0,xi*(2*s.rhoA-xi))
    al=2*np.arctan2(np.sqrt(n),np.sqrt(np.maximum(0,4*s.RE*H-n)))
    eta=np.where(d>=s.M,0,np.maximum(0,s.delta-al))
    return 2*th+s.delta+eta

def optimize_old_family(s):
    lo=s.a*math.cos(s.delta)-math.sqrt(max(0,s.l*s.l-s.a*s.a*math.sin(s.delta)**2))
    hi=min(s.a,s.a*math.cos(s.delta)+math.sqrt(max(0,s.l*s.l-s.a*s.a*math.sin(s.delta)**2)))
    radii=np.unique(np.r_[np.linspace(lo,hi,141),s.old,np.clip(s.old-s.a*np.array([.0001,.001,.01,.03,.1]),lo,hi)])
    vals=reduced(s,radii);ix=np.r_[0,np.flatnonzero((vals[1:-1]>=vals[:-2])&(vals[1:-1]>=vals[2:]))+1,len(vals)-1]
    cand=[(float(vals[i]),float(radii[i])) for i in ix]
    for i in sorted(ix,key=lambda i:vals[i],reverse=True)[:3]:
        if i in (0,len(vals)-1):continue
        sol=minimize_scalar(lambda r:-float(reduced(s,r)),bounds=(radii[i-1],radii[i+1]),method='bounded',options={'xatol':1e-12})
        cand.append((-float(sol.fun),float(sol.x)))
    W,r=max(cand);psi=float(theta(s,r))+s.delta
    ref=float(reduced(s,s.old));pr=s.old*np.array([math.cos(float(theta(s,s.old))+s.delta),math.sin(float(theta(s,s.old))+s.delta)])
    return dict(W=W,reference_W=ref,gain_pp=100*(W-ref)/(2*math.pi),radius=r,angle=psi,p=(r*np.array([math.cos(psi),math.sin(psi)])).tolist(),reference_p=pr.tolist())

def params(s):return dict(v=s.va,rt=s.rhoT,ra=s.rhoA,b=s.b,m=s.m)

def run_position_search():
    count=0;best=None;rounds=[];start=time.monotonic()
    def objective(x,detail=False):
        nonlocal count,best
        v,f,g,h,j=x;rt=v*f;ra=g*rt*(1-v*v)/(2*v) # clearance possible somewhere in annulus
        ra=min(ra,.499999*rt)
        b=h*ra
        mlo=1+2*v*ra/(1-v*v);mhi=math.sqrt(max(0,(1+rt-ra)**2-b*b))
        if mhi<=mlo:return None if detail else 1.
        s=scene(v,rt,ra,b,mlo+j*(mhi-mlo))
        if not (0<s.l<s.M<s.a and math.asin(s.l/s.a)>=2*s.delta and s.delta<math.pi/6 and 3*(s.m*s.m-b*b)>=4*ra*ra+ra**3/s.m):return None if detail else 1.
        z=optimize_old_family(s);row=dict(params=params(s),**z);count+=1
        if best is None or row['gain_pp']>best['gain_pp']:
            best=row;print('POSITION_BEST',json.dumps(row),flush=True)
        return row if detail else -z['gain_pp']
    for seed in [41,42,43]:
        opt=differential_evolution(objective,[(.03,.95),(.05,.999),(.02,.999),(.02,.999),(.001,.999)],popsize=12,maxiter=90,seed=seed,polish=False,tol=1e-7)
        rounds.append(objective(opt.x,True))
        (OUT/'position_search.json').write_text(json.dumps(dict(rounds=rounds,best=best,evaluations=count,seconds=time.monotonic()-start),indent=2))
        print('POSITION_ROUND',seed,count,time.monotonic()-start,flush=True)

def hull_clearance(s,C,D):
    """Support separation of a convex hull (disk, point) and a line segment."""
    beta=s.beta;rc=beta*s.rhoA/(beta*beta-1)
    closest=np.stack([np.full(C.shape[:-1],s.m),np.clip(C[...,1],-s.b,s.b)],axis=-1)
    normal=(closest-C);normal/=np.maximum(np.linalg.norm(normal,axis=-1,keepdims=True),1e-100)
    normals=[normal]
    for axis in [[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]]:
        normals.append(np.broadcast_to(np.array(axis),C.shape))
    for sign in [-1,1]:
        diff=np.array([s.m,sign*s.b])-C
        normals.append(diff/np.maximum(np.linalg.norm(diff,axis=-1,keepdims=True),1e-100))
    tangent=np.arctan2((D-C)[...,1],(D-C)[...,0])
    for sign in [-1,1]:
        aa=tangent+sign*math.acos(1/beta)
        normals.append(np.stack([np.cos(aa),np.sin(aa)],axis=-1))
    gap=np.full(C.shape[:-1],-np.inf)
    for nn in normals:
        support=np.maximum(np.sum(nn*D,axis=-1),np.sum(nn*C,axis=-1)+rc)
        lower=s.m*nn[...,0]-s.b*np.abs(nn[...,1])
        gap=np.maximum(gap,lower-support)
    return gap

def adaptive_candidates(s,p,phis,nt=100,na=61,return_details=False,full_obstacle=True,safety_pad=1e-4,witness_objective='reach'):
    """Guaranteed detection states after the last bypass segment.

    Defender waits, then moves at full speed to a point on the attacker's sensing
    circle. Require first-contact consistency and target/surveillance containment.
    The convex hull of D and the initial dominance disk is kept left of x=m.
    """
    phis=np.asarray(phis);p=np.asarray(p);n=len(phis);beta=s.beta;B=beta*beta-1;rc=beta*s.rhoA/B
    affected=np.abs(phis)<s.delta
    gam=np.where(affected,np.where(phis>=0,s.delta,-s.delta),phis)
    u=np.stack([np.cos(gam),np.sin(gam)],axis=-1)
    al=s.delta-np.abs(phis)
    DD=s.RE*np.cos(al)+np.sqrt(np.maximum(0,s.rhoA*s.rhoA-s.RE*s.RE*np.sin(al)**2))
    extra=np.where(affected,s.RE+s.rhoA-DD,0.)
    # R is the attacker's radial distance at candidate mutual detection.
    R0=s.a+s.rhoA
    Rtop=np.where(affected,s.RE,s.S)
    fractions=np.linspace(0,1,nt)
    RR=R0+(Rtop[:,None]-R0)*fractions[None,:]
    TT=(s.S+extra[:,None]-RR)/s.va
    # Safe orientations of e=(A-D)/rhoA relative to outgoing radial ray.
    low=((B*(s.r0+safety_pad)+beta*s.rhoA)**2-B*B*RR*RR-s.rhoA*s.rhoA)/(2*B*RR*s.rhoA)
    high=((B*s.S-beta*s.rhoA)**2-B*B*RR*RR-s.rhoA*s.rhoA)/(2*B*RR*s.rhoA)
    amax=np.arccos(np.clip(low,-1,1));amin=np.arccos(np.clip(high,-1,1))
    feasible_angle=(low<=1+1e-12)&(high>=-1-1e-12)&(low<=high)
    success=np.zeros(n,dtype=bool);best_margin=np.full(n,-np.inf);records=[None]*n
    A=RR[:,:,None]*u[:,None,:]
    # Include the nearest point on the unrestricted sensing circle.
    vec=A-p;ang=np.arctan2(vec[:,:,1],vec[:,:,0])-gam[:,None]
    ang=(ang+np.pi)%(2*np.pi)-np.pi
    angles=[ang,amin,-amin,amax,-amax]
    # All boundary orientations of the obstacle-safe sensing arc.
    hi_x=B*(s.m-rc-RR*np.cos(gam[:,None]))/s.rhoA
    lo_x=(RR*np.cos(gam[:,None])-s.m)/s.rhoA
    for xx in [hi_x,lo_x]:
        aa=np.arccos(np.clip(xx,-1,1))
        angles.extend([aa-gam[:,None],-aa-gam[:,None]])
    angles += [sgn*(amin+(amax-amin)*f) for sgn in [-1,1] for f in np.linspace(0,1,na)]
    for angle in angles:
        e=np.stack([np.cos(gam[:,None]+angle),np.sin(gam[:,None]+angle)],axis=-1)
        D=A-s.rhoA*e;dist=np.linalg.norm(D-p,axis=-1);duration=dist/s.vd;wait=TT-duration
        C=A+s.rhoA*e/B
        # The selected continuation is valid for all subsequent headings.
        geo=(np.linalg.norm(C,axis=-1)-rc>=s.r0+safety_pad-2e-12)&(np.linalg.norm(C,axis=-1)+rc<=s.S+2e-12)
        if full_obstacle:
            geo&=hull_clearance(s,C,D)>1e-10
            # The response segment from p to D may pass above or below an endpoint.
            cross=(D[:,:,0]>s.m)&(p[0]<s.m)
            yc=p[1]+(D[:,:,1]-p[1])*(s.m-p[0])/np.maximum(D[:,:,0]-p[0],1e-100)
            geo&=(~cross)|(np.abs(yc)>s.b+1e-10)
        else:geo&=(C[:,:,0]+rc<s.m-1e-10)&(D[:,:,0]<s.m-1e-10)
        geo&=feasible_angle&(wait>=-1e-12)
        # Numerical prehistory checking is deferred to the selected witnesses.
        w=(D-p)/np.maximum(dist[:,:,None],1e-100)
        # Last radial segment: endpoint derivative <=0 gives no earlier crossing.
        deriv=s.va*np.sum(e*u[:,None,:],axis=-1)+s.vd*np.sum(e*w,axis=-1)
        geo&=deriv>=-1e-12
        quality=TT*s.vd-dist if witness_objective=='reach' else np.linalg.norm(C,axis=-1)-rc-s.r0
        score=np.where(geo,quality,-np.inf)
        ix=np.argmax(score,axis=1);val=score[np.arange(n),ix];improve=val>best_margin
        for j in np.flatnonzero(improve):
            k=ix[j];records[j]=dict(phi=float(phis[j]),T=float(TT[j,k]),A=A[j,k].tolist(),D=D[j,k].tolist(),e=e[j,k].tolist(),wait=float(max(0,wait[j,k])),reach_margin=float(TT[j,k]*s.vd-dist[j,k]),R=float(RR[j,k]),C=C[j,k].tolist())
        best_margin=np.maximum(best_margin,val);success|=np.isfinite(val)
    return (success,records) if return_details else success

def run_adaptive_pilot():
    rows=[]
    for pp in [dict(v=.43,rt=.35,ra=.165,b=.133),dict(v=.568012809791583,rt=.5186134524864592,ra=.09608589161409048,b=.079136327247093),dict(v=.85,rt=.72,ra=.05,b=.03),dict(v=.45,rt=.41,ra=.178,b=.104)]:
        s=scene(**pp);old=optimize_old_family(s);p=np.array(old['reference_p'])
        phis=np.linspace(-math.pi,math.pi,1440,endpoint=False)+math.pi/1440
        ok=adaptive_candidates(s,p,phis,nt=61,na=5)
        # Old guaranteed directions remain available as a fallback.
        qs=s.a*np.stack([np.cos(phis),np.sin(phis)],axis=-1);L=np.full(len(phis),s.l)
        mask=np.abs(phis)<s.delta;sgn=np.where(phis[mask]>=0,1,-1);qs[mask]=s.a*np.stack([np.cos(s.delta)*np.ones(mask.sum()),sgn*np.sin(s.delta)],axis=-1)
        al=s.delta-np.abs(phis[mask]);dd=s.RE*np.cos(al)+np.sqrt(s.rhoA*s.rhoA-s.RE*s.RE*np.sin(al)**2);L[mask]=s.beta*(s.S+s.RE-s.a-dd)
        base=np.linalg.norm(qs-p,axis=1)<=L
        row=dict(params=params(s),old=old,base_grid=float(base.mean()),adaptive_grid=float((base|ok).mean()),gain_pp=100*float(np.mean(ok&~base)))
        rows.append(row);print('ADAPTIVE_PILOT',json.dumps(row),flush=True)
    (OUT/'adaptive_pilot.json').write_text(json.dumps(rows,indent=2))

def run_adaptive_search():
    rng=np.random.default_rng(2601119);rows=[];start=time.monotonic()
    phis=np.linspace(-math.pi,math.pi,720,endpoint=False)+math.pi/720
    for k in range(700):
        v=rng.uniform(.08,.8);rt=v*rng.uniform(.2,.995)
        ra=min(.499*rt,rt*(1-v*v)/(2*v))*rng.uniform(.2,.98)
        b=ra*rng.uniform(.15,.99)
        mlo=1+2*v*ra/(1-v*v);mhi=math.sqrt(max(0,(1+rt-ra)**2-b*b))
        if mlo>=mhi:continue
        m=mlo+rng.uniform(.01,.99)*(mhi-mlo);s=scene(v,rt,ra,b,m)
        if not(0<s.l<s.M<s.a and math.asin(s.l/s.a)>=2*s.delta and 3*(m*m-b*b)>=4*ra*ra+ra**3/m):continue
        old=optimize_old_family(s);pref=np.array(old['reference_p'])
        best=None
        # Evaluate shared old deployment and genuinely different initial locations.
        for rfac in [1.,.8,1.2]:
            r=min(s.a,s.old*rfac);ps=float(theta(s,r))+s.delta
            p=r*np.array([math.cos(ps),math.sin(ps)])
            ok=adaptive_candidates(s,p,phis,nt=37,na=0)
            qs=s.a*np.stack([np.cos(phis),np.sin(phis)],axis=-1);L=np.full(len(phis),s.l)
            mask=np.abs(phis)<s.delta;sgn=np.where(phis[mask]>=0,1,-1);qs[mask]=s.a*np.stack([np.cos(s.delta)*np.ones(mask.sum()),sgn*np.sin(s.delta)],axis=-1)
            al=s.delta-np.abs(phis[mask]);dd=s.RE*np.cos(al)+np.sqrt(s.rhoA*s.rhoA-s.RE*s.RE*np.sin(al)**2);L[mask]=s.beta*(s.S+s.RE-s.a-dd)
            base=np.linalg.norm(qs-p,axis=1)<=L
            P=float(np.mean(base|ok));gain=100*(P-old['reference_W']/(2*math.pi))
            if best is None or gain>best['gain_pp']:best=dict(params=params(s),old=old,p=p.tolist(),P=P,gain_pp=gain)
        rows.append(best)
        if len(rows)==1 or best['gain_pp']>=max(z['gain_pp'] for z in rows[:-1]):
            print('ADAPTIVE_BEST',json.dumps(best),flush=True)
        if len(rows)%20==0:
            (OUT/'adaptive_search.json').write_text(json.dumps(dict(count=len(rows),seconds=time.monotonic()-start,best=sorted(rows,key=lambda z:z['gain_pp'],reverse=True)[:20]),indent=2))
    (OUT/'adaptive_search.json').write_text(json.dumps(dict(count=len(rows),seconds=time.monotonic()-start,best=sorted(rows,key=lambda z:z['gain_pp'],reverse=True)[:20]),indent=2))

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='position':run_position_search()
    elif len(sys.argv)>1 and sys.argv[1]=='adaptive_search':run_adaptive_search()
    else:run_adaptive_pilot()
