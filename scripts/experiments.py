"""Reproducible data for the joint deployment and detection-state manuscript."""
from pathlib import Path
import sys,json,math,time
import numpy as np
from scipy.optimize import minimize,differential_evolution
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'research'))
from model import scene,params,constants,evaluate,endpoint_eta,optimize_old_family,ET,EO,EP
from verify import state_record,prehistory,simulate,attack_route,interpolate,event_fix,generic_coverage
OUT=ROOT/'qa'

def pair(s,x,detail=False):
    rho,c1,e1,c2,e2=map(float,x)
    a=evaluate(s,[c1,e1,rho],True)
    b=evaluate(s,[c2,e2,rho],True)
    if a is None or b is None:return None if detail else -100.
    psi=a['H']+s.delta
    dist=math.sqrt(b['d']**2+rho**2-2*b['d']*rho*math.cos(a['H']+2*s.delta-b['omega']))
    W=2*a['H']+s.delta+endpoint_eta(s,dist,b['L'])
    if detail:return dict(rho=rho,psi=psi,p=(rho*np.array([math.cos(psi),math.sin(psi)])).tolist(),direct=a,bypass=dict(state=b,extra=endpoint_eta(s,dist,b['L']),distance=dist),H=a['H'],W=W)
    return W

def common_response(s,best):
    p=np.array(best['p'])
    records=[state_record(s,p,best['bypass']['state'],-1e-30),state_record(s,p,best['direct'],1e-30)]
    tep=(s.S-s.m-math.sqrt(s.rhoA**2-s.b**2))/s.va
    A0=s.vd*tep
    Bs=np.array([s.vd*(r['T']-tep) for r in records])
    Ds=np.array([r['D'] for r in records])
    states=[best['bypass']['state'],best['direct']]
    Rs=min([s.m-s.rhoA-EP]+[z['R']*math.cos(z['eta'])-s.rhoA-EP for z in states])
    def margins(y):return np.r_[A0-np.linalg.norm(y-p),Bs-np.linalg.norm(Ds-y,axis=1),Rs-np.linalg.norm(y)]
    sol=minimize(lambda x:-x[2],np.r_[(p+Ds.mean(axis=0))/2,0.],method='SLSQP',constraints=[{'type':'ineq','fun':lambda x:margins(x[:2])-x[2]}],bounds=[(-2,2),(-2,2),(-1,1)],options={'ftol':1e-13,'maxiter':1000})
    y=sol.x[:2]
    assert min(margins(y))>1e-5,(sol.message,margins(y))
    results=[]
    for j,rec in enumerate(records):
        pts,ts=attack_route(s,rec['phi'])
        t1=np.linalg.norm(y-p)/s.vd
        start=rec['T']-np.linalg.norm(Ds[j]-y)/s.vd
        def D(t):
            if t<tep:return p+min(1,t/max(t1,1e-30))*(y-p)
            return y+max(0,t-start)/(rec['T']-start)*(Ds[j]-y)
        breaks=sorted(set([0.,t1,tep,start,rec['T']]+[float(t) for t in ts if 0<t<rec['T']]))
        mingap=1.
        for left,right in zip(breaks[:-1],breaks[1:]):
            a=interpolate(pts,ts,left)-D(left)
            b=interpolate(pts,ts,right)-D(right)
            dv=b-a
            f=np.clip(-a@dv/max(dv@dv,1e-50),0,1)
            mingap=min(mingap,np.linalg.norm(a+f*dv)-s.rhoA)
        assert mingap>-1e-9
        runs=[]
        for mode in [0.,5.,-5.,'outward','tangent','switching','oscillating']:
            ret,post=simulate(s,rec,mode)
            ret=event_fix(ret)
            assert ret['event'].startswith('capture') and not ret['collision']
            runs.append(dict(mode=mode,**ret))
            if mode==0.:
                tt=np.unique(np.r_[np.linspace(0,rec['T'],1201),breaks])
                AA=np.array([interpolate(pts,ts,t) for t in tt])
                DD=np.array([D(t) for t in tt])
                tr=np.vstack([np.c_[tt,AA,DD],post[1:]])
                np.savetxt(OUT/f'common_{j}.csv',tr,delimiter=',',header='t,Ax,Ay,Dx,Dy',comments='')
        results.append(dict(branch=(-1 if j==0 else 1),event_time=rec['T'],start=start,minimum_predetection_gap=mingap,runs=runs,record=rec))
    return dict(p=p.tolist(),y=y.tolist(),R_s=Rs,A0=A0,B=Bs.tolist(),D=Ds.tolist(),tep=tep,slack=margins(y).tolist(),results=results)

def primary():
    certificate=ROOT/'qa/outward_interval_certificate_20261127.json'
    if not certificate.exists():certificate=ROOT/'research/outward_interval_certificate.json'
    cert=json.loads(certificate.read_text())
    s=scene(**cert['params'])
    best=cert['best']
    old=optimize_old_family(s)
    common=common_response(s,best)
    # Direct approaches complement the obstructed-route batch from the research checks.
    p=np.array(best['p'])
    direct=[]
    for phi in np.linspace(s.delta+.025,best['psi']+best['H']-.025,8):
        z=max([best['direct'],best['bypass']['state']],key=lambda q:q['H'])
        rec=state_record(s,p,z,float(phi))
        assert rec['wait']>=0 and prehistory(s,p,rec)['valid']
        for mode in [0.,5.,-5.,'inward','outward','tangent','switching','oscillating','closest_target']:
            ret,_=simulate(s,rec,mode)
            ret=event_fix(ret)
            assert ret['event'].startswith('capture') and not ret['collision']
            direct.append(dict(phi=float(phi),mode=mode,**ret))
    # Coverage is checked independently by incident-angle membership at three grids.
    conv=[]
    for n in [3600,14400,57600]:
        phi=-math.pi+(np.arange(n)+.5)*2*math.pi/n
        qbest=np.zeros(n,dtype=bool)
        z=best['direct']
        directdistance=np.minimum.reduce([np.sqrt(np.maximum(0,z['d']**2+best['rho']**2-2*z['d']*best['rho']*np.cos(best['psi']-phi-sigma*z['omega']))) for sigma in [-1,1]])
        directmask=(abs(phi)>=s.delta)&(directdistance<=z['L'])
        qbest|=directmask
        for sign,z in [(-1,best['bypass']['state']),(1,best['direct'])]:
            idx=(phi*sign>0)&(abs(phi)<s.delta)
            gamma=sign*s.delta
            q=min(math.sqrt(z['d']**2+best['rho']**2-2*z['d']*best['rho']*math.cos(best['psi']-gamma-sigma*z['omega'])) for sigma in [-1,1])
            alpha=s.delta-abs(phi[idx])
            DE=s.RE*np.cos(alpha)+np.sqrt(s.rhoA**2-s.RE**2*np.sin(alpha)**2)
            B=z['L']+s.beta*(s.RE+s.rhoA-DE)
            qbest[idx]=q<=B
        estimate=float(qbest.mean()*2*math.pi)
        conv.append(dict(n=n,coverage=estimate,error=estimate-best['W']))
        assert abs(estimate-best['W'])<=8*math.pi/n
    # Physical off-midpoint bypass sequence used in the manuscript.
    phi=.75*s.delta
    rec=state_record(s,p,best['direct'],phi)
    ret,post=simulate(s,rec,0.)
    pts,ts=attack_route(s,phi)
    tt=np.unique(np.r_[np.linspace(0,rec['T'],1401),ts[ts<rec['T']],rec['wait']])
    AA=np.array([interpolate(pts,ts,t) for t in tt])
    DD=p+np.maximum(0,tt-rec['wait'])[:,None]*(np.array(rec['D'])-p)/(rec['T']-rec['wait'])
    tr=np.vstack([np.c_[tt,AA,DD],post[1:]])
    np.savetxt(OUT/'multistage.csv',tr,delimiter=',',header='t,Ax,Ay,Dx,Dy',comments='')
    out=dict(params=cert['params'],best=best,old=old,common=common,direct_runs=direct,coverage_grid=conv,sequence=dict(phi=phi,wait=rec['wait'],endpoint_sensing=ts[1],endpoint_passage=ts[2],mutual_detection=rec['T'],capture=tr[-1,0],record=rec,result=ret),global_lower=cert['lower'],global_upper=cert['upper'] if cert.get('discarded_bounds_retained') else max(cert['upper'],cert['lower']+2e-4))
    (OUT/'primary.json').write_text(json.dumps(out,indent=2,default=lambda x:x.item()))
    print('PRIMARY',json.dumps(dict(coverage=best['W'],common_slack=common['slack'],direct_runs=len(direct),grid=conv)),flush=True)

def sweep():
    base=json.loads((OUT/'primary.json').read_text())
    speeds=[.38,.397,.414]
    lengths=np.linspace(.04,.24,13)
    rows=[]
    start=time.monotonic()
    for va in speeds:
        last=None
        for length in lengths:
            s=scene(v=va,rt=.27,ra=.128,b=float(length/2),m=1.135)
            k,cl,ch=constants(s)
            bounds=[(max(.2,s.a-s.l),s.a),(cl,ch),(0,.9),(cl,ch),(0,.9)]
            def fun(x):return -pair(s,x)
            seeds=[]
            if last is not None:seeds.append(last)
            b=base['best']
            seeds.append([b['rho'],max(cl+1e-10,min(ch-1e-10,b['direct']['c'])),b['direct']['eta'],max(cl+1e-10,min(ch-1e-10,b['bypass']['state']['c'])),b['bypass']['state']['eta']])
            opt=differential_evolution(fun,bounds,popsize=7,maxiter=90,tol=1e-7,seed=61121,polish=False)
            seeds.append(opt.x)
            candidates=[]
            for x in seeds:
                res=minimize(fun,x,method='Nelder-Mead',options={'maxiter':1600,'xatol':1e-10,'fatol':1e-11})
                for y in [x,res.x]:
                    z=pair(s,y,True)
                    if z:candidates.append((z,np.array(y)))
            z,last=max(candidates,key=lambda p:p[0]['W'])
            old=optimize_old_family(s)
            row=dict(va=va,length=float(length),new=z,old=old,gain_pp=100*(z['W']-old['W'])/(2*math.pi))
            rows.append(row)
            (OUT/'sweep.json').write_text(json.dumps(dict(rows=rows,speeds=speeds,lengths=lengths.tolist()),indent=2))
        print('SWEEP',va,len(rows),time.monotonic()-start,flush=True)

if __name__=='__main__':
    if 'sweep' in sys.argv:sweep()
    else:primary()
