from adaptive_optimum import *
from validate_new import adaptive_candidates,prehistory,actual_detection_reference,simulate,attack_route,interpolate
import mpmath as mp

def state_record(s,p,z,phi):
    affected=abs(phi)<s.delta
    gamma=math.copysign(s.delta,phi) if affected else phi
    psi=math.atan2(p[1],p[0]);diff=(psi-gamma+math.pi)%(2*math.pi)-math.pi
    sign=1 if diff>=0 else -1
    e=np.array([math.cos(gamma-sign*z['eta']),math.sin(gamma-sign*z['eta'])])
    A=z['R']*np.array([math.cos(gamma),math.sin(gamma)]);D=A-s.rhoA*e
    extra=0.
    if affected:
        al=s.delta-abs(phi);DD=s.RE*math.cos(al)+math.sqrt(s.rhoA*s.rhoA-s.RE*s.RE*math.sin(al)**2)
        extra=s.RE+s.rhoA-DD
    T=(s.S-z['R']+extra)/s.va;wait=T-np.linalg.norm(D-p)/s.vd
    return dict(phi=float(phi),T=T,A=A.tolist(),D=D.tolist(),e=e.tolist(),wait=float(wait),reach_margin=float(wait*s.vd),R=z['R'],C=(A+s.rhoA*e/(s.beta*s.beta-1)).tolist())

def event_fix(z):
    if z['event']=='breach' and z['separation']<1e-8:z=dict(z,event='capture_at_contact')
    return z

def generic_coverage(s,rho,psi,states):
    H=max(z['H'] for z in states);overlap=0.
    for shift in [-2*math.pi,0,2*math.pi]:
        overlap+=max(0,min(psi+H+shift,s.delta)-max(psi-H+shift,-s.delta))
    W=2*H-overlap
    for gamma in [-s.delta,s.delta]:
        W+=max(endpoint_eta(s,min(math.sqrt(z['d']**2+rho*rho-2*z['d']*rho*math.cos(psi-gamma-sign*z['omega'])) for sign in [-1,1]),z['L']) for z in states)
    return W

def main():
    certpath=HERE/'outward_interval_certificate.json'
    if not certpath.exists():certpath=HERE/'adaptive_global_certificate.json'
    data=json.loads(certpath.read_text());s=scene(**data['params']);best=data['best'];rng=np.random.default_rng(61121)
    rho=best['rho'];p=np.array(best['p']);k,cl,ch=constants(s)
    # Round 1A: exact finite-template coverage at arbitrary orientations.
    records=[]
    for rr in np.linspace(.5,.84,18):
        states=[]
        for c in [cl,(cl+ch)/2,ch]:
            for eta in np.linspace(0,1.,21):
                z=evaluate(s,[c,eta,rr],True)
                if z:states.append(z)
        if not states:continue
        H=max(z['H'] for z in states)
        if H<2*s.delta:continue
        predicted=generic_coverage(s,rr,H+s.delta,states)
        test=max(generic_coverage(s,rr,float(angle),states) for angle in np.linspace(0,math.pi,2049))
        assert test<=predicted+1e-10,(rr,test,predicted)
        records.append(dict(rho=float(rr),templates=len(states),predicted=predicted,dense_max=test))
    # Round 1B: verify every interval bound against independent random points.
    bounds=[];violations=[]
    for j in range(1500):
        c0=rng.uniform(cl,ch);e0=rng.uniform(0,1.4);r0=rng.uniform(.36,s.a)
        wc=(ch-cl)*rng.uniform(.001,.8);we=rng.uniform(.0001,.35);wr=rng.uniform(.0001,.1)
        box=(max(cl,c0-wc/2),min(ch,c0+wc/2),max(0,e0-we/2),min(math.pi/2-1e-6,e0+we/2),max(.2,r0-wr/2),min(s.a,r0+wr/2))
        bb=state_bounds(s,box);Hlow=rng.uniform(.2,.9)
        tested=0;worst=-1e100
        for _ in range(18):
            x=[rng.uniform(box[2*i],box[2*i+1]) for i in range(3)];z=evaluate(s,x,True)
            if z is None:continue
            assert bb is not None,(box,z)
            directub=bb['th']+bb['wh']+2e-10;extraub=eta_upper(s,bb,box[4],box[5],Hlow)+2e-10
            q=Hlow+2*s.delta-z['omega'];dd=math.sqrt(z['d']**2+z['rho']**2-2*z['d']*z['rho']*math.cos(q))
            ex=endpoint_eta(s,dd,z['L']);violation=max(z['H']-directub,ex-extraub)
            worst=max(worst,violation);tested+=1
            assert violation<1e-8,(violation,box,z)
        if tested:bounds.append(dict(points=tested,worst=worst))
    r1=dict(orientation_checks=records,interval_boxes=1500,feasible_interval_points=sum(z['points'] for z in bounds),largest_upper_bound_violation=max(z['worst'] for z in bounds))
    (HERE/'round1_independent_geometry.json').write_text(json.dumps(r1,indent=2));print('ROUND1',json.dumps({k:v for k,v in r1.items() if k!='orientation_checks'}),flush=True)
    # Round 2: high-precision recomputation of candidate values and assumptions.
    mp.mp.dps=70
    hp=[]
    for name,z in [('direct',best['direct']),('bypass',best['bypass']['state'])]:
        c=mp.mpf(str(z['c']));eta=mp.mpf(str(z['eta']));r=mp.mpf(str(rho));v=mp.mpf(str(s.va));ra=mp.mpf(str(s.rhoA));beta=1/v;kk=ra/(beta*beta-1)
        R=mp.sqrt(c*c-kk*kk*mp.sin(eta)**2)-kk*mp.cos(eta);d=mp.sqrt(R*R+ra*ra-2*R*ra*mp.cos(eta));L=beta*(mp.mpf(str(s.S))-R)
        omega=mp.atan2(ra*mp.sin(eta),R-ra*mp.cos(eta));th=mp.acos((d*d+r*r-L*L)/(2*d*r));H=omega+th
        rc=beta*ra/(beta*beta-1)
        vals=dict(H=H,R=R,d=d,L=L,target_clearance=c-rc-1,obstacle_clearance=mp.mpf(str(s.m))-c-rc,
                  first_detection_projection=R*mp.cos(eta)-r-ra,pre_endpoint_margin=mp.mpf(str(s.m))-max(r,d)-ra)
        assert min(vals[k] for k in ['target_clearance','obstacle_clearance','first_detection_projection','pre_endpoint_margin'])>0
        hp.append(dict(name=name,values={k:mp.nstr(v,65) for k,v in vals.items()},H_float_error=float(abs(H-z['H']))))
    (HERE/'round2_precision.json').write_text(json.dumps(dict(digits=70,states=hp,global_lower=data['lower'],global_upper=data['upper'],gap=data['gap']),indent=2))
    print('ROUND2',json.dumps(hp),flush=True)
    # Round 3: blocked incident rays from both sides, with causal prehistory.
    rows=[];prechecks=[]
    old=optimize_old_family(s);pp=np.array(old['p']);examples=[]
    fractions=[-.95,-.8,-.6,-.4,-.2,-.1,.1,.25,.5,.75,.9,.98]
    fractions +=[-f*best['bypass']['extra']/s.delta for f in [.1,.3,.5,.7,.9]]
    fractions +=list(np.linspace(.05,.95,15))
    for frac in fractions:
        phi=frac*s.delta
        for label,point in [('new_optimum',p),('old_optimum',pp)]:
            if label=='new_optimum':
                zz=best['direct'] if frac>0 else best['bypass']['state']
                rec=state_record(s,point,zz,phi);pc=prehistory(s,point,rec)
                if rec['wait']<0 or not bool(pc['valid']):continue
            else:
                ok,recs=adaptive_candidates(s,point,[phi],nt=2201,na=25,return_details=True,witness_objective='clearance')
                if not ok[0]:continue
                rec=recs[0];pc=prehistory(s,point,rec)
                if not bool(pc['valid']):continue
                A=np.array(rec['A']);D=np.array(rec['D']);C=(s.beta*s.beta*A-D)/(s.beta*s.beta-1)
                gam=math.copysign(s.delta,phi);e=(A-D)/s.rhoA;eta=abs((math.atan2(e[1],e[0])-gam+math.pi)%(2*math.pi)-math.pi)
                zz=evaluate(s,[np.linalg.norm(C),eta,np.linalg.norm(point)],True)
                if zz is None:continue
            prechecks.append(dict(label=label,phi=phi,check=pc))
            ref=actual_detection_reference(s,point,phi)
            for mode in [0.,5.,-5.,'inward','outward','tangent','switching','oscillating','closest_target']:
                nn,_=simulate(s,rec,mode);nn=event_fix(nn)
                rows.append(dict(label=label,phi=phi,mode=mode,**nn))
                assert nn['event'] in ['capture','capture_at_contact'] and not nn['collision'] and nn['target_margin']>=-1e-8 and nn['surveillance_margin']>=-1e-8
                if ref:
                    rr,_=simulate(s,ref,mode);rr=event_fix(rr)
                    if rr['event']=='breach' and rr['separation']>.0001 and mode in [0.,5.,-5.]:
                        examples.append(dict(label=label,phi=phi,phi_fraction=frac,p=point.tolist(),reference=rr,proposed=nn,mode=mode,witness=rec,reference_detection=ref,template=zz))
    assert examples,'No genuine blocked-route outcome difference'
    # Select a lower-side bypass away from the midpoint with a visible margin.
    example=max(examples,key=lambda z:z['reference']['separation'])
    tolerances=[]
    for tol in [1e-8,1e-10,1e-12]:
        rr,tr=simulate(s,example['reference_detection'],example['mode'],tol);nn,tn=simulate(s,example['witness'],example['mode'],tol)
        assert rr['event']=='breach' and nn['event']=='capture'
        tolerances.append(dict(tolerance=tol,reference=rr,proposed=nn))
    r3=dict(trajectory_count=len(rows),rows=rows,prehistory=prechecks,examples=examples,selected=example,tolerances=tolerances)
    (HERE/'round3_obstructed_trajectories.json').write_text(json.dumps(r3,indent=2,default=lambda x:x.item()))
    print('ROUND3',json.dumps(dict(count=len(rows),examples=len(examples),selected=example)),flush=True)
    summary=dict(params=params(s),new=data,old=old,round1=r1,round2=hp,round3=dict(count=len(rows),examples=len(examples),selected=example,tolerances=tolerances))
    (HERE/'validated_summary.json').write_text(json.dumps(summary,indent=2,default=lambda x:x.item()))

if __name__=='__main__':main()
