"""Global bounds for direction-dependent connected safe detection templates."""
from model import *

def state_bounds(s,box):
    cl,ch,el,eh,rl,rh=box;k,cmin,cmax=constants(s)
    Rl=math.sqrt(cl*cl-k*k*math.sin(el)**2)-k*math.cos(el)
    Rh=math.sqrt(ch*ch-k*k*math.sin(eh)**2)-k*math.cos(eh)
    dl=math.sqrt(max(0,Rl*Rl+s.rhoA**2-2*Rl*s.rhoA*math.cos(el)))
    dh=math.sqrt(max(0,Rh*Rh+s.rhoA**2-2*Rh*s.rhoA*math.cos(eh)))
    Ll=s.beta*(s.S-Rh);Lh=s.beta*(s.S-Rl)
    if Ll<=0 or max(0,dl-rh,rl-dh)>Lh:return None
    if Rh-rl-s.rhoA<EP or (Rh-rl)*math.cos(el)-s.rhoA<EP:return None
    if s.m-max(dl,rl)-s.rhoA<EP or dh<Ll+s.M-s.l:return None
    peak=math.acos(np.clip(s.rhoA/Rl,-1,1));ee=np.clip(peak,el,eh)
    wh=math.atan2(s.rhoA*math.sin(ee),Rl-s.rhoA*math.cos(ee))
    wl=min(math.atan2(s.rhoA*math.sin(e),Rh-s.rhoA*math.cos(e)) for e in [el,eh])
    if Lh>=dl:th=math.pi/2
    else:
        rr=np.clip(math.sqrt(max(0,dl*dl-Lh*Lh)),rl,rh)
        th=math.acos(np.clip((dl*dl+rr*rr-Lh*Lh)/(2*dl*rr),-1,1))
    tl=min(math.acos(np.clip((dh*dh+rr*rr-Ll*Ll)/(2*dh*rr),-1,1)) for rr in [rl,rh])
    if th<wl or wl+2*s.delta>math.pi/2:return None
    return dict(Rl=Rl,Rh=Rh,dl=dl,dh=dh,Ll=Ll,Lh=Lh,wl=wl,wh=wh,tl=tl,th=th)

def eta_upper(s,bb,rl,rh,Hlow):
    # Every admissible state is connected. For chi outside the whole direct arc,
    # its nearest response branch has angular separation chi-omega.
    q=max(0,Hlow+2*s.delta-bb['wh'])
    if q>=math.pi:return 0.
    rr=np.clip(bb['dl']*math.cos(q),rl,rh)
    dd=math.sqrt(max(0,bb['dl']**2+rr*rr-2*bb['dl']*rr*math.cos(q)))
    return endpoint_eta(s,dd,bb['Lh'])

def statepoint(s,rho,x):return evaluate(s,[*x,rho],True)

def best_states(s,rho,seeds):
    k,cl,ch=constants(s);bounds=[(cl,ch),(0,math.pi/2-1e-6)]
    states=[]
    for x in seeds:
        z=statepoint(s,rho,x)
        if z:states.append(z)
    # Independent constrained search, used only to supply feasible lower bounds.
    res=differential_evolution(lambda x:-(statepoint(s,rho,x) or {'H':-100})['H'],bounds,popsize=8,maxiter=45,seed=61121,polish=False,tol=1e-7)
    z=statepoint(s,rho,res.x)
    if z:states.append(z)
    if not states:return None
    direct=max(states,key=lambda z:z['H']);H=direct['H']
    def extra(x,detail=False):
        z=statepoint(s,rho,x)
        if z is None:return None if detail else -100.
        chi=H+2*s.delta
        dd=math.sqrt(z['d']**2+rho*rho-2*z['d']*rho*math.cos(chi-z['omega']))
        q=endpoint_eta(s,dd,z['L'])
        return dict(state=z,extra=q,distance=dd) if detail else q
    res=differential_evolution(lambda x:-extra(x),bounds,popsize=8,maxiter=40,seed=41121,polish=False,tol=1e-7)
    candidates=[extra([z['c'],z['eta']],True) for z in states]+[extra(res.x,True)]
    bypass=max([z for z in candidates if z],key=lambda z:z['extra'])
    return dict(rho=rho,direct=direct,bypass=bypass,H=H,W=2*H+s.delta+bypass['extra'],p=(rho*np.array([math.cos(H+s.delta),math.sin(H+s.delta)])).tolist(),psi=H+s.delta)

def bound_states(s,rl,rh,seeds,Hlow,kind,tol=3e-5,max_nodes=60000):
    k,cl,ch=constants(s);heap=[];serial=0;count=0
    lower=0.;best=None;discarded_upper=0.
    for x in seeds:
        z=statepoint(s,(rl+rh)/2,x)
        if z:
            if kind=='direct':v=z['H']
            else:
                q=Hlow+2*s.delta-z['omega'];r=(rl+rh)/2
                dd=math.sqrt(z['d']**2+r*r-2*z['d']*r*math.cos(q));v=endpoint_eta(s,dd,z['L'])
            if v>lower:lower=v;best=z
    def add(cl,ch,el,eh):
        nonlocal serial,lower,best,discarded_upper
        b=state_bounds(s,(cl,ch,el,eh,rl,rh))
        if b is None:return
        ub=b['th']+b['wh'] if kind=='direct' else eta_upper(s,b,rl,rh,Hlow)
        ub+=2e-10
        if ub<=lower+tol:
            discarded_upper=max(discarded_upper,ub)
            return
        x=[(cl+ch)/2,(el+eh)/2];z=statepoint(s,(rl+rh)/2,x)
        if z:
            if kind=='direct':v=z['H']
            else:
                r=(rl+rh)/2;q=Hlow+2*s.delta-z['omega'];dd=math.sqrt(z['d']**2+r*r-2*z['d']*r*math.cos(q));v=endpoint_eta(s,dd,z['L'])
            if v>lower:lower=v;best=z
        serial+=1;heapq.heappush(heap,(-ub,serial,(cl,ch,el,eh)))
    add(cl,ch,0,math.pi/2-1e-6)
    while heap and count<max_nodes:
        if -heap[0][0]<=lower+tol:break
        neg,_,box=heapq.heappop(heap);a,b,c,d=box
        # Cannot shrink rho: retain a valid upper bound after c and eta converge.
        if b-a<1e-8 and d-c<1e-7:
            serial+=1;heapq.heappush(heap,(neg,serial,box));break
        if (b-a)/(ch-cl)> (d-c)/(math.pi/2):
            mid=(a+b)/2;add(a,mid,c,d);add(mid,b,c,d)
        else:
            mid=(c+d)/2;add(a,b,c,mid);add(a,b,mid,d)
        count+=1
        # Refinement below the uncertainty induced by rho gives little benefit.
        if heap and count>=2000 and count%500==0 and -heap[0][0]-lower<max(tol,5*(rh-rl)):
            break
    ub=max(lower,discarded_upper,-heap[0][0] if heap else 0.)
    return dict(lower=lower,upper=ub,best=best,nodes=count,discarded_upper=discarded_upper)

def adaptive_global(s,template,tol=5e-4,max_radius_nodes=200,incumbent=None,freeze_incumbent=False):
    k,cl,ch=constants(s);rl=template['bounds'][2][0];rh=s.a+1e-12
    seeds=[[z['c'],z['eta']] for z in template['rounds']]
    seeds +=[[cl,e] for e in np.linspace(0,1.1,12)]
    from interval_bounds import feasible_pair_lower,uniform_H_lower
    cand=incumbent if incumbent is not None else best_states(s,template['best']['rho'],seeds)
    lb=feasible_pair_lower(s,cand)
    if lb is None:raise ValueError('Initial design has no outward-verified feasible witness')
    best=cand
    heap=[];seq=0;iterations=0;history=[];start=time.monotonic();discarded_upper=lb
    def add(lo,hi):
        nonlocal lb,best,seq,discarded_upper
        # A feasible common direct state gives a uniform lower bound on H(rho).
        Hlow=0.;validseeds=seeds+[[best['direct']['c'],best['direct']['eta']]]
        for x in validseeds:
            # Move an exactly tangent seed inside the target-clearance constraint
            # before using it as a uniform, outward-verified feasible witness.
            x=[max(x[0],1+s.rc+ET+1e-9),x[1]]
            zl=statepoint(s,lo,x);zh=statepoint(s,hi,x)
            if zl and zh:
                hl=uniform_H_lower(s,x,lo);hh=uniform_H_lower(s,x,hi)
                if hl is not None and hh is not None:
                    Hlow=max(Hlow,min(hl,hh))
        db=bound_states(s,lo,hi,validseeds,Hlow,'direct')
        if not math.isfinite(db['upper']):
            # Coarse radius box is deliberately left optimistic and split later.
            dub=math.pi/2
        else:dub=db['upper']
        coarse=2*dub+2*s.delta+2e-10
        if coarse<=lb+tol:
            discarded_upper=max(discarded_upper,coarse)
            return
        if Hlow<s.delta:eub=s.delta
        else:
            eb=bound_states(s,lo,hi,validseeds,Hlow,'bypass',tol=min(3e-5,tol/12))
            eub=min(s.delta,eb['upper'])
        ub=2*dub+s.delta+eub+2e-10
        if ub<=lb+tol:
            discarded_upper=max(discarded_upper,ub)
            return
        if hi-lo<.02 and not freeze_incumbent:
            z=best_states(s,(lo+hi)/2,validseeds)
            zl=feasible_pair_lower(s,z) if z else None
            if zl is not None and zl>lb:lb=zl;best=z
        seq+=1;heapq.heappush(heap,(-ub,seq,lo,hi))
    add(rl,rh)
    while heap and iterations<max_radius_nodes:
        if -heap[0][0]<=lb+tol:break
        _,_,lo,hi=heapq.heappop(heap);mid=(lo+hi)/2;add(lo,mid);add(mid,hi);iterations+=1
        row=dict(iteration=iterations,lower=lb,upper=max(lb,discarded_upper,-heap[0][0] if heap else 0.),seconds=time.monotonic()-start,remaining=len(heap))
        history.append(row);print('ADAPTIVE_GLOBAL',json.dumps(row),flush=True)
    ub=max(lb,discarded_upper,-heap[0][0] if heap else 0.)
    return dict(status='gap_reached' if ub-lb<=tol*1.0001 else 'node_limit',best=best,lower=lb,upper=ub,gap=ub-lb,iterations=iterations,seconds=time.monotonic()-start,history=history,discarded_upper=discarded_upper)

if __name__=='__main__':
    s=scene(v=.414,rt=.27,ra=.128,b=.116,m=1.135)
    template=optimize(s);(HERE/'blocked_template_optimization.json').write_text(json.dumps(template,indent=2))
    result=adaptive_global(s,template,tol=1e-4,max_radius_nodes=200)
    (HERE/'adaptive_global_certificate.json').write_text(json.dumps(dict(params=params(s),**result),indent=2));print('FINAL',json.dumps(result),flush=True)
