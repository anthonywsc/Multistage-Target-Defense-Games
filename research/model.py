"""Connected symmetric detection-state templates, with causal response bounds."""
from pathlib import Path
import sys,math,json,time,heapq
import numpy as np
from scipy.optimize import differential_evolution, minimize
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
from explore import scene,params,optimize_old_family

ET=1e-4
EO=1e-5
EP=1e-6

def constants(s):
    k=s.rhoA/(s.beta*s.beta-1)
    cmin=1+s.rc+ET
    cmax=min(s.S-s.rc,s.m-s.rc)-EO
    return k,cmin,cmax

def evaluate(s,x,detail=False):
    c,eta,rho=map(float,x);k,cmin,cmax=constants(s)
    if not(cmin<=c<=cmax and 0<=eta<math.pi/2 and 0<rho<=s.a):return None if detail else -100.
    R=math.sqrt(c*c-k*k*math.sin(eta)**2)-k*math.cos(eta)
    dx=R-s.rhoA*math.cos(eta);dy=s.rhoA*math.sin(eta)
    d=math.hypot(dx,dy);omega=math.atan2(dy,dx)
    L=s.beta*(s.S-R);M=L+s.M-s.l
    if not(0<L<M<d and abs(d-rho)<=L):return None if detail else -100.
    cc=(d*d+rho*rho-L*L)/(2*d*rho)
    theta=math.acos(np.clip(cc,-1,1));H=theta+omega
    constraints=dict(radius=s.a-rho,connected=theta-omega,
        far_sector=math.pi/2-omega-2*s.delta,
        defender_clearance=s.m-max(d,rho)-s.rhoA-EP,
        waiting_sensing=R-rho-s.rhoA-EP,
        final_approach=R*math.cos(eta)-rho-s.rhoA-EP,
        disk_clearance=s.m-c-s.rc-EO,
        endpoint_budget=d-M)
    if min(constraints.values())< -1e-12:return None if detail else -100.+min(constraints.values())
    far=math.sqrt(L*L+4*d*math.sin(s.delta)*rho*math.sin(theta+s.delta))
    far_eta=endpoint_eta(s,far,L)
    F=2*H+s.delta+far_eta
    psi=H+s.delta;p=rho*np.array([math.cos(psi),math.sin(psi)])
    if detail:return dict(c=c,eta=eta,rho=rho,R=R,d=d,omega=omega,L=L,M=M,theta=theta,H=H,F=F,P=F/(2*math.pi),far=far,far_eta=far_eta,psi=psi,p=p.tolist(),constraints=constraints)
    return F

def endpoint_eta(s,dist,L):
    if dist<=L:return s.delta
    extra=(s.M-s.l)/s.beta
    xi=(dist-L)/s.beta
    if xi>=extra:return 0.
    h=s.RE+s.rhoA-xi;n=xi*(2*s.rhoA-xi)
    alpha=2*math.atan2(math.sqrt(max(0,n)),math.sqrt(max(0,4*s.RE*h-n)))
    return max(0,s.delta-alpha)

def optimize(s,seeds=(21,22,23)):
    k,cl,ch=constants(s)
    if ch<=cl:return None
    Rlo=cl-k;Lhi=s.beta*(s.S-Rlo)
    rlo=max(1e-5,s.a-Lhi)
    bounds=[(cl,ch),(0,math.pi/2-1e-5),(rlo,s.a)]
    rounds=[]
    for seed in seeds:
        res=differential_evolution(lambda x:-evaluate(s,x),bounds,popsize=15,maxiter=170,tol=1e-10,atol=1e-11,seed=seed,polish=False)
        z=evaluate(s,res.x,True)
        if z:
            local=minimize(lambda x:-evaluate(s,x),res.x,method='Nelder-Mead',options={'xatol':1e-12,'fatol':1e-13,'maxiter':700})
            zz=evaluate(s,local.x,True)
            if zz and zz['F']>z['F']:z=zz
            rounds.append(z)
    return dict(params=params(s),rounds=rounds,best=max(rounds,key=lambda z:z['F']),bounds=bounds)

def coverage(s,z,rho,psi):
    d=z['d'];L=z['L'];omega=z['omega']
    cc=(d*d+rho*rho-L*L)/(2*d*rho)
    if not -1<=cc<=1:return 0.
    th=math.acos(cc);H=th+omega
    if th<omega:return -1.
    overlap=0.
    for shift in [-2*math.pi,0,2*math.pi]:
        overlap+=max(0,min(psi+H+shift,s.delta)-max(psi-H+shift,-s.delta))
    W=2*H-overlap
    for gamma in [-s.delta,s.delta]:
        dist=min(math.sqrt(d*d+rho*rho-2*d*rho*math.cos(psi-gamma-sign*omega)) for sign in [-1,1])
        W+=endpoint_eta(s,dist,L)
    return W

def interval_upper(s,box):
    """Analytic bounds over a (c, eta, rho) box, conservative roundoff padding."""
    cl,ch,el,eh,rl,rh=box;k,cmin,cmax=constants(s)
    # R increases in c and eta on this domain.
    Rl=math.sqrt(cl*cl-k*k*math.sin(el)**2)-k*math.cos(el)
    Rh=math.sqrt(ch*ch-k*k*math.sin(eh)**2)-k*math.cos(eh)
    dl=math.sqrt(max(0,Rl*Rl+s.rhoA**2-2*Rl*s.rhoA*math.cos(el)))
    dh=math.sqrt(max(0,Rh*Rh+s.rhoA**2-2*Rh*s.rhoA*math.cos(eh)))
    Ll=s.beta*(s.S-Rh);Lh=s.beta*(s.S-Rl)
    if Ll<=0:return -np.inf
    if max(0,dl-rh,rl-dh)>Lh:return -np.inf
    if Rh-rl-s.rhoA<EP:return -np.inf
    if (Rh-rl)*math.cos(el)-s.rhoA<EP:return -np.inf
    if s.m-max(dl,rl)-s.rhoA<EP:return -np.inf
    if dh<Ll+s.M-s.l:return -np.inf
    # omega increases until eta=acos(rhoA/R), decreases with R.
    peak=math.acos(np.clip(s.rhoA/Rl,-1,1));ee=np.clip(peak,el,eh)
    wh=math.atan2(s.rhoA*math.sin(ee),Rl-s.rhoA*math.cos(ee))
    wl=min(math.atan2(s.rhoA*math.sin(e),Rh-s.rhoA*math.cos(e)) for e in [el,eh])
    if Lh>=dl:th=math.pi/2
    else:
        rr=np.clip(math.sqrt(max(0,dl*dl-Lh*Lh)),rl,rh)
        th=math.acos(np.clip((dl*dl+rr*rr-Lh*Lh)/(2*dl*rr),-1,1))
    tl=min(math.acos(np.clip((dh*dh+rr*rr-Ll*Ll)/(2*dh*rr),-1,1)) for rr in [rl,rh])
    if th<wl or wl+2*s.delta>math.pi/2:return -np.inf
    sins=min(math.sin(tl+s.delta),math.sin(th+s.delta))
    X=max(0,4*dl*math.sin(s.delta)*rl*sins)
    surplus=X/(math.sqrt(Lh*Lh+X)+Lh)
    eta=endpoint_eta(s,Lh+surplus,Lh)
    return 2*(th+wh)+s.delta+eta+2e-11

def certify(s,result,tol=1e-5,max_boxes=2000000):
    seed=result['best'];lb=seed['F'];best=seed
    b=result['bounds'];initial=tuple(v for pair in b for v in pair)
    widths=np.array([pair[1]-pair[0] for pair in b]);heap=[];serial=0;count=0;start=time.monotonic();history=[]
    def add(box):
        nonlocal serial,lb,best
        ub=interval_upper(s,box)
        if ub<=lb+tol:return
        mid=np.array([(box[2*j]+box[2*j+1])/2 for j in range(3)])
        z=evaluate(s,mid,True)
        if z and z['F']>lb:lb=z['F'];best=z
        serial+=1;heapq.heappush(heap,(-ub,serial,box))
    add(initial)
    while heap and count<max_boxes:
        ub=-heap[0][0]
        if ub<=lb+tol:break
        _,_,box=heapq.heappop(heap)
        # Widest relative dimension, to maintain diminishing diameters.
        dim=int(np.argmax([(box[2*j+1]-box[2*j])/widths[j] for j in range(3)]))
        mid=(box[2*dim]+box[2*dim+1])/2
        left=list(box);right=list(box);left[2*dim+1]=mid;right[2*dim]=mid
        add(tuple(left));add(tuple(right));count+=1
        if count%10000==0:
            rec=dict(boxes=count,lower=lb,upper=-heap[0][0] if heap else lb+tol,seconds=time.monotonic()-start,remaining=len(heap))
            history.append(rec);print('CERTIFICATE',json.dumps(rec),flush=True)
    ub=max(lb,-heap[0][0]) if heap else lb+tol
    return dict(status='gap_reached' if ub-lb<=tol*1.000001 else 'box_limit',best=best,lower=lb,upper=ub,gap=ub-lb,tolerance=tol,boxes=count,remaining=len(heap),seconds=time.monotonic()-start,history=history)

if __name__=='__main__':
    s=scene(v=.414,rt=.27,ra=.128,b=.1,m=1.135)
    res=optimize(s);(HERE/'pilot_optimization.json').write_text(json.dumps(res,indent=2))
    print('OPTIMUM',json.dumps(res),flush=True)
    cert=certify(s,res,tol=1e-4,max_boxes=300000)
    (HERE/'pilot_certificate.json').write_text(json.dumps(cert,indent=2));print('DONE',json.dumps(cert),flush=True)
