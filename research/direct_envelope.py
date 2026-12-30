from explore import *

def optimum(s,safety_pad=1e-4):
    beta=s.beta;B=beta*beta-1;rc=beta*s.rhoA/B
    Rmin=s.a+s.rhoA+safety_pad;Rmax=min(s.S,s.S-rc+s.rhoA/B)
    def evaluate(x,detail=False):
        R=Rmin+(Rmax-Rmin)*x[0]
        lo=((B*(s.r0+safety_pad)+beta*s.rhoA)**2-B*B*R*R-s.rhoA**2)/(2*B*R*s.rhoA)
        hi=((B*s.S-beta*s.rhoA)**2-B*B*R*R-s.rhoA**2)/(2*B*R*s.rhoA)
        amin=math.acos(np.clip(hi,-1,1));amax=math.acos(np.clip(lo,-1,1))
        if amin>amax or lo>1+1e-12 or hi< -1:return None if detail else 3.
        eta=amin+(amax-amin)*x[1]
        A=np.array([R,0.]);e=np.array([math.cos(eta),-math.sin(eta)]);D=A-s.rhoA*e
        d=np.linalg.norm(D);L=beta*(s.S-R)
        if d<=L:return None if detail else 3.
        r=math.sqrt(d*d-L*L)
        if r>s.a:return None if detail else 3.
        th=math.asin(L/d);arg=math.atan2(D[1],D[0]);H=arg+th
        p=r*np.array([math.cos(H),math.sin(H)])
        w=(D-p)/max(1e-100,L)
        deriv=s.va*e[0]+s.vd*np.dot(e,w)
        if deriv < -1e-9:return None if detail else 3.
        return dict(H=H,radius=r,R=R,eta=eta,deriv=deriv,D=D.tolist(),p=p.tolist(),half_angle_gain=H-math.asin(s.l/s.a)) if detail else -H
    opt=differential_evolution(evaluate,[(0,1),(0,1)],seed=19,popsize=10,maxiter=90,tol=1e-9,polish=True)
    return evaluate(opt.x,True)

def search():
    rows=[]
    def evaluate(x,detail=False):
        v,f,g,h,j=x;rt=v*f;ra=g*min(rt/2,rt*(1-v*v)/(4*v))
        s=scene(v,rt,ra,.8*ra)
        if not (0<s.l<s.a and s.RE+ra<=s.S and s.m>1+2*s.rc):return None if detail else 1.
        beta=s.beta;B=beta*beta-1;rc=beta*ra/B
        Rmin=s.a+ra;Rmax=min(s.S,s.S-rc+ra/B);R=Rmin+(Rmax-Rmin)*h
        lo=((B+beta*ra)**2-B*B*R*R-ra*ra)/(2*B*R*ra)
        hi=((B*s.S-beta*ra)**2-B*B*R*R-ra*ra)/(2*B*R*ra)
        amin=math.acos(np.clip(hi,-1,1));amax=math.acos(np.clip(lo,-1,1))
        if amin>amax or lo>1+1e-12 or hi< -1:return None if detail else 1.
        eta=amin+(amax-amin)*j;A=np.array([R,0]);e=np.array([math.cos(eta),-math.sin(eta)]);D=A-ra*e
        d=np.linalg.norm(D);L=beta*(s.S-R)
        if d<=L:return None if detail else 1.
        r=math.sqrt(d*d-L*L)
        if r>s.a:return None if detail else 1.
        H=math.atan2(D[1],D[0])+math.asin(L/d)
        p=r*np.array([math.cos(H),math.sin(H)]);w=(D-p)/max(1e-100,L)
        if s.va*e[0]+e@w < -1e-9:return None if detail else 1.
        gain=100*(H-math.asin(s.l/s.a))/math.pi
        return dict(params=params(s),gain_pp_direct=gain,radius=r,H=H,R=R,eta=eta) if detail else -gain
    for seed in [51,52,53]:
        res=differential_evolution(evaluate,[(.02,.96),(.02,.999),(.02,.9999),(0,1),(0,1)],seed=seed,popsize=12,maxiter=130,tol=1e-9)
        rows.append(evaluate(res.x,True));print('ENVELOPE_BEST',json.dumps(rows[-1]),flush=True)
    (OUT/'direct_envelope_search.json').write_text(json.dumps(rows,indent=2))

if __name__=='__main__' and len(sys.argv)>1:search()
elif __name__=='__main__':
    rows=[]
    for pp in [dict(v=.385,rt=.252,ra=.116,b=.099,m=1.125),dict(v=.47,rt=.28,ra=.114,b=.098,m=1.155),dict(v=.43,rt=.35,ra=.165,b=.133,m=1.175)]:
        s=scene(**pp);z=optimum(s);row=dict(params=pp,solution=z,gain_pp_direct=100*z['half_angle_gain']/math.pi)
        rows.append(row);print(json.dumps(row),flush=True)
    (OUT/'direct_envelope.json').write_text(json.dumps(rows,indent=2))
