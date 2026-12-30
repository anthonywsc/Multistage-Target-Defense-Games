from explore import *
from scipy.optimize import minimize

def baseline_mask(s,p,phis):
    phis=np.asarray(phis);qs=s.a*np.stack([np.cos(phis),np.sin(phis)],axis=-1);L=np.full(len(phis),s.l)
    mask=np.abs(phis)<s.delta;sgn=np.where(phis[mask]>=0,1,-1)
    qs[mask]=s.a*np.stack([np.cos(s.delta)*np.ones(mask.sum()),sgn*np.sin(s.delta)],axis=-1)
    al=s.delta-np.abs(phis[mask]);dd=s.RE*np.cos(al)+np.sqrt(np.maximum(0,s.rhoA*s.rhoA-s.RE*s.RE*np.sin(al)**2))
    L[mask]=s.beta*(s.S+s.RE-s.a-dd)
    return np.linalg.norm(qs-p,axis=1)<=L

def run():
    search=json.loads((OUT/'adaptive_search.json').read_text())
    scenes=[x['params'] for x in search['best'][:5]]
    scenes += [dict(v=.43,rt=.35,ra=.165,b=.133,m=1.175),dict(v=.47,rt=.28,ra=.114,b=.098,m=1.155)]
    results=[]
    phis=np.linspace(-math.pi,math.pi,1440,endpoint=False)+math.pi/1440
    for pp in scenes:
        s=scene(**pp);old=optimize_old_family(s);best=None
        for rfac in [.94,.97,1,1.03,1.06]:
            r=min(s.a,s.old*rfac)
            for off in np.deg2rad([-3,-1.5,0,1.5,3]):
                ang=float(theta(s,r))+s.delta+off
                p=r*np.array([math.cos(ang),math.sin(ang)])
                ok=adaptive_candidates(s,p,phis,nt=71,na=1)
                base=baseline_mask(s,p,phis);P=float(np.mean(base|ok))
                row=dict(params=pp,old=old,p=p.tolist(),P=P,gain_pp=100*(P-old['reference_W']/(2*math.pi)),radius=r,angle=ang)
                if best is None or P>best['P']:best=row
        results.append(best);print('REFINED',json.dumps(best),flush=True)
        (OUT/'refined.json').write_text(json.dumps(sorted(results,key=lambda z:z['gain_pp'],reverse=True),indent=2))

if __name__=='__main__':run()
