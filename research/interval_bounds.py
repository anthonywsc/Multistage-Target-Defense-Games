"""Outward interval arithmetic for the adaptive global upper bounds."""
import math
from functools import lru_cache
import mpmath as mp
import numpy as np
mp.iv.dps=35
iv=mp.iv

def V(x):return iv.mpf(x)
def low(x):return float(np.nextafter(float(x.a),-np.inf))
def high(x):return float(np.nextafter(float(x.b),np.inf))
def point_sqrt(x):
    a=max(0,low(x));b=max(0,high(x))
    return iv.sqrt(iv.mpf([a,b]))
def clip_iv(x,a,b):return iv.mpf([max(a,min(b,low(x))),max(a,min(b,high(x)))])
def acos_iv(x):
    x=clip_iv(x,-1.,1.)
    return iv.atan2(point_sqrt((1-x)*(1+x)),x)

@lru_cache(None)
def C(v,rt,ra,b,m):
    va=V(str(v));rt=V(str(rt));ra=V(str(ra));b=V(str(b));m=V(str(m))
    beta=1/va;k=ra/(beta**2-1);rc=beta*k;S=1+rt
    RE=iv.sqrt(m*m+b*b);delta=iv.atan2(b,m)
    extra=RE-m+ra-iv.sqrt(ra*ra-b*b)
    return dict(va=va,ra=ra,b=b,m=m,beta=beta,k=k,rc=rc,S=S,RE=RE,delta=delta,extra=extra,Delta=beta*extra)

def constants(s):return C(s.va,s.rhoT,s.rhoA,s.b,s.m)

def state_bounds(s,box):
    cc=constants(s);ra=cc['ra'];k=cc['k'];beta=cc['beta'];S=cc['S'];m=cc['m'];delta=cc['delta']
    cl,ch,el,eh,rl,rh=map(V,box)
    Rlv=point_sqrt(cl*cl-k*k*iv.sin(el)**2)-k*iv.cos(el)
    Rhv=point_sqrt(ch*ch-k*k*iv.sin(eh)**2)-k*iv.cos(eh)
    Rl=low(Rlv);Rh=high(Rhv)
    dl=low(point_sqrt(V(Rl)**2+ra**2-2*Rl*ra*iv.cos(el)))
    dh=high(point_sqrt(V(Rh)**2+ra**2-2*Rh*ra*iv.cos(eh)))
    Ll=low(beta*(S-Rh));Lh=high(beta*(S-Rl))
    rlo=low(rl);rhi=high(rh)
    if Ll<=0 or max(0,dl-rhi,rlo-dh)>Lh:return None
    if high(V(Rh)-rl-ra)<1e-6:return None
    if high((V(Rh)-rl)*iv.cos(el)-ra)<1e-6:return None
    if high(m-V(max(dl,rlo))-ra)<1e-6:return None
    if dh<low(V(Ll)+cc['Delta']):return None
    peak=acos_iv(ra/Rl);ee=clip_iv(peak,low(el),high(eh))
    wh=high(iv.atan2(ra*iv.sin(ee),Rl-ra*iv.cos(ee)))
    wl=min(low(iv.atan2(ra*iv.sin(e),Rh-ra*iv.cos(e))) for e in [el,eh])
    if Lh>=dl:th=high(iv.pi/2)
    else:
        ro=clip_iv(point_sqrt(V(dl)**2-V(Lh)**2),low(rl),high(rh))
        th=high(acos_iv((V(dl)**2+ro**2-V(Lh)**2)/(2*dl*ro)))
    tl=min(low(acos_iv((V(dh)**2+r**2-V(Ll)**2)/(2*dh*r))) for r in [rl,rh])
    if th<wl or low(V(wl)+2*delta)>high(iv.pi/2):return None
    return dict(Rl=Rl,Rh=Rh,dl=dl,dh=dh,Ll=Ll,Lh=Lh,wl=wl,wh=wh,tl=max(0,tl),th=th)

def eta_upper(s,bb,rl,rh,Hlow):
    cc=constants(s);beta=cc['beta'];delta=cc['delta'];ra=cc['ra'];RE=cc['RE']
    q=max(0,low(V(Hlow)+2*delta-bb['wh']))
    if q>=high(iv.pi):return 0.
    rr=clip_iv(V(bb['dl'])*iv.cos(V(q)),rl,rh)
    dd=low(point_sqrt(V(bb['dl'])**2+rr**2-2*bb['dl']*rr*iv.cos(V(q))))
    xi=low((V(dd)-bb['Lh'])/beta)
    if xi<=0:return high(delta)
    if xi>=high(cc['extra']):return 0.
    h=RE+ra-xi;n=V(xi)*(2*ra-xi)
    al=iv.atan2(point_sqrt(n),point_sqrt(4*RE*h-n))*2
    return max(0,high(delta-al))

def uniform_valid(s,x,rho):
    cc=constants(s);c,e,r=map(V,[x[0],x[1],rho]);k=cc['k'];ra=cc['ra'];beta=cc['beta'];rc=cc['rc'];S=cc['S'];m=cc['m']
    R=point_sqrt(c*c-k*k*iv.sin(e)**2)-k*iv.cos(e)
    d=point_sqrt(R*R+ra*ra-2*R*ra*iv.cos(e));L=beta*(S-R)
    if low(L)<=0:return False
    th=acos_iv((d*d+r*r-L*L)/(2*d*r));om=iv.atan2(ra*iv.sin(e),R-ra*iv.cos(e))
    vals=[c-rc-1-V('0.0001'),S-c-rc,m-c-rc-V('0.00001'),1-ra/(1+cc['va'])-r,
          L-d+r,th-om,iv.pi/2-om-2*cc['delta']-V('0.000001'),m-d-ra-V('0.000001'),m-r-ra-V('0.000001'),
          R-r-ra-V('0.000001'),R*iv.cos(e)-r-ra-V('0.000001'),d-L-cc['Delta']]
    return all(low(z)>=0 for z in vals)

def uniform_H_lower(s,x,rho):
    if not uniform_valid(s,x,rho):return None
    cc=constants(s);c,e,r=map(V,[x[0],x[1],rho]);ra=cc['ra'];k=cc['k']
    R=point_sqrt(c*c-k*k*iv.sin(e)**2)-k*iv.cos(e)
    d=point_sqrt(R*R+ra*ra-2*R*ra*iv.cos(e));L=cc['beta']*(cc['S']-R)
    th=acos_iv((d*d+r*r-L*L)/(2*d*r));om=iv.atan2(ra*iv.sin(e),R-ra*iv.cos(e))
    return low(th+om)

def feasible_pair_lower(s,best):
    cc=constants(s);rho=best['rho'];r=V(rho);ra=cc['ra'];k=cc['k'];states=[]
    for z in [best['direct'],best['bypass']['state']]:
        if not uniform_valid(s,[z['c'],z['eta']],rho):return None
        c,e=map(V,[z['c'],z['eta']])
        R=point_sqrt(c*c-k*k*iv.sin(e)**2)-k*iv.cos(e)
        d=point_sqrt(R*R+ra*ra-2*R*ra*iv.cos(e));L=cc['beta']*(cc['S']-R)
        om=iv.atan2(ra*iv.sin(e),R-ra*iv.cos(e))
        th=acos_iv((d*d+r*r-L*L)/(2*d*r))
        states.append(dict(d=d,L=L,om=om,H=th+om))
    direct,bypass=states;angle=direct['H']+2*cc['delta']-bypass['om']
    q=point_sqrt(bypass['d']**2+r*r-2*bypass['d']*r*iv.cos(angle))
    xi=(q-bypass['L'])/cc['beta']
    if high(xi)<=0:E=cc['delta']
    elif low(xi)>=high(cc['extra']):E=V(0)
    elif low(xi)>0 and high(xi)<low(cc['extra']):
        h=cc['RE']+ra-xi
        E=cc['delta']-acos_iv((h*h+cc['RE']**2-ra*ra)/(2*h*cc['RE']))
    else:E=V(0)
    return low(2*direct['H']+cc['delta']+E)

if __name__=='__main__':
    import adaptive_optimum as a
    import json,time
    a.state_bounds=state_bounds;a.eta_upper=eta_upper
    # Bounds cover the physical domain outwardly. Feasible seeds stay unchanged.
    oldconstants=a.constants
    def outerconstants(s):
        k,cl,ch=oldconstants(s)
        return k,cl-1e-12,ch+1e-12
    a.constants=outerconstants
    s=a.scene(v=.414,rt=.27,ra=.128,b=.116,m=1.135)
    template=json.loads((a.HERE/'blocked_template_optimization.json').read_text())
    template['bounds'][2][0]-=1e-12
    result=a.adaptive_global(s,template,tol=2e-4,max_radius_nodes=150)
    (a.HERE/'outward_interval_certificate.json').write_text(json.dumps(dict(params=a.params(s),precision_digits=35,**result),indent=2))
    print('OUTWARD_FINAL',json.dumps({k:v for k,v in result.items() if k!='history'}),flush=True)
