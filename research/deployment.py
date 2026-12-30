"""Exact angular coverage for a specified causal target-defense policy family."""
from dataclasses import dataclass,asdict
import numpy as np
from math import sqrt,acos,atan2,pi,hypot,cos,sin
from scipy.optimize import differential_evolution, minimize, minimize_scalar, brentq
import heapq,time

@dataclass
class Scene:
    r0:float=1.
    vd:float=1.
    va:float=.85
    rhoT:float=.72
    rhoA:float=.05
    b:float=.03
    prep:float=2.
    eps_fraction:float=0.
    def __post_init__(self):
        self.beta=self.vd/self.va;self.S=self.r0+self.rhoT
        self.a=self.r0-self.beta*self.rhoA/(self.beta+1)
        self.rc=self.beta*self.rhoA/(self.beta*self.beta-1)
        self.m=self.r0+self.rhoT/2;self.RE=hypot(self.m,self.b)
        self.delta=atan2(self.b,self.m)
        self.l=self.beta*(self.rhoT-self.rhoA/(self.beta+1))
        self.M=self.l+self.beta*(self.b**2/(self.RE+self.m)+self.b**2/(self.rhoA+sqrt(self.rhoA**2-self.b**2)))
        self.Tm=self.M/self.vd
        self.tau=(self.S-self.m-sqrt(self.rhoA**2-self.b**2))/self.va+self.eps_fraction*self.rhoA/self.va
        self.A=self.vd*self.tau;self.B=self.vd*(self.Tm-self.tau)
        self.q=np.array([[self.a*cos(self.delta),-self.a*sin(self.delta)],[self.a*cos(self.delta),self.a*sin(self.delta)]])
        self.R=min(self.a,self.vd*self.prep)
        self.old=sqrt(max(0,self.a*self.a-self.l*self.l))
        assert self.beta>1 and 0<self.b<self.rhoA and 0<self.l<self.a
        assert self.RE+self.rhoA<=self.S and self.RE>=self.a+self.rhoA
        assert self.m>self.r0+2*self.rc
        assert self.R<self.S-self.rhoA

    def eta(self,d):
        if d<=self.l+32*np.finfo(float).eps*max(1.,self.a):return self.delta
        if d>=self.vd*self.Tm:return 0.
        xi=(d-self.l)/self.beta
        H=self.RE+self.rhoA-xi
        n=max(0.,xi*(2*self.rhoA-xi))
        alpha=2*atan2(sqrt(n),sqrt(max(0.,4*self.RE*H-n)))
        return max(0.,min(self.delta,self.delta-alpha))

    def regular(self,p,budget):
        r=hypot(*p)
        if budget<0:return 0.
        if r<1e-14:return 2*pi-2*self.delta if budget>=self.a else 0.
        c=(r*r+self.a*self.a-budget*budget)/(2*r*self.a)
        th=acos(max(-1.,min(1.,c)))
        psi=atan2(p[1],p[0]);overlap=0.
        for k in [-1,0,1]:
            left=psi-th+2*k*pi;right=psi+th+2*k*pi
            overlap+=max(0.,min(right,self.delta)-max(left,-self.delta))
        return max(0.,2*th-overlap)

    def value(self,p):
        return (self.regular(p,self.l)+sum(self.eta(hypot(*(p-q))) for q in self.q))/(2*pi)

    def bound(self,p,h):
        # Triangle inequality provides an upper bound over the entire cell.
        return min(1.,(self.regular(p,self.l+h)+sum(self.eta(max(0.,hypot(*(p-q))-h)) for q in self.q))/(2*pi))

    def lens_projection(self,p):
        p=np.asarray(p); q0,q1=self.q
        if self.B<self.a*sin(self.delta):return None,float('inf')
        if max(np.linalg.norm(p-q0),np.linalg.norm(p-q1))<=self.B:return p.copy(),0.
        cand=[]
        for q,other in [(q0,q1),(q1,q0)]:
            v=p-q;n=np.linalg.norm(v)
            if n>0:
                x=q+self.B*v/n
                if np.linalg.norm(x-other)<=self.B+1e-12:cand.append(x)
        dx=sqrt(max(0,self.B**2-(self.a*sin(self.delta))**2))
        cand.extend([np.array([q0[0]-dx,0.]),np.array([q0[0]+dx,0.])])
        z=min(cand,key=lambda x:np.linalg.norm(x-p));return z,float(np.linalg.norm(z-p))

    def feasible(self,p,robust=True,tol=1e-10):
        return hypot(*p)<=self.R+tol and (not robust or self.lens_projection(p)[1]<=self.A+tol)

    def seed(self,robust=True,fixed_radius=None):
        def point(v):return np.array([v[0]*cos(v[1]),v[0]*sin(v[1])])
        def obj(v):return -self.value(point(v))
        def constraint(v):
            return self.A-self.lens_projection(point(v))[1]-1e-11 if robust else 1.
        if fixed_radius is not None:
            if fixed_radius>self.R:return None,float('-inf')
            cc=(fixed_radius**2+self.a**2-self.l**2)/(2*fixed_radius*self.a)
            theta=acos(max(-1.,min(1.,cc)))
            extras=[max(0,theta-self.delta),min(pi,theta+self.delta)]
            fun=lambda t:constraint([fixed_radius,t])
            if robust and fun(0)>=0 and fun(pi)<=0:extras.append(brentq(fun,0,pi,xtol=1e-13))
            angles=np.sort(np.unique(np.r_[np.linspace(0,pi,4097),extras]))
            scores=np.array([self.value(point([fixed_radius,t])) if constraint([fixed_radius,t])>=0 else -1 for t in angles])
            best=(-1,None)
            for i in np.argsort(scores)[-12:]:
                if scores[i]<0:continue
                v0=[fixed_radius,angles[i]]
                if constraint(v0)>=-1e-12 and -obj(v0)>best[0]:best=(-obj(v0),point(v0))
                res=minimize(lambda x:obj([fixed_radius,x[0]]),[angles[i]],bounds=[(0,pi)],constraints=[{'type':'ineq','fun':lambda x:constraint([fixed_radius,x[0]])}],method='SLSQP',options={'ftol':1e-13,'maxiter':200})
                v=[fixed_radius,res.x[0]]
                if constraint(v)>=-1e-12 and -obj(v)>best[0]:best=(-obj(v),point(v))
            return best[1],best[0]
        candidates=[]
        for radius in np.unique(np.r_[np.linspace(0,self.R,25),self.old]):
            for ang in np.unique(np.r_[np.linspace(0,pi,97),acos(self.old/self.a)+self.delta,acos(self.old/self.a)-self.delta]):
                v=[radius,ang]
                if constraint(v)>=0:candidates.append((obj(v),v))
        best=(-1,None)
        # Explicitly search nonsmooth coverage and robust-feasibility boundaries.
        def special(r,kind):
            if r<1e-12:return None
            c=(r*r+self.a*self.a-self.l*self.l)/(2*r*self.a)
            if not -1<c<1:return None
            th=acos(c)
            if kind=='edge':ang=th+self.delta
            else:
                f=lambda ang:self.A-self.lens_projection(point([r,ang]))[1]-1e-10
                if f(0)<0 or f(pi)>0:return None
                ang=brentq(f,0,pi,xtol=1e-13)
            v=[r,ang]
            return v if constraint(v)>=-1e-12 else None
        for kind in ['edge','robust']:
            if kind=='robust' and not robust:continue
            def sf(r):
                v=special(r,kind)
                return obj(v) if v is not None else 1.
            grid=np.linspace(max(1e-8,self.a-self.l),self.R,121)
            j=min(range(len(grid)),key=lambda k:sf(grid[k]))
            res=minimize_scalar(sf,bounds=(grid[max(0,j-1)],grid[min(len(grid)-1,j+1)]),method='bounded',options={'xatol':1e-12})
            v=special(res.x,kind)
            if v is not None and -obj(v)>best[0]:best=(-obj(v),point(v))
        for _,v0 in sorted(candidates,key=lambda z:z[0])[:18]:
            res=minimize(obj,v0,bounds=[(0,self.R),(0,pi)],constraints=[{'type':'ineq','fun':constraint}],method='SLSQP',options={'ftol':1e-13,'maxiter':400})
            if constraint(res.x)>=-1e-12 and -obj(res.x)>best[0]:best=(-obj(res.x),point(res.x))
        return best[1],best[0]

    def certify(self,robust=True,tol=2e-5,max_cells=250000):
        p,lb=self.seed(robust)
        if p is None:return {'status':'no_feasible_seed'}
        best=p.copy();heap=[];counter=0;processed=0;t0=time.time();history=[]
        def push(x0,x1,y0,y1):
            nonlocal counter,lb,best
            c=np.array([(x0+x1)/2,(y0+y1)/2]);h=hypot(x1-x0,y1-y0)/2
            if hypot(*c)-h>self.R:return
            if robust and self.lens_projection(c)[1]-h>self.A:return
            if self.feasible(c,robust):
                v=self.value(c)
                if v>lb:lb=v;best=c.copy()
            ub=self.bound(c,h)+1e-12
            if ub>lb+tol:
                counter+=1;heapq.heappush(heap,(-ub,counter,(x0,x1,y0,y1)))
        push(-self.R,self.R,-self.R,self.R)
        while heap and processed<max_cells:
            ub=-heap[0][0]
            if ub<=lb+tol:break
            _,_,box=heapq.heappop(heap);x0,x1,y0,y1=box
            if x1-x0>=y1-y0:
                xm=(x0+x1)/2;push(x0,xm,y0,y1);push(xm,x1,y0,y1)
            else:
                ym=(y0+y1)/2;push(x0,x1,y0,ym);push(x0,x1,ym,y1)
            processed+=1
            if processed%500==0:history.append([processed,lb,max(lb+tol,-heap[0][0]) if heap else lb+tol])
        ub=max(lb+tol,-heap[0][0]) if heap else lb+tol
        return dict(status='gap_reached' if ub-lb<=tol*1.00001 else 'cell_limit',p=best.tolist(),radius=hypot(*best),angle=atan2(best[1],best[0]),lower=lb,upper=ub,gap=ub-lb,cells=processed,seconds=time.time()-t0,history=history)

    def discrete_value(self,p,n=50000):
        phi=-pi+(np.arange(n)+.5)*2*pi/n
        q=self.a*np.stack([np.cos(phi),np.sin(phi)],axis=1);L=np.full(n,self.l)
        mask=np.abs(phi)<self.delta;sel=(phi[mask]>0).astype(int);q[mask]=self.q[sel]
        alpha=self.delta-np.abs(phi[mask]);D=self.RE*np.cos(alpha)+np.sqrt(self.rhoA**2-self.RE**2*np.sin(alpha)**2)
        L[mask]=self.beta*(self.S+self.RE-self.a-D)
        return float(np.mean(np.linalg.norm(q-p,axis=1)<=L))

    def certify_old_radius(self,robust=False,tol=1e-7,max_cells=150000):
        p,lb=self.seed(robust,self.old)
        if p is None:return {'status':'infeasible'}
        heap=[];count=0
        def add(lo,hi):
            t=(lo+hi)/2;c=self.old*np.array([cos(t),sin(t)]);h=2*self.old*sin((hi-lo)/4)
            if robust and self.lens_projection(c)[1]-h>self.A:return
            ub=self.bound(c,h)+1e-12
            if ub>lb+tol:heapq.heappush(heap,(-ub,lo,hi))
        add(0,pi)
        while heap and count<max_cells:
            if -heap[0][0]<=lb+tol:break
            _,lo,hi=heapq.heappop(heap);mid=(lo+hi)/2
            c=self.old*np.array([cos(mid),sin(mid)])
            if self.feasible(c,robust) and self.value(c)>lb:p=c;lb=self.value(c)
            add(lo,mid);add(mid,hi);count+=1
        ub=max(lb+tol,-heap[0][0]) if heap else lb+tol
        return dict(p=p.tolist(),lower=lb,upper=ub,gap=ub-lb,cells=count)
