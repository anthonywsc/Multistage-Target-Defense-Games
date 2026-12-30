"""Python figures retaining the manuscript palette, physical sizes and layouts."""
from pathlib import Path
import sys,os,json,math,shutil,subprocess
ROOT=Path(__file__).resolve().parents[1]
os.environ['MPLCONFIGDIR']=str(ROOT/'tmp/mpl')
sys.path.insert(0,str(ROOT/'research'))
sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle,Rectangle,ConnectionPatch,Polygon
from matplotlib.lines import Line2D
from scipy.spatial import ConvexHull
from matplotlib.colors import Normalize
import fitz
from model import scene,constants,endpoint_eta,evaluate,EP
from verify import simulate,attack_route,interpolate
from experiments import pair
F=ROOT/'figures'
DATA=json.loads((ROOT/'qa/primary.json').read_text())
s=scene(**DATA['params'])
best=DATA['best']
p=np.array(best['p'])
z=best['direct']
FS=10*72/72.27
SUB=8*72/72.27
BLUE='#160bb5'
RED='#f21b18'
MAG='#ed18ec'
GREEN='#a0f29e'
TEAL='#008b86'
GRAY='#777777'
plt.rcParams.update({'font.family':'Times New Roman','font.size':FS,'mathtext.fontset':'stix','pdf.fonttype':42,'svg.fonttype':'none','axes.linewidth':.6,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'axes.labelpad':2,'xtick.major.pad':2,'ytick.major.pad':2})

def save(fig,name):
    for ext in ['pdf','png','svg']:fig.savefig(F/f'{name}.{ext}',dpi=320,facecolor='white')
    plt.close(fig)

def normalize_pdf_fonts(path):
    """Re-export reused PDF artwork with embedded fonts and vector paths."""
    with fitz.open(path) as source:
        needs_export=any(not source.extract_font(font[0])[3]
                         for page in source for font in page.get_fonts(full=True))
        bounds=[tuple(page.rect) for page in source]
    if not needs_export:
        return
    converter=shutil.which('pdftocairo')
    if converter is None:
        fallback=Path('pdftocairo')
        converter=str(fallback) if fallback.exists() else None
    if converter is None:
        raise RuntimeError('pdftocairo is required to embed fonts in reused artwork.')
    converted=path.with_name(path.stem+'_embedded.pdf')
    result=subprocess.run([converter,'-pdf',str(path),str(converted)],
                          capture_output=True,text=True,encoding='utf-8',errors='replace')
    (ROOT/'qa/figure6_font_export.log').write_text(result.stderr,encoding='utf-8')
    if result.returncode:
        raise RuntimeError('Font export failed. See qa/figure6_font_export.log.')
    with fitz.open(converted) as output:
        if len(output)!=len(bounds):
            raise RuntimeError('Font export changed the page count.')
        for page,expected in zip(output,bounds):
            if any(abs(a-b)>0.01 for a,b in zip(page.rect,expected)):
                raise RuntimeError('Font export changed the artwork dimensions.')
            if page.get_images():
                raise RuntimeError('Font export rasterized the vector artwork.')
            if any(not output.extract_font(font[0])[3]
                   for font in page.get_fonts(full=True)):
                raise RuntimeError('An exported font is not embedded.')
    converted.replace(path)


def arrow(ax,a,b,c='black',style='->',lw=.75):
    ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle=style,color=c,lw=lw,shrinkA=0,shrinkB=0),zorder=8)

def label(ax,t,xy,at,c='black',ha='center'):
    ax.annotate(t,xy=xy,xytext=at,ha=ha,va='center',color=c,arrowprops=dict(arrowstyle='-',lw=.55,color=c,shrinkB=3),zorder=10)

def angle(ax,center,r,a,b,t,at):
    tt=np.linspace(a,b,80)
    center=np.array(center)
    ax.plot(center[0]+r*np.cos(tt),center[1]+r*np.sin(tt),'k-',lw=.6)
    mid=center+r*np.array([np.cos((a+b)/2),np.sin((a+b)/2)])
    arrow(ax,mid,np.array(at),lw=.6)
    ax.text(*at,t,ha='center',va='bottom',bbox=dict(fc='white',ec='none',pad=.15),zorder=11)

def background(ax,fill=True,limits=(-1.35,1.4,-1.35,1.4)):
    ax.add_patch(Circle((0,0),1,fc=GREEN if fill else 'none',ec=MAG,lw=.8,zorder=0 if fill else 3))
    ax.add_patch(Circle((0,0),s.S,fill=False,ec=GRAY,ls=(0,(4,3)),lw=.65))
    ax.plot([s.m,s.m],[-s.b,s.b],color='black',lw=2.3,solid_capstyle='butt',zorder=4)
    ax.set(xlim=limits[:2],ylim=limits[2:],aspect='equal')

def route():
    gamma=-s.delta
    phi=gamma/2
    alpha=s.delta/2
    u=np.array([np.cos(phi),np.sin(phi)])
    v=np.array([np.cos(gamma),np.sin(gamma)])
    DE=s.RE*np.cos(alpha)+np.sqrt(s.rhoA**2-s.RE**2*np.sin(alpha)**2)
    A=s.S*u
    P=DE*u
    E=np.array([s.m,-s.b])
    QA=z['R']*v
    q=QA-s.rhoA*np.array([np.cos(gamma-z['eta']),np.sin(gamma-z['eta'])])
    pp=np.array([.72,.1])
    fig=plt.figure(figsize=(88.5/25.4,53/25.4))
    ax=fig.add_axes([.01,.02,.98,.96])
    background(ax,limits=(.65,1.42,-.26,.24))
    for a,b in [(A,P),(P,E),(E,QA)]:
        ax.plot([a[0],b[0]],[a[1],b[1]],c=RED,lw=.9)
        arrow(ax,a+.25*(b-a),a+.65*(b-a),RED)
    ax.plot([pp[0],q[0]],[pp[1],q[1]],c=BLUE,lw=.85)
    arrow(ax,pp+.25*(q-pp),pp+.65*(q-pp),BLUE)
    for pt,col in [(pp,BLUE),(q,BLUE),(A,RED),(P,RED),(QA,RED)]:ax.plot(*pt,'o',color=col,ms=3)
    label(ax,r'$\boldsymbol{x}_A(0)$',A,(1.33,.11),RED)
    label(ax,'$P$',P,(1.205,.18),RED)
    label(ax,'$E_-$',E,(1.19,-.22))
    label(ax,'$E_+$',(s.m,s.b),(1.08,.20))
    label(ax,'$x_1$',(A+P)/2,(1.36,-.13),RED)
    label(ax,'$x_2$',(P+E)/2,(1.28,-.22),RED)
    label(ax,'$x_3$',(E+QA)/2,(1.04,-.22),RED)
    label(ax,r'$\boldsymbol{x}_{A,z}^*$',QA,(.98,.095),RED)
    label(ax,r'$\boldsymbol{x}_{D,z}^*$',q,(.875,-.17),BLUE)
    ax.text(.70,.15,'$p$',color=BLUE)
    ax.text(.72,-.16,'Target')
    ax.text(1.37,.19,'TSR',color=BLUE)
    ax.axis('off')
    save(fig,'fig02_endpoint_route')

def endpoint_zoom():
    # Reuse the approved drawing commands, changing only the response configuration.
    original=ROOT/'research/endpoint_zoom_reference.py'
    code=original.read_text(encoding='utf-8')
    code=code[:code.index('FILES=')]+code[code.index('PT='):]
    code=code[:code.index("stem=O/")]
    code=code.replace('q=Q@s.q[0]',"eta=.45\nk0=s.rhoA/(s.beta*s.beta-1)\nkappa=1+s.rc+1e-4\nRz=np.sqrt(kappa*kappa-k0*k0*np.sin(eta)**2)-k0*np.cos(eta)\nq=Q@(Rz*np.array([np.cos(-s.delta),np.sin(-s.delta)])-s.rhoA*np.array([np.cos(-s.delta+eta),np.sin(-s.delta+eta)]))")
    code=code.replace('(s.a+s.rhoA)*E/s.RE','Rz*E/s.RE')
    code=code.replace("m('q_-')","m('@boldsymbol{x}_{D,z,-1}^*')")
    code=code.replace("q,[.18,.84],BLUE)","q,[.10,.80],BLUE)")
    code=code.replace("m('H')","m('F')")
    code=code.replace("m('p_-^*')","m('p')").replace("m('@psi_*')","m('@psi')")
    ns={'__file__':str(ROOT/'previews/zoom/draw.py')}
    exec(compile(code,'endpoint_drawing','exec'),ns)
    save(ns['fig'],'fig03_endpoint_geometry')

def deployment():
    fig=plt.figure(figsize=(155/25.4,68/25.4))
    ax=fig.add_axes([.015,.12,.45,.83])
    A=np.array([z['R'],0.])
    D=A-s.rhoA*np.array([np.cos(z['eta']),-np.sin(z['eta'])])
    Dm=D*np.array([1,-1])
    C=A+s.rhoA/(s.beta*s.beta-1)*np.array([np.cos(z['eta']),-np.sin(z['eta'])])
    ax.add_patch(Circle((0,0),1,fc=GREEN,ec=MAG,lw=.85))
    ax.add_patch(Circle(C,s.rc,fc='#ffe8e8',ec=RED,lw=.7,alpha=.8))
    ax.plot([.73,1.19],[0,0],color=GRAY,lw=.6,ls=':')
    for dd in [D,Dm]:ax.plot([A[0],dd[0]],[A[1],dd[1]],c=BLUE,lw=.85)
    ax.plot(*A,'o',c=RED,ms=3.5)
    ax.plot([D[0],Dm[0]],[D[1],Dm[1]],'o',c=BLUE,ms=3.5)
    ax.plot(*C,'k.',ms=2.5)
    label(ax,r'$\boldsymbol{x}_{A,z}^*$',A,(1.155,-.105),RED)
    label(ax,r'$\boldsymbol{x}_{D,z}^{*,+}$',D,(.825,.16),BLUE)
    label(ax,r'$\boldsymbol{x}_{D,z}^{*,-}$',Dm,(.825,-.16),BLUE)
    label(ax,'$C_z^*$',C,(1.17,.13))
    angle(ax,A,.043,-z['eta'],0,r'$\eta$',(1.12,.055))
    ax.text(.78,.025,'Target',ha='left')
    ax.set(xlim=(.70,1.23),ylim=(-.225,.225),aspect='equal')
    ax.axis('off')
    bx=fig.add_axes([.515,.12,.475,.83])
    background(bx,limits=(-1.30,1.46,-1.3,1.45))
    bx.add_patch(Circle(p,z['L'],fill=False,ec=BLUE,lw=.7,ls=(0,(4,3))))
    tt=np.linspace(s.delta,2*best['H']+s.delta,200)
    bx.plot(1.06*np.cos(tt),1.06*np.sin(tt),c=BLUE,lw=2)
    for gamma,zz in [(s.delta,z),(-s.delta,best['bypass']['state'])]:
        aa=zz['R']*np.array([np.cos(gamma),np.sin(gamma)])
        dd=aa-s.rhoA*np.array([np.cos(gamma-zz['eta']),np.sin(gamma-zz['eta'])])
        bx.plot([p[0],dd[0]],[p[1],dd[1]],c=TEAL,lw=.7,ls='--')
        bx.plot(*dd,'o',c=BLUE,ms=3)
    bx.plot(*p,'o',c=BLUE,ms=4)
    bx.plot([0,p[0]],[0,p[1]],'k-',lw=.55)
    angle(bx,[0,0],.23,0,best['psi'],r'$\psi_*$',(-.43,.10))
    angle(bx,[0,0],.40,s.delta,best['psi'],r'$H$',(.21,-.32))
    label(bx,'$p_*$',p,(.28,.92),BLUE)
    label(bx,'$I(p_*)$',1.06*np.array([np.cos(1.3),np.sin(1.3)]),(-.4,1.31),BLUE)
    label(bx,r'$Q_{z_B}$',(p+np.array(DATA['common']['D'][0]))/2,(1.12,-.62),TEAL)
    label(bx,'Obstacle',(s.m,0),(1.15,-1.02))
    bx.text(-.12,-.14,'$O$')
    bx.axis('off')
    fig.text(.24,.025,'(a) Selectable detection states',ha='center',fontsize=SUB)
    fig.text(.755,.025,'(b) Joint deployment geometry',ha='center',fontsize=SUB)
    save(fig,'fig04_deployment_geometry')

def common():
    co=DATA['common']
    Ds=np.array(co['D'])
    B=np.array(co['B'])
    y=np.array(co['y'])
    fig=plt.figure(figsize=(78/25.4,66/25.4))
    ax=fig.add_axes([.03,.04,.94,.92])
    xx=np.linspace(.20,1.53,450)
    yy=np.linspace(-.67,.87,450)
    X,Y=np.meshgrid(xx,yy)
    inside=X*X+Y*Y<=co['R_s']**2
    for d,b in zip(Ds,B):
        inside&=(X-d[0])**2+(Y-d[1])**2<=b*b
        ax.add_patch(Circle(d,b,fill=False,ec=BLUE,lw=.65,ls=(0,(5,3))))
    ax.contourf(X,Y,inside,levels=[.5,1.5],colors=['#dfe6ff'],zorder=0)
    ax.add_patch(Circle((0,0),co['R_s'],fill=False,ec=GRAY,lw=.7,ls=':'))
    for j,d in enumerate(Ds):
        arrow(ax,y,d,BLUE)
        ax.plot(*d,'o',c=BLUE,ms=3)
        label(ax,r'$D_-^*$' if j==0 else r'$D_+^*$',d,d+np.array([.20,-.17 if j==0 else .16]),BLUE)
        mid=(y+d)/2
        label(ax,r'$\leq B_-$' if j==0 else r'$\leq B_+$',mid,mid+np.array([.16,-.25 if j==0 else .22]),BLUE)
    ax.plot(*p,'o',c=BLUE,ms=3.5)
    ax.plot(*y,'ko',ms=3)
    arrow(ax,p,y)
    label(ax,'$p$',p,p+np.array([-.10,.15]),BLUE)
    label(ax,'$y$',y,y+np.array([-.12,-.12]))
    label(ax,r'$\leq A_0$',(p+y)/2,(.25,.32))
    ax.text(.55,-.15,'$K$')
    label(ax,r'$R_s$',(.63,-.44),(.30,-.54),GRAY)
    ax.set(xlim=(.16,1.54),ylim=(-.69,.91),aspect='equal')
    ax.axis('off')
    save(fig,'fig05_common_response')

def capture():
    rec=DATA['sequence']['record']
    _,tr=simulate(s,rec,0.)
    AA=tr[:,1:3]
    DD=tr[:,3:5]
    CC=(s.beta*s.beta*AA-DD)/(s.beta*s.beta-1)
    rr=s.beta*np.linalg.norm(AA-DD,axis=1)/(s.beta*s.beta-1)
    fig=plt.figure(figsize=(75/25.4,64/25.4))
    ax=fig.add_axes([.01,.1,.98,.89])
    background(ax,limits=(.73,1.21,-.045,.35))
    tt=np.linspace(0,2*np.pi,200)
    points=np.vstack([CC[0]+rr[0]*np.c_[np.cos(tt),np.sin(tt)],DD[0]])
    hull=ConvexHull(points)
    ax.add_patch(Polygon(points[hull.vertices],fc='#dfe6ff',ec=BLUE,lw=.55,alpha=.7))
    for i in [0,300,580]:ax.add_patch(Circle(CC[i],rr[i],fill=False,ec=RED,ls=(0,(3,2)),lw=.7))
    ax.plot(AA[:,0],AA[:,1],c=RED,lw=1)
    ax.plot(DD[:,0],DD[:,1],c=BLUE,lw=1)
    ax.plot(*AA[-1],'ko',ms=3)
    label(ax,'Capture',AA[-1],(.80,.24))
    label(ax,r'$\mathcal{A}(0)$',CC[0]+rr[0]*np.array([1,0]),(1.165,.29),RED)
    label(ax,r'$\mathcal{A}(t_1)$',CC[300]+rr[300]*np.array([0,1]),(1.07,.34),RED)
    label(ax,r'$\boldsymbol{x}_D(0)$',DD[0],(.81,.07),BLUE)
    label(ax,r'$\boldsymbol{x}_A(0)$',AA[0],(1.12,-.025),RED)
    ax.axis('off')
    fig.text(.5,.025,'(b) Nested disks and capture envelope',ha='center',fontsize=SUB)
    fig.savefig(ROOT/'tmp/capture_right.pdf')
    plt.close(fig)
    old=fitz.open(F/'reference/equal_arrival_source.pdf')
    right=fitz.open(ROOT/'tmp/capture_right.pdf')
    doc=fitz.open()
    page=doc.new_page(width=150/25.4*72,height=64/25.4*72)
    clip=fitz.Rect(0,0,old[0].rect.width/2,old[0].rect.height)
    page.show_pdf_page(fitz.Rect(0,0,page.rect.width/2,page.rect.height),old,0,clip=clip)
    page.show_pdf_page(fitz.Rect(page.rect.width/2,0,page.rect.width,page.rect.height),right,0)
    temp=F/'fig06_capture_geometry_updated.pdf'
    doc.save(temp,garbage=4,deflate=True)
    old.close()
    doc.close()
    normalize_pdf_fonts(temp)
    temp.replace(F/'fig06_capture_geometry.pdf')
    d=fitz.open(F/'fig06_capture_geometry.pdf')
    d[0].get_pixmap(matrix=fitz.Matrix(2.5,2.5),alpha=False).save(F/'fig06_capture_geometry.png')

def Evector(q,L):
    q=np.asarray(q)
    xi=np.clip((q-L)/s.beta,0,(s.M-s.l)/s.beta)
    h=s.RE+s.rhoA-xi
    n=xi*(2*s.rhoA-xi)
    alpha=2*np.arctan2(np.sqrt(np.maximum(0,n)),np.sqrt(np.maximum(0,4*s.RE*h-n)))
    return np.where(q<=L,s.delta,np.where(q>=L+s.M-s.l,0,np.maximum(0,s.delta-alpha)))

def map_values(X,Y,new=True):
    rho=np.maximum(1e-10,np.hypot(X,Y))
    psi=np.arctan2(Y,X)
    H=np.full(X.shape,-1.)
    E1=np.zeros(X.shape)
    E2=np.zeros(X.shape)
    if new:
        _,cl,ch=constants(s)
        states=[(c,e) for c in np.linspace(cl+1e-9,ch-1e-9,6) for e in np.linspace(0,.9,101)]
        states.extend([(best['direct']['c'],best['direct']['eta']),(best['bypass']['state']['c'],best['bypass']['state']['eta'])])
    else:states=[(1+s.rc,0)]
    k=s.rhoA/(s.beta*s.beta-1)
    for c,e in states:
        R=np.sqrt(c*c-k*k*np.sin(e)**2)-k*np.cos(e)
        d=np.sqrt(R*R+s.rhoA**2-2*R*s.rhoA*np.cos(e))
        om=np.arctan2(s.rhoA*np.sin(e),R-s.rhoA*np.cos(e))
        L=s.beta*(s.S-R)
        cc=(d*d+rho*rho-L*L)/(2*d*rho)
        theta=np.arccos(np.clip(cc,-1,1))
        valid=(rho<=s.a)&(abs(cc)<=1)&(theta>=om)
        if new:valid&=(R*np.cos(e)-rho-s.rhoA>=EP)&(s.m-np.maximum(rho,d)-s.rhoA>=EP)
        H=np.maximum(H,np.where(valid,theta+om,-1))
        for gamma,out in [(-s.delta,E1),(s.delta,E2)]:
            q=np.minimum.reduce([np.sqrt(np.maximum(0,d*d+rho*rho-2*d*rho*np.cos(psi-gamma-sigma*om))) for sigma in [-1,1]])
            np.maximum(out,np.where(valid,Evector(q,L),0),out=out)
    overlap=np.zeros(X.shape)
    for shift in [-2*np.pi,0,2*np.pi]:overlap+=np.maximum(0,np.minimum(psi+H+shift,s.delta)-np.maximum(psi-H+shift,-s.delta))
    W=np.maximum(0,2*H-overlap+E1+E2)
    W=np.where(H<0,np.nan,W)
    return W/(2*np.pi)*100

def maps():
    fig=plt.figure(figsize=(160/25.4,112/25.4))
    x=np.linspace(-1.35,1.4,181)
    y=np.linspace(-1.35,1.4,181)
    X,Y=np.meshgrid(x,y)
    cmap=plt.get_cmap('viridis').copy()
    cmap.set_bad((1,1,1,0))
    axes=[]
    for j,new in enumerate([False,True]):
        ax=fig.add_axes([.04+.48*j,.46,.40,.50])
        ax.add_patch(Circle((0,0),s.a,fc='#e5e5e5',ec='none',zorder=0))
        V=map_values(X,Y,new)
        im=ax.pcolormesh(X,Y,V,cmap=cmap,vmin=0,vmax=25,shading='nearest',rasterized=True)
        background(ax,fill=False)
        ax.set_xticks([-1,0,1])
        ax.set_yticks([-1,0,1])
        ax.set_xlabel('$x$ (m)')
        ax.set_ylabel('$y$ (m)')
        pp=np.array(DATA['old']['p']) if j==0 else p
        ax.plot(*pp,'o',mfc='white',mec='black',ms=4)
        ax.add_patch(Rectangle(pp-.045,.09,.09,fill=False,ec='black',lw=.6))
        zz=fig.add_axes([.105+.48*j,.11,.24,.21])
        xx=np.linspace(pp[0]-.045,pp[0]+.045,91)
        yy=np.linspace(pp[1]-.045,pp[1]+.045,91)
        XX,YY=np.meshgrid(xx,yy)
        VV=map_values(XX,YY,new)
        lo=np.nanmin(VV)
        hi=np.nanmax(VV)
        detail=zz.pcolormesh(XX,YY,VV,cmap='viridis',vmin=lo,vmax=hi,shading='nearest',rasterized=True)
        zz.plot(*pp,'o',mfc='white',mec='black',ms=4)
        zz.set_aspect('equal')
        zz.set_xticks([round(pp[0]-.03,2),round(pp[0]+.03,2)])
        zz.set_yticks([round(pp[1]-.03,2),round(pp[1]+.03,2)])
        zz.set_xlabel('$x$ (m)')
        zz.set_ylabel('$y$ (m)')
        cbax=fig.add_axes([.36+.48*j,.12,.012,.19])
        cb=fig.colorbar(detail,cax=cbax,ticks=[lo,hi])
        cb.ax.set_yticklabels([f'{lo:.1f}',f'{hi:.1f}'])
        fig.text(.24+.48*j,.345,'Detail near the selected deployment',ha='center',fontsize=SUB)
        fig.text(.24+.48*j,.012,'(a) Collinear responses' if j==0 else '(b) Selectable detection states',ha='center',fontsize=SUB)
    ca=fig.add_axes([.948,.56,.013,.32])
    cb=fig.colorbar(im,cax=ca,ticks=[0,10,20,25])
    cb.ax.set_title('%',fontsize=FS,pad=3)
    save(fig,'sim01_deployment_map')

def intervals():
    from compact_figures import figure8
    figure8()

def sweep():
    data=json.loads((ROOT/'qa/sweep.json').read_text())
    rows=data['rows']
    vs=data['speeds']
    ls=np.array(data['lengths'])
    gains=np.array([[r['gain_pp'] for r in rows if r['va']==v] for v in vs])
    fig=plt.figure(figsize=(155/25.4,78/25.4))
    ax=fig.add_axes([.09,.20,.33,.65])
    im=ax.pcolormesh(ls,vs,gains,cmap='viridis',shading='nearest',rasterized=True)
    ax.plot(.232,.414,'o',mfc='white',mec='black',ms=4)
    ax.set(xlabel='Obstacle length (m)',ylabel='$V_A$ (m/s)')
    ax.set_xticks([.04,.14,.24])
    ax.set_yticks(vs)
    ca=fig.add_axes([.445,.24,.013,.56])
    cb=fig.colorbar(im,cax=ca)
    cb.ax.set_title('pp',fontsize=FS)
    bx=fig.add_axes([.65,.20,.32,.65])
    for i,(v,col,mark) in enumerate(zip(vs,[BLUE,TEAL,RED],['o','s','^'])):
        rr=[r for r in rows if r['va']==v]
        vals=np.array([r['new']['W'] for r in rr])/(2*np.pi)*100
        olds=np.array([r['old']['W'] for r in rr])/(2*np.pi)*100
        bx.plot(ls,vals,c=col,lw=1,marker=mark,ms=2.2,label=f'$V_A={v:.3f}$')
        bx.plot(ls,olds,c=col,lw=.75,ls='--')
    bx.set(xlabel='Obstacle length (m)',ylabel='Guarantee (%)')
    bx.set_xticks([.04,.14,.24])
    fig.legend(*bx.get_legend_handles_labels(),fontsize=FS,loc='upper center',bbox_to_anchor=(.66,1.01),ncol=3,handlelength=1,columnspacing=.65)
    fig.text(.26,.025,'(a) Coverage gain over collinear responses',ha='center',fontsize=SUB)
    fig.text(.80,.025,'(b) New (solid) and collinear (dashed)',ha='center',fontsize=SUB)
    save(fig,'sim03_parameter_map')

def sequence():
    tr=np.loadtxt(ROOT/'qa/multistage.csv',delimiter=',',skiprows=1)
    seq=DATA['sequence']
    times=[seq['endpoint_sensing'],seq['endpoint_passage'],seq['mutual_detection'],seq['capture']]
    names=['Endpoint sensed','Endpoint passed','Mutual detection','Capture']
    fig=plt.figure(figsize=(170/25.4,59/25.4))
    for j,(T,title) in enumerate(zip(times,names)):
        ax=fig.add_axes([.005+j*.25,.17,.24,.80])
        background(ax,limits=(-1.3,1.46,-1.3,1.42))
        rows=tr[tr[:,0]<=T+1e-10]
        pos=np.r_[T,[np.interp(T,tr[:,0],tr[:,k]) for k in range(1,5)]]
        rows=np.vstack([rows,pos])
        ax.plot(rows[:,1],rows[:,2],c=RED,lw=1)
        ax.plot(rows[:,3],rows[:,4],c=BLUE,lw=1,ls='--')
        ax.plot(*rows[-1,1:3],'o',c=RED,ms=3)
        ax.plot(*rows[-1,3:5],'o',mfc='white',mec=BLUE,ms=3)
        ax.axis('off')
        fig.text(.125+j*.25,.13,f'({chr(97+j)}) {title}',ha='center',fontsize=SUB)
        fig.text(.125+j*.25,.04,f'$t={T:.3f}$ s',ha='center',fontsize=SUB)
    save(fig,'sim04_multistage_sequence')

def comparison():
    from compact_figures import figure11
    figure11()

if __name__=='__main__':
    for fun in [maps,intervals,sweep,sequence,comparison]:
        fun()
        print('FIGURE',fun.__name__,flush=True)
