"""Compact previews for annotated figures, using the existing verified data."""
from pathlib import Path
import json, math, os
import numpy as np

OUT=Path(__file__).resolve().parents[1]/'figures'
os.environ['MPLCONFIGDIR']=str(OUT.parent/'tmp'/'mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, ConnectionPatch
from matplotlib.lines import Line2D

PAPER=Path(__file__).resolve().parents[1]
DATA=json.loads((PAPER/'qa/primary.json').read_text())
BEST=DATA['best'];OLD=DATA['old']
BLUE='#160bb5';TEAL='#008b86';RED='#f21b18';GREEN='#a0f29e';MAG='#ed18ec';GRAY='#777777'
FS=10*72/72.27;SUB=8*72/72.27
plt.rcParams.update({'font.family':'Times New Roman','font.size':FS,
    'mathtext.fontset':'stix','pdf.fonttype':42,'svg.fonttype':'none',
    'axes.linewidth':.6,'axes.spines.top':False,'axes.spines.right':False,
    'axes.labelpad':1.5,'xtick.major.pad':1,'ytick.major.pad':1,'legend.frameon':False})

CONTRACT={
    'backend':'Python', 'font_tex_pt':10,'subcaption_tex_pt':8,
    'figure8':{'claim':'Selected detection states change the direct and endpoint contributions to guaranteed angular coverage.',
        'panels':['physical scene with two covered arcs','incident-direction intervals and exact component values'],
        'width_mm':155,'height_mm':65,'archetype':'schematic-led composite'},
    'figure11':{'claim':'The same obstructed attacker approach and defender deployment yield breach for the fixed-state controller and capture for the selected state.',
        'panels':['full collinear scene and its terminal detail','full selected-state scene and its terminal detail'],
        'width_mm':155,'height_mm':88,'archetype':'schematic-led composite'},
    'export':['PDF','SVG','PNG'],'data_policy':'Read existing verified JSON and trajectory CSV, without changing their values.'}
(PAPER/'qa/compact_figures_contract.json').write_text(json.dumps(CONTRACT,ensure_ascii=False,indent=2),encoding='utf-8')


def save(fig,name):
    for ext in ['pdf','png','svg']:
        fig.savefig(OUT/f'{name}.{ext}',dpi=320,facecolor='white')
    plt.close(fig)


def scene(ax):
    ax.add_patch(Circle((0,0),1,fc=GREEN,ec=MAG,lw=.8))
    ax.add_patch(Circle((0,0),1.27,fill=False,ec=GRAY,ls=(0,(4,3)),lw=.6))
    ax.plot([1.135,1.135],[-.116,.116],c='black',lw=2.2,solid_capstyle='butt')
    ax.set(aspect='equal',xlim=(-1.30,1.40),ylim=(-1.30,1.32))


def figure8():
    delta=math.atan2(.116,1.135)
    a=1-.128/(1+.414)
    ell=(.27-.128*.414/(1+.414))/.414
    rho=OLD['radius']
    theta=math.acos((a*a+rho*rho-ell*ell)/(2*a*rho))
    oldfar=OLD['W']-2*theta-delta
    vals=np.degrees([[2*theta,delta,oldfar],[2*BEST['H'],delta,BEST['bypass']['extra']]])
    ranges=[(-oldfar,2*theta+delta),(-BEST['bypass']['extra'],2*BEST['H']+delta)]
    fig=plt.figure(figsize=(155/25.4,65/25.4))
    left=fig.add_axes([.005,.13,.405,.86]);scene(left)
    for rr,ar,col in zip([1.09,1.22],ranges,[BLUE,TEAL]):
        t=np.linspace(*ar,300)
        left.plot(rr*np.cos(t),rr*np.sin(t),c=col,lw=1.8)
    left.plot(*OLD['p'],'o',mfc='white',mec=BLUE,ms=3.6)
    left.plot(*BEST['p'],'s',mfc='white',mec=TEAL,ms=3.6)
    left.text(-.25,-.15,'Target',ha='center')
    left.axis('off')
    ax=fig.add_axes([.585,.57,.39,.31])
    for y,ar,col in zip([1,0],ranges,[BLUE,TEAL]):
        ax.plot(np.degrees(ar),[y,y],c=col,lw=4,solid_capstyle='butt')
    ax.set(xlim=(-3,90),ylim=(-.5,1.5),yticks=[0,1],yticklabels=['Selected','Collinear'],
        xticks=[0,30,60,90],xlabel=r'Incident angle $\varphi$ (deg)')
    table=fig.add_axes([.47,.12,.51,.29]);table.axis('off')
    xx=[.28,.57,.84]
    for x,t in zip(xx,['Direct','Near','Far']):table.text(x,.88,t,ha='center',va='center')
    for j,(row,c) in enumerate(zip(vals,[BLUE,TEAL])):
        yy=.55-.37*j
        table.plot([.02,.11],[yy,yy],c=c,lw=2,transform=table.transAxes)
        for x,v in zip(xx,row):table.text(x,yy,f'{v:.2f}',ha='center',va='center',color=c)
    table.text(1.,.88,'(deg)',ha='right',va='center',fontsize=SUB)
    table.set(xlim=(0,1),ylim=(0,1))
    fig.text(.20,.025,'(a) Covered directions',ha='center',fontsize=SUB)
    fig.text(.73,.025,'(b) Coverage intervals and components',ha='center',fontsize=SUB)
    save(fig,'sim02_directional_coverage')


def figure11():
    tracks=[np.loadtxt(PAPER/f'research/{name}_blocked_trajectory.csv',delimiter=',',skiprows=1)
            for name in ['old','new']]
    fig=plt.figure(figsize=(155/25.4,88/25.4))
    for j,(tr,col) in enumerate(zip(tracks,[BLUE,TEAL])):
        ax=fig.add_axes([.015+.5*j,.38,.47,.55])
        zoom=fig.add_axes([.105+.5*j,.16,.33,.15])
        for aa in [ax,zoom]:
            scene(aa)
            aa.plot(tr[:,1],tr[:,2],c=RED,lw=1)
            aa.plot(tr[:,3],tr[:,4],c=col,ls='--',lw=1)
            aa.plot(*tr[-1,1:3],'o',mfc='white',mec=RED,ms=3.2)
            aa.plot(*tr[-1,3:5],'o',mfc='white',mec=col,ms=3.2)
        ax.plot(*BEST['p'],'s',mfc='white',mec=col,ms=3.4)
        ax.add_patch(Rectangle((.98,.075),.29,.07,fill=False,ec='black',lw=.65))
        ax.axis('off')
        zoom.set(xlim=(.98,1.27),ylim=(.075,.145),xticks=[1,1.15,1.25],yticks=[.10],
            xlabel='$x$ (m)',ylabel='$y$ (m)')
        zoom.annotate('$E_+$',(1.135,.116),(1.18,.135),ha='left',va='center',
            arrowprops=dict(arrowstyle='-',lw=.5))
        elbow=(.47+.5*j,.325)
        fig.add_artist(ConnectionPatch(xyA=(1.27,.11),coordsA=ax.transData,
            xyB=elbow,coordsB=fig.transFigure,color=GRAY,lw=.55))
        fig.add_artist(ConnectionPatch(xyA=elbow,coordsA=fig.transFigure,
            xyB=(1.27,.145),coordsB=zoom.transData,color=GRAY,lw=.55))
        fig.text(.25+.5*j,.354,'(a) Fixed collinear state' if j==0 else '(b) Selected noncollinear state',
            ha='center',fontsize=SUB)
        fig.text(.25+.5*j,.018,'Breach, gap 16.7 mm' if j==0 else 'Capture, clearance 1.44 mm',
            ha='center',fontsize=FS,color=col)
    fig.legend(handles=[Line2D([],[],c=RED,label='Attacker'),
        Line2D([],[],c=BLUE,ls='--',label='Defender (a)'),Line2D([],[],c=TEAL,ls='--',label='Defender (b)')],
        loc='upper center',bbox_to_anchor=(.5,1.01),ncol=3,fontsize=FS,handlelength=1.3,columnspacing=1)
    save(fig,'sim05_response_comparison')


if __name__=='__main__':
    figure8();figure11()
