"""Generate repository-only visualizations from the released simulation data."""
from pathlib import Path
import sys, json, os
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ['MPLCONFIGDIR'] = str(ROOT / 'tmp' / 'mpl')
sys.path.insert(0, str(ROOT / 'research'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.lines import Line2D
from model import scene
from verify import state_record, prehistory, simulate, attack_route, interpolate

OUT = ROOT / 'docs' / 'images'
OUT.mkdir(parents=True, exist_ok=True)
DATA = json.loads((ROOT / 'qa/primary.json').read_text())
CHECKS = json.loads((ROOT / 'qa/独立核验结果.json').read_text(encoding='utf-8'))
BLUE, RED, TEAL = '#2764ad', '#d9514e', '#087f83'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.labelcolor': '#334155', 'text.color': '#1e293b',
    'axes.edgecolor': '#94a3b8', 'pdf.fonttype': 42,
    'savefig.facecolor': 'white'})

def save(fig, name):
    fig.savefig(OUT / (name + '.png'), dpi=190, bbox_inches='tight')
    fig.savefig(OUT / (name + '.pdf'), bbox_inches='tight')
    plt.close(fig)

def routes():
    s = scene(**DATA['params'])
    best = DATA['best']; p = np.array(best['p'])
    blocked = json.loads((ROOT / 'research/round3_obstructed_trajectories.json').read_text())
    far = next(r['phi'] for r in blocked['rows'] if r['phi'] < 0)
    cases = [('Direct approach', 0.70, best['direct']),
             ('Upper-endpoint bypass', DATA['sequence']['phi'], best['direct']),
             ('Lower-endpoint bypass', far, best['bypass']['state'])]
    fig, axs = plt.subplots(1, 3, figsize=(12.6, 4.7))
    records = []
    for ax, (title, phi, z) in zip(axs, cases):
        rec = state_record(s, p, z, phi)
        assert prehistory(s, p, rec)['valid']
        result, post = simulate(s, rec, 'inward')
        assert result['event'] == 'capture' and not result['collision']
        pts, ts = attack_route(s, phi)
        tt = np.unique(np.r_[np.linspace(0, rec['T'], 350), ts[ts < rec['T']], rec['wait']])
        aa = np.array([interpolate(pts, ts, t) for t in tt])
        dd = p + np.maximum(0, tt-rec['wait'])[:, None] * (np.array(rec['D'])-p)/(rec['T']-rec['wait'])
        tr = np.vstack([np.c_[tt, aa, dd], post[1:]])
        ax.add_patch(Circle((0, 0), 1, fc='#e0f2e5', ec='#7ebc91', lw=1))
        ax.add_patch(Circle((0, 0), s.S, fill=False, ec='#a0adbb', ls='--', lw=1))
        ax.plot([s.m, s.m], [-s.b, s.b], color='#263445', lw=4, solid_capstyle='round')
        ax.plot(tr[:, 1], tr[:, 2], color=RED, lw=2)
        ax.plot(tr[:, 3], tr[:, 4], color=BLUE, lw=2, ls='--')
        ax.scatter(*p, color=BLUE, s=28, zorder=5)
        ax.scatter(*tr[-1, 1:3], color=TEAL, s=65, marker='*', zorder=6)
        ax.text(.48, -.105, 'Target interior', color='#4d7960', fontsize=9)
        ax.set(xlim=(.39, 1.36), ylim=(-.15, 1.06), aspect='equal', xlabel='x (m)', ylabel='y (m)')
        ax.set_title(title, fontsize=11, weight='bold', pad=13)
        ax.text(.5, -.23, f"Detection {rec['T']:.3f} s  |  Capture {tr[-1,0]:.3f} s",
                transform=ax.transAxes, ha='center', fontsize=9)
        records.append({'route': title, 'phi': phi, 'detection_time': rec['T'],
                        'capture_time': float(tr[-1, 0]), 'result': result})
    fig.legend(handles=[Line2D([],[],color=RED,lw=2,label='Attacker'),
        Line2D([],[],color=BLUE,lw=2,ls='--',label='Defender'),
        Line2D([],[],color=TEAL,marker='*',ls='',ms=10,label='Capture')],
        loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(.5,-.015))
    fig.subplots_adjust(bottom=.27, wspace=.32, top=.88)
    save(fig, 'project_route_gallery')
    (OUT/'project_route_cases.json').write_text(json.dumps(records,indent=2),encoding='utf-8')

def timeline():
    tr = np.loadtxt(ROOT/'qa/multistage.csv', delimiter=',', skiprows=1)
    seq = DATA['sequence']
    fig, (ax, bx) = plt.subplots(2,1,figsize=(11.6,5.4),sharex=True,
        gridspec_kw={'height_ratios':[1,2.5]})
    edges = [0,seq['endpoint_sensing'],seq['endpoint_passage'],seq['mutual_detection'],seq['capture']]
    cols = ['#e2e8f0','#bfd9ef','#85b9d8','#7ac8b5']
    names = ['Initial approach','Endpoint bypass','Inward approach','Capture control']
    for i in range(4):
        ax.barh(0, edges[i+1]-edges[i],left=edges[i],height=.5,color=cols[i],edgecolor='white')
        if i:
            ax.text((edges[i]+edges[i+1])/2,0,names[i],ha='center',va='center',fontsize=9)
    ax.text(0,.55,'Surveillance entry',ha='left',fontsize=9)
    ax.text(seq['endpoint_sensing'],.28,'Endpoint sensed',ha='left',fontsize=9)
    ax.set(ylim=(-.6,.85),yticks=[])
    ax.spines[['left','bottom']].set_visible(False);ax.tick_params(bottom=False,labelbottom=False)
    sep = np.linalg.norm(tr[:,1:3]-tr[:,3:5],axis=1)
    bx.plot(tr[:,0],sep,color=BLUE,lw=2.3,label='Player separation')
    bx.axhline(DATA['params']['ra'],color='#a17432',ls='--',lw=1.1,label='Attacker sensing radius')
    for key,label in [('endpoint_passage','Endpoint passed'),('mutual_detection','Mutual detection'),('capture','Capture')]:
        t=seq[key];v=np.interp(t,tr[:,0],sep)
        bx.axvline(t,color='#bac6d2',ls=':',lw=1)
        bx.scatter(t,v,s=36,color=TEAL,zorder=5)
        ax.text(t,-.52,f'{t:.3f} s',ha='center',fontsize=9)
    bx.annotate('First mutual detection',xy=(seq['mutual_detection'],DATA['params']['ra']),
        xytext=(.33,.23),arrowprops={'arrowstyle':'->','color':'#64748b'},fontsize=9)
    bx.set(xlabel='Elapsed time from surveillance entry (s)',ylabel='Separation (m)',
           xlim=(-.005,seq['capture']+.02),ylim=(-.012,sep.max()+.025))
    bx.grid(axis='y',alpha=.18);bx.legend(frameon=False,loc='upper right',fontsize=9)
    fig.subplots_adjust(hspace=.05,left=.09,right=.98,bottom=.13,top=.96)
    save(fig,'project_event_timeline')

def validation():
    rows = CHECKS['trajectories'];groups=['endpoint','direct','midpoint']
    labels=['Endpoint bypass\n234 cases','Direct approach\n72 cases','Midpoint branches\n14 cases']
    counts=[sum(r['group']==g for r in rows) for g in groups]
    labels=[f'{name}\n{n} cases' for name,n in zip(['Endpoint bypass','Direct approach','Midpoint branches'],counts)]
    fig,axs=plt.subplots(1,3,figsize=(12.5,4.4))
    colors=[BLUE,TEAL,'#b78446']
    for metric,scale,ax,title,ylabel in [
        ('duration',1,axs[0],'Post-detection capture time','Time (s)'),
        ('target_margin',1000,axs[1],'Minimum target clearance','Clearance (mm)'),
        ('time_absolute_error',1,axs[2],'Independent integration agreement','Absolute time difference (s)')]:
        for j,(g,col) in enumerate(zip(groups,colors)):
            values=np.array([r[metric]*scale for r in rows if r['group']==g])
            if metric=='time_absolute_error':values=np.maximum(values,1e-16)
            # Deterministic offsets reveal repeated values without changing data.
            jitter=.12*np.sin(np.arange(len(values))*2.399963)
            ax.scatter(j+jitter,values,s=14,alpha=.45,c=col,edgecolors='none')
            ax.plot([j-.23,j+.23],[np.median(values)]*2,c=col,lw=2.5)
        ax.set_xticks(range(3),labels,fontsize=8)
        ax.set_title(title,fontsize=10.5,weight='bold',pad=12)
        ax.set_ylabel(ylabel);ax.grid(axis='y',alpha=.15);ax.set_xlim(-.5,2.5)
        if metric=='time_absolute_error':ax.set_yscale('log')
        if metric=='target_margin':ax.set_yscale('log')
    bound=.128/(1-.414)
    axs[0].axhline(bound,color='#b78446',ls='--',lw=1)
    axs[0].text(.02,.96,f'Capture bound: {bound:.3f} s',transform=axs[0].transAxes,va='top',fontsize=8.5)
    fig.subplots_adjust(wspace=.42,bottom=.22,left=.06,right=.98,top=.86)
    save(fig,'project_validation_summary')

if __name__=='__main__':
    routes(); timeline(); validation()
    print('Created three repository-only visualizations from released data.')
