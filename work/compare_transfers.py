from transfer import *
import itertools
from concurrent.futures import ProcessPoolExecutor
from drive_classifier import features,first
from scipy.spatial import cKDTree
import momentum,friction_est
import csv
folder=Path('work/transfer-eval')
cases=list(itertools.product([.08,.18],[12,48],['sine','chirp'],['healthy','linear','quadratic']))
def episode(item):
    n,(mass,temp,motion,profile)=item
    sim=Transfer();m,d=sim.m,sim.d
    original_mass=m.body_mass[sim.cube]
    m.body_inertia[sim.cube]*=mass/original_mass
    m.body_mass[sim.cube]=mass
    mj.mj_setConst(m,mj.MjData(m));mj.mj_forward(m,d)
    step=sim.env.step
    def moving(action):
        u=t%10
        if 4.5<=u<=7.1:
            elapsed=u-4.5
            taper=np.sin(np.pi*elapsed/2.6)**2
            phase=.55*elapsed if motion=='sine' else .18*elapsed+.16*elapsed**2
            action[8]=.62*taper*np.sin(2*np.pi*phase)
        else:
            action[8]=0.
        return step(action)
    sim.env.step=moving
    qq=[d.qpos.copy()];vv=[d.qvel.copy()];obs=[]
    onset=11 if profile=='linear' else 17
    for k in range(800):
        t=k/20
        x=np.clip((t-onset)/(12 if profile=='linear' else 14),0,1)
        sev={'healthy':0,'linear':1.9*x,'quadratic':3.1*x*x}[profile]
        obs.append(sim.tick(k,False,.42+.013*(temp-25)+sev))
        qq.append(d.qpos.copy());vv.append(d.qvel.copy())
    path=folder/'runs'/f'{n:02}.npz';np.savez_compressed(path,q=qq,v=vv,obs=obs)
    sim.env.close()
    return n
def train(f):
    return run(False,f)[0][:,0]
def measure(n,ref,trees,scale):
    mass,temp,motion,profile=cases[n];seed=9120+n//3
    recording=np.load(folder/'runs'/f'{n:02}.npz')
    obs=recording['obs'];q=recording['q'];v=recording['v']
    class Playback(Transfer):
        def __init__(self):
            super().__init__();self.restore(0)
        def restore(self,k):
            self.d.qpos[:]=q[k];self.d.qvel[:]=v[k]
        def tick(self,k,*args):
            self.restore(k+1);return obs[k]
    # Both observers receive the exact same telemetry with their nominal robot model.
    momentum.Transfer=friction_est.Transfer=Playback
    a=momentum.observe((.42,False,seed));b=friction_est.trial((.42,False,seed))
    tau=obs[:,0]+np.random.default_rng(seed).normal(0,.08,800)
    c=np.r_[np.full(19,np.nan),np.sqrt(np.convolve((tau-ref)**2,np.ones(20)/20,'valid'))]
    f=features(tau)/scale
    dh,dw=[tree.query(f,k=5)[0].mean(axis=1) for tree in trees]
    e=np.r_[np.full(19,np.nan),dh/(dh+dw)]
    completed=0
    for j in range(4):
        part=obs[j*200:(j+1)*200];dest=.34*(-1)**j
        if part[:,3].max()>1.05 and np.allclose(part[-1,1:4],[-.055,dest,.923],atol=.035) and part[-1,6]-part[-1,3]>.12:completed+=1
    out=[]
    for name,file,score in [('Torque baseline','transfer-detector',c),('Momentum observer','momentum-scores',a),('Friction estimator','friction-scores',b),('Drive classifier','classifier-scores',e)]:
        threshold=float(np.load(f'work/{file}.npz')['threshold'])
        alarm=first(score,threshold);onset={'healthy':None,'linear':11,'quadratic':17}[profile]
        if onset is None:status='false alarm' if np.isfinite(alarm) else 'clear'
        elif np.isnan(alarm):status='silent miss'
        elif alarm<=onset:status='premature'
        else:status='detected'
        out.append([n,mass,temp,motion,profile,completed,name,threshold,onset,alarm if np.isfinite(alarm) else None,status,round(alarm-onset,3) if status=='detected' else None])
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        raw=list(pool.map(train,[.38,.46,.3,.4,.49,.55,1.,1.5,2.4,3.3]))
        reference=np.mean(raw[:2],axis=0)
        x=[features(y+np.random.default_rng(101+i).normal(0,.08,800)) for i,y in enumerate(raw[2:])]
        scale=np.vstack(x).std(axis=0);trees=[cKDTree(np.vstack(group)/scale) for group in [x[:4],x[4:]]]
        for n in pool.map(episode,enumerate(cases)):print('generated',n,flush=True)
        jobs=[pool.submit(measure,n,reference,trees,scale) for n in range(len(cases))]
        with open(folder/'episode-results.csv','w') as file:
            writer=csv.writer(file);writer.writerow('episode mass_kg temp_C base profile completed_transfers detector threshold onset_s alarm_s result delay_s'.split())
            for job in jobs:writer.writerows(job.result())
