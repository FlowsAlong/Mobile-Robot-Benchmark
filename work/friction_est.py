from transfer import *
from concurrent.futures import ProcessPoolExecutor

def trial(args):
    nominal,worn,seed=args
    sim=Transfer()
    m,d=sim.m,sim.d
    ref=mj.MjData(m)
    i=sim.dof[3]
    rng=np.random.default_rng(seed)
    history=[d.qvel.copy()]
    rows=[]; out=[]
    for k in range(800):
        sample=sim.tick(k,worn,nominal)
        history.append(d.qvel.copy())
        if k:
            ref.qpos[:]=last_position; ref.qvel[:]=history[-2]
            mj.mj_fwdPosition(m,ref);mj.mj_fwdVelocity(m,ref)
            M=np.zeros((m.nv,m.nv));mj.mj_fullM(m,M,ref.qM)
            acceleration=(history[-1]-history[-3])*HZ/2
            dyn=M[i]@acceleration+ref.qfrc_bias[i]-ref.qfrc_passive[i]
            phi=np.tanh(history[-2][i]/.1)
            rows.append((phi,previous_torque-dyn-.42*phi))
        value=np.nan
        if len(rows)>=20:
            x,y=np.array(rows[-20:]).T
            if x@x>=1:value=max(0,x@y/(x@x))
        out.append(value)
        last_position=d.qpos.copy()
        previous_torque=sample[0]+rng.normal(0,.08)
    sim.env.close()
    return np.array(out)

if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:
        a,b,check,test=pool.map(trial,[(.32,False,24),(.53,False,61),(.405,False,73),(.42,True,52)])
    th=max(np.nanmax(a),np.nanmax(b))
    def alarm(v):
        over=v>th
        hits=np.flatnonzero(over[2:]&over[1:-1]&over[:-2])
        return (hits[0]+3)/20 if len(hits) else np.nan
    print('threshold, healthy alarm, wear alarm, peak',th,alarm(check),alarm(test),np.nanmax(test))
    np.savez('work/friction-scores.npz',threshold=th,score=test,alarm=alarm(test))
