from transfer import *
from concurrent.futures import ProcessPoolExecutor
def observe(args):
    friction,worn,seed=args
    rng=np.random.default_rng(seed)
    s=Transfer(); m=s.m; d=s.d
    ref=mj.MjData(m); i=s.dof[3]; j=s.arm[3]; M=np.zeros((m.nv,m.nv)); eps=1e-5
    def terms():
        ref.qpos[:]=d.qpos;ref.qvel[:]=0
        mj.mj_fwdPosition(m,ref);mj.mj_fwdVelocity(m,ref)
        mj.mj_fullM(m,M,ref.qM)
        p=M[i]@d.qvel;gravity=ref.qfrc_bias[i]
        energies=[]
        for offset in [eps,-eps]:
            ref.qpos[j]=d.qpos[j]+offset
            mj.mj_kinematics(m,ref);mj.mj_comPos(m,ref);mj.mj_crb(m,ref)
            mj.mj_fullM(m,M,ref.qM);energies.append(.5*d.qvel@M@d.qvel)
        return p,(energies[0]-energies[1])/(2*eps)-gravity
    p_hat=terms()[0]; residual=0; values=[]
    saved=np.load('work/transfer-wear.npz')['states'] if worn else None
    for k in range(800):
        sample=s.tick(k,worn,friction)
        if worn:assert np.allclose(saved[k+1],d.qpos,atol=1e-9)
        p,beta=terms()
        drive=sample[0]+rng.normal(0,.08)+beta-m.dof_damping[i]*d.qvel[i]-.42*np.tanh(d.qvel[i]/.1)
        # Backward Euler for p_hat_dot = drive + residual, residual = K(p-p_hat).
        residual=8*(p-p_hat-drive/HZ)/(1+8/HZ)
        p_hat=p-residual/8
        values.append(residual)
    s.env.close()
    return np.r_[np.full(19,np.nan),np.sqrt(np.convolve(np.square(values),np.ones(20)/20,'valid'))]
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:
        a,b,control,test=pool.map(observe,[(.32,False,24),(.53,False,61),(.405,False,73),(.42,True,52)])
    th=max(np.nanmax(a),np.nanmax(b))
    def alarm(v):
        o=v>th;hits=np.flatnonzero(o[2:]&o[1:-1]&o[:-2])
        return (hits[0]+3)/20 if len(hits) else np.nan
    print(th,alarm(control),alarm(test),np.nanmax(test),flush=True)
    np.savez('work/momentum-scores.npz',score=test,threshold=th,alarm=alarm(test))
