from transfer import *
from concurrent.futures import ProcessPoolExecutor
def healthy(v):
    data,_=run(False,v)
    return data[:,0]
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        profiles=list(pool.map(healthy,[.38,.46,.32,.53,.405]))
    # Two healthy nominal trajectories as reference, two additional healthy
    # trajectories calibrate, and a fifth healthy check is kept aside.
    ref=np.mean(profiles[:2],axis=0)
    def scores(raw,seed):
        tau=raw+np.random.default_rng(seed).normal(0,.08,len(raw))
        rms=np.sqrt(np.convolve((tau-ref)**2,np.ones(20)/20,'valid'))
        return np.r_[np.full(19,np.nan),rms]
    threshold=max(np.nanmax(scores(profiles[2],24)),np.nanmax(scores(profiles[3],61)))
    check=scores(profiles[4],73)
    s=scores(np.load('work/transfer-wear.npz')['data'][:,0],52)
    def first_alarm(s):
        over=s>threshold
        idx=np.where(over[2:] & over[1:-1] & over[:-2])[0]
        return (idx[0]+3)/HZ if len(idx) else None
    alarm=first_alarm(s)
    print('threshold, healthy alarm, worn alarm, range',threshold,first_alarm(check),alarm,np.nanmax(s))
    assert alarm is not None
    np.savez('work/transfer-detector.npz',score=s,threshold=threshold,alarm=alarm)
