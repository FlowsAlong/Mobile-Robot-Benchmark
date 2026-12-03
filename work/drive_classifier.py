from concurrent.futures import ProcessPoolExecutor
from scipy.spatial import cKDTree
from transfer import run, np

def trace(args):
    friction,seed=args
    data,_=run(False,friction)
    return data[:,0]+np.random.default_rng(seed).normal(0,.08,len(data))

def features(torque):
    x=np.lib.stride_tricks.sliding_window_view(torque,20)
    # Preserve within-window shape with four quarter-second means.
    block=x.reshape(-1,4,5).mean(axis=2)
    return np.column_stack([block,x.std(axis=1),np.ptp(x,axis=1),
                            np.abs(np.diff(x,axis=1)).mean(axis=1)])
def first(s,th):
    high=s>th
    hits=np.flatnonzero(high[2:]&high[1:-1]&high[:-2])
    return (hits[0]+3)/20 if len(hits) else np.nan
if __name__=='__main__':
    cases=[(.30,101),(.40,102),(.49,103),(.55,104),
           (1.,105),(1.5,106),(2.4,107),(3.3,108),(.32,24),(.53,61),(.405,73)]
    with ProcessPoolExecutor(2) as pool: signals=list(pool.map(trace,cases))
    x=[features(s) for s in signals[:8]]
    scale=np.vstack(x).std(axis=0)
    trees=[cKDTree(np.vstack(group)/scale) for group in [x[:4],x[4:]]]
    def score(s):
        f=features(s)/scale
        dh,dw=[tree.query(f,k=5)[0].mean(axis=1) for tree in trees]
        return np.r_[np.full(19,np.nan),dh/(dh+dw)]
    th=max(np.nanmax(score(s)) for s in signals[8:10])
    healthy=first(score(signals[10]),th)
    raw=np.load('work/transfer-wear.npz')['data'][:,0]
    test=score(raw+np.random.default_rng(52).normal(0,.08,len(raw)))
    alarm=first(test,th)
    print('threshold, healthy alarm, wear alarm, peak',th,healthy,alarm,np.nanmax(test))
    np.savez('work/classifier-scores.npz',threshold=th,score=test,alarm=alarm)
