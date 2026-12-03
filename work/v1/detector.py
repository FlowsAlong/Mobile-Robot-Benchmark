"""Causal detector for a repeated two-second elbow trajectory."""
import numpy as np
from protocol import HZ, WARMUP

CYCLE = 2*HZ
START = WARMUP*HZ

def prepare(rows):
    # Only current and previous samples contribute to each feature row.
    x = np.array([float(r["base_forward_m"]) for r in rows])
    speed = np.diff(x,prepend=x[0])*HZ
    previous = np.r_[0.,speed[:-1]]
    base = np.column_stack((speed, previous, speed-previous,
                            [float(r["base_command"]) for r in rows]))
    torque = np.array([float(r["torque_Nm"]) for r in rows])
    phase = np.arange(len(rows)) % CYCLE
    def center(values):
        # Discard the startup cycle, average the next two healthy cycles.
        baseline = (values[CYCLE:2*CYCLE]+values[2*CYCLE:START])/2
        return values-baseline[phase]
    return phase,center(base),center(torque)

def residual(trace, weights):
    phase, base, torque = trace
    return torque-np.sum(base*weights[phase],axis=1)

def fit(development):
    healthy = [trace for profile,trace in development if profile=="healthy"]
    X = np.concatenate([t[1][START:] for t in healthy])
    y = np.concatenate([t[2][START:] for t in healthy])
    phase = np.arange(len(y)) % CYCLE
    weights = []
    for i in range(CYCLE):
        a,b = X[phase==i],y[phase==i]
        weights.append(np.linalg.solve(a.T@a+0.01*np.eye(a.shape[1]),a.T@b))
    weights = np.array(weights)
    worn = [residual(t,weights)[-2*CYCLE:].reshape(2,CYCLE)
            for profile,t in development if profile=="linear"]
    signature = np.concatenate(worn).mean(axis=0)
    signature /= np.sqrt(np.mean(signature**2))
    return weights, signature

def scores(trace, weights, signature):
    signed = residual(trace,weights)*signature[trace[0]]
    output = np.full(len(signed),np.nan)
    output[START+CYCLE-1:] = np.convolve(signed[START:],np.ones(CYCLE)/CYCLE,"valid")
    return output

def first_alarm(values, threshold):
    streak = 0
    for k, value in enumerate(values):
        streak = streak+1 if value>threshold else 0
        if streak == 3:
            return (k+1)/HZ
    return None
