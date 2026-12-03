"""Frozen split and episode definitions for PandaOmron Wear v1."""
from itertools import product
import math

HZ = 20
SECONDS = 24
WARMUP = 6

def episodes():
    # Every operating point includes healthy controls. Seeds vary sensor noise
    # and base phase independently of health.
    splits = {
        "development": ([20, 40], [0, 1], ["parked", "sine"], ["healthy", "linear"]),
        "calibration": ([24, 36], [0.2, 0.8], ["parked", "sine"], ["healthy"]),
        "test": ([29, 46], [0.45, 1.25], ["two_tone", "chirp"],
                 ["healthy", "convex", "smoothstep"]),
    }
    counter = 0
    for split, (temps, masses, modes, profiles) in splits.items():
        repeats = 2 if split == "test" else 1
        for temp, mass, mode, profile, rep in product(temps,masses,modes,profiles,range(repeats)):
            counter += 1
            onset, duration, peak = {
                "healthy": (None,None,0),
                "linear": (8,8,2),
                "convex": ((7,9)[rep],(11,13)[rep],(1.15,1.65)[rep]),
                "smoothstep": ((8,10)[rep],(9,12)[rep],(2.4,1.85)[rep])
            }[profile]
            yield dict(episode=f"E{counter:03d}",split=split,temp_C=temp,payload_kg=mass,
                       motion=mode,profile=profile,rep=rep,seed=7010+counter,
                       onset_s=onset,duration_s=duration,peak_Nm=peak)

def wear(t, case):
    if case["profile"] == "healthy":
        return 0
    x = min(1, max(0, (t-case["onset_s"])/case["duration_s"]))
    shape = {"linear":x,"convex":x*x,"smoothstep":x*x*(3-2*x)}[case["profile"]]
    return case["peak_Nm"] * shape

def base_command(t, mode, phase):
    if mode == "parked":
        return 0
    if mode == "sine":
        return 0.53*math.sin(2*math.pi*0.40*t+phase)
    if mode == "two_tone":
        return 0.44*math.sin(2*math.pi*0.31*t+phase)+0.20*math.sin(2*math.pi*0.79*t)
    return 0.59*math.sin(2*math.pi*(0.20*t+0.009*t*t)+phase)
