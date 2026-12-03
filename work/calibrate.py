import math
import numpy as np
from pilot import Robo
for amplitude in (0.35,0.45,0.5,0.6):
    sim=Robo(0)
    pos=[]
    for k in range(160):
        t=k*0.05
        target=sim.rest.copy()
        target[3]+=0.30*math.sin(math.pi*t)
        pos.append(sim.step(target,amplitude/0.2,t,0.3)[2])
    print(amplitude,np.ptp(pos),flush=True)
    sim.env.close()
