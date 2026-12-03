import sys, os, csv, math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'v1'))
from simulate import Robo, wear, base_command, episodes
import mujoco as mj
import numpy as np
case=next(c for c in episodes() if c['episode']=='E035')
sim=Robo(case['payload_kg'],case['seed'])
m,d=sim.model,sim.data
