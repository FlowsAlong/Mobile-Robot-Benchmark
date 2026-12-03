from replay_setup import *
from xml.etree import ElementTree as ET
x=ET.fromstring(sim.env.model.get_xml())
print(ET.tostring(x.find(".//body[@name='table']")).decode()[:4500])
for i in range(m.nsite):
 print(i,m.site(i).name,d.site_xpos[i].round(2))
print(sim.env.robots[0].composite_controller._action_split_indexes)
print('griprot', [d.site_xmat[i].reshape(3,3).round(2) for i in range(m.nsite) if 'grip_site' in m.site(i).name])
print(sim.rest)
