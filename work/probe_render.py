from replay_setup import *
from PIL import Image
for i in range(m.ngeom):
 if m.geom_group[i]==1 or m.geom_group[i]==0:
  print(i,m.geom(i).name,m.body(m.geom_bodyid[i]).name, m.geom_type[i],np.round(d.geom_xpos[i],2),flush=True)
m.vis.global_.offwidth=1000
m.vis.global_.offheight=640
r=mj.Renderer(m,height=640,width=1000)
c=mj.MjvCamera()
c.lookat[:]=[-.52,0,.64]
c.azimuth=145;c.elevation=-12;c.distance=2.65
o=mj.MjvOption();o.geomgroup[:]=[0,1,0,0,0,0]
r.update_scene(d,camera=c,scene_option=o)
Image.fromarray(r.render()).save('work/replay-camera.jpg')
