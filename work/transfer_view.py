from transfer import *
from PIL import Image, ImageDraw,ImageFont
def setup_view():
    sim=Transfer()
    m=sim.m
    m.vis.global_.offwidth=840;m.vis.global_.offheight=580
    for i in range(m.ngeom):
        if m.geom(i).name.startswith('wall_'):m.geom_group[i]=5
    for name,col in [('table_visual',[.31,.58,.59,1]),('table_visual_b',[.38,.46,.62,1])]:
        g=m.geom(name);g.matid[0]=-1;g.rgba[:]=col
    renderer=mj.Renderer(m,height=580,width=840)
    opt=mj.MjvOption();opt.geomgroup[:]=[0,1,0,0,0,0];opt.sitegroup[:]=0
    cam=mj.MjvCamera();cam.lookat[:]=[-.27,0,.82];cam.elevation=-19;cam.distance=2.75;cam.azimuth=150
    return sim,renderer,opt,cam
if __name__=='__main__':
    s,r,o,c=setup_view()
    a=np.load('work/transfer-wear.npz')['states']
    page=Image.new('RGB',(960,660))
    for j,az in enumerate([30,145,175,-155]):
        c.azimuth=az;s.d.qpos[:]=a[123];mj.mj_forward(s.m,s.d);r.update_scene(s.d,c,o)
        img=Image.fromarray(r.render()).resize((480,330))
        ImageDraw.Draw(img).text((0,0),str(az),fill='white')
        page.paste(img,((j%2)*480,(j//2)*330))
    page.save('work/transfer-views.jpg');r.close()
