from replay_setup import *
from PIL import Image,ImageDraw,ImageFont
import subprocess,json
from detector import prepare,scores,first_alarm
from protocol import HZ,SECONDS
base=Path('work/v1')
rows=[r for r in csv.DictReader((base/'data/observations.csv').open()) if r['episode']==case['episode']]
model=json.loads((base/'model.json').read_text())
score=scores(prepare(rows),np.array(model['weights']),np.array(model['signature']))
threshold=model['threshold_Nm']; alarm=first_alarm(score,threshold); onset=case['onset_s']
assert alarm==10.95 and onset==8
m.vis.global_.offwidth=800;m.vis.global_.offheight=560
for name in ["wall_rightcorner_visual", "wall_right_visual","wall_rear_visual"]:
    m.geom_group[m.geom(name).id]=5
renderer=mj.Renderer(m,height=560,width=800)
cam=mj.MjvCamera();cam.lookat[:]=[-.43,0,.81];cam.azimuth=73;cam.elevation=-11;cam.distance=2.82
opt=mj.MjvOption();opt.geomgroup[:]=[0,1,0,0,0,0];opt.sitegroup[:]=0
fontpath='/System/Library/Fonts/Supplemental/Arial.ttf'
boldpath='/System/Library/Fonts/Supplemental/Arial Bold.ttf'
fonts={(sz,b):ImageFont.truetype(boldpath if b else fontpath,sz) for sz in [14,16,18,20,24,30,34] for b in (0,1)}
ff=next(Path('work/mani').rglob('ffmpeg-macos-aarch64-v9.0'))
video='work/replay-finished.mp4'
W,H=1160,736
proc=subprocess.Popen([str(ff),'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','20','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','19','-preset','veryfast','-movflags','+faststart',video],stdin=subprocess.PIPE)
rng=np.random.default_rng(case['seed']);phase=rng.uniform(0,2*math.pi)
navy='#10252e'; light='#edf5f4'; muted='#abc2c5'; gold='#ffcc69'; coral='#ff9987';cyan='#6dd8d0'
errors=[]
for k in range(480):
    t=k/20
    if k:
        i=k-1;st=i/20
        tg=sim.rest.copy();tg[3]+=.30*math.sin(math.pi*st)
        q,v,x,tau=sim.step(tg,base_command(st,case['motion'],phase),.4+.024*(case['temp_C']-20)+wear(st,case))
        observed=tau+rng.normal(0,.08)
        errors.append(np.max(np.abs(np.array([q,x,observed])-[float(rows[i][key]) for key in ['angle_rad','base_forward_m','torque_Nm']])))
    renderer.update_scene(d,camera=cam,scene_option=opt)
    canvas=Image.new('RGB',(W,H),navy);canvas.paste(Image.fromarray(renderer.render()),(0,72))
    dr=ImageDraw.Draw(canvas)
    def text(x,y,s,size=18,color=light,b=0,anchor=None):
        dr.text((x,y),s,font=fonts[size,b],fill=color,anchor=anchor)
    text(24,17,'PandaOmron',34,light,1);text(248,28,'Joint wear benchmark v1',20,muted)
    text(W-25,26,'E035   /   HELD-OUT RUN',18,muted,1,'rt')
    x0=824
    text(x0,102,'SIMULATION TIME',16,muted,1);text(x0,129,f'{t:05.2f} s',34,light,1)
    state='Detector alarm' if t>=alarm else ('Wear ramp active' if t>=onset else 'Healthy baseline')
    color=coral if t>=alarm else gold if t>=onset else cyan
    text(x0,195,state,24,color,1)
    text(x0,239,'Panda elbow sweep',20,light,1)
    text(x0,270,'0.5 Hz   ·   joint 4',18,muted)
    text(x0,316,'Omron base motion',20,light,1)
    text(x0,348,'Forward frequency sweep',18,muted)
    text(x0,389,'0.45 kg payload   ·   29°C',18,light)
    dr.line((x0,435,1135,435),fill='#44606a')
    text(x0,460,'WEAR ONSET',16,gold,1);text(1135,457,'8.00 s',20,light,1,'rt')
    text(x0,505,'FIRST ALARM',16,coral,1);text(1135,502,'10.95 s' if t>=alarm else 'Pending',20,light,1,'rt')
    if t>=alarm:text(x0,553,'Detection delay   2.95 s',20,light,1)
    L,R=32,1128
    def xx(v):return L+(R-L)*v/24
    yy=676;dr.line((L,yy,R,yy),fill='#4b6770',width=4);dr.line((L,yy,xx(t),yy),fill=cyan,width=4)
    for val,c,lab,anchor in [(onset,gold,'Wear onset','rs'),(alarm,coral,'First alarm','ls')]:
        dr.line((xx(val),yy-10,xx(val),yy+10),fill=c,width=3);text(xx(val),yy-16,lab,16,c,1,anchor)
    dr.ellipse((xx(t)-5,yy-5,xx(t)+5,yy+5),fill=light)
    for tick in range(0,25,4):text(xx(tick),yy+14,f'{tick} s',14,muted,0,'mt')
    proc.stdin.write(canvas.tobytes())
    if k in [0,225]:canvas.resize((870,552)).save(f'work/replay-open-{k}.jpg')
proc.stdin.close();assert proc.wait()==0
assert max(errors)<1e-7,max(errors)
print('max replay discrepancy',max(errors),flush=True)
renderer.close();sim.env.close()
