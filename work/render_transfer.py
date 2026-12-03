from transfer_view import *
import subprocess
sim,renderer,opt,cam=setup_view()
cam.azimuth=150
rec=np.load('work/transfer-wear.npz');states=rec['states'];data=rec['data']
result=np.load('work/transfer-detector.npz')
scores=result['score'];threshold=float(result['threshold']);alarm=float(result['alarm'])
# Verify cube clearance, placement on the target, and release on every transfer.
for turn in range(4):
    epoch=data[200*turn:200*(turn+1)]
    dest=.34*(-1)**turn
    assert epoch[:,3].max()>1.09 and np.allclose(epoch[-1,1:4],[-.055,dest,.923],atol=.009)
    assert epoch[-1,6]-epoch[-1,3]>.15
W,H=1440,760
bg='#10242d';fg='#edf4f3';muted='#abc0c3';teal='#6fe0cc';gold='#ffcd67';red='#ffa38d'
grid='#3c5159'; white='#edf4f3'
fontdir=Path('/System/Library/Fonts/Supplemental')
fonts={(n,b):ImageFont.truetype(str(fontdir/('Arial Bold.ttf' if b else 'Arial.ttf')),n) for n in (14,16,18,20,22,24,26,30,36) for b in (0,1)}
ff=next(Path('work/mani').rglob('ffmpeg-macos-aarch64-v9.0'))
proc=subprocess.Popen([str(ff),'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1440x760','-r','20','-i','-','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-preset','veryfast','-movflags','+faststart','work/transfer-final.mp4'],stdin=subprocess.PIPE)
for k in range(800):
    t=k/HZ
    sim.d.qpos[:]=states[k];mj.mj_forward(sim.m,sim.d)
    renderer.update_scene(sim.d,cam,opt)
    scene=Image.fromarray(renderer.render())
    canvas=Image.new('RGB',(W,H),bg)
    canvas.paste(scene,(0,74));dr=ImageDraw.Draw(canvas)
    def text(x,y,msg,sz=18,col=fg,b=0,anchor=None):
        dr.text((x,y),msg,font=fonts[sz,b],fill=col,anchor=anchor)
    def line(x0,y0,x1,y1,color,width=1):
        dr.line((x0,y0,x1,y1),fill=color,width=width)
    text(24,17,'PandaOmron',36,fg,1);text(273,29,'Two-table pick and place',24,muted)
    text(1410,25,f'{t:05.2f} s  /  40.00 s',22,fg,1,'rt')
    # Magnified crop centered on the simulated cube using the same fixed camera.
    eye=renderer.scene.camera[0];eye2=renderer.scene.camera[1]
    cp=(np.array(eye.pos)+eye2.pos)/2;f=np.array(eye.forward);up=np.array(eye.up);right=np.cross(f,up)
    delta=sim.d.xpos[sim.cube]-cp
    scale=580/(2*np.tan(np.deg2rad(sim.m.vis.global_.fovy/2))*np.dot(delta,f))
    cx=int(420+scale*np.dot(delta,right));cy=int(290-scale*np.dot(delta,up))
    inset=scene.crop((cx-47,cy-52,cx+47,cy+18)).resize((188,140),Image.Resampling.LANCZOS)
    canvas.paste(inset,(18,92));dr.rectangle((17,91,206,232),outline=bg,width=2)
    dr.rectangle((17,232,206,259),fill=bg);text(27,235,'Gripper close-up',16,fg)
    text(870,94,'Elbow wear detector',30,fg,1)
    text(871,142,'1 s RMS torque residual (Nm)',20,muted)
    L,R,T,B=922,1405,230,474
    def xx(t):return L+(R-L)*t/40
    def yy(s):return B-(B-T)*s/2
    for y in [0,.5,1,1.5,2]:
        line(L,yy(y),R,yy(y),grid);text(L-12,yy(y),f'{y:.1f}',16,muted,0,'rm')
    for x in [0,10,20,30,40]:
        text(xx(x),B+10,str(x),16,muted,0,'mt')
    text((L+R)//2,B+31,'Episode time (s)',16,muted,0,'mt')
    for xpos in range(L,R,13):line(xpos,yy(threshold),min(R,xpos+6),yy(threshold),white,2)
    for et,col in [(ONSET,gold),(alarm,red)]:
        if t>=et:line(xx(et),T,xx(et),B,col,2)
    if t>=ONSET:text(xx(ONSET)-4,T-12,'Wear onset',16,gold,1,'rs')
    if t>=alarm:text(xx(alarm)+4,T-12,'First alarm',16,red,1,'ls')
    points=[(xx((j+1)/HZ),yy(scores[j])) for j in range(19,k)]
    if len(points)>=2:dr.line(points,fill=teal,width=3)
    if points:
        x,y=points[-1];dr.ellipse((x-4,y-4,x+4,y+4),fill=teal)
    v=scores[k-1] if k else np.nan
    text(871,550,'Live score',16,muted);text(871,576,f'{v:.3f} Nm' if np.isfinite(v) else 'Starting…',24,teal,1)
    text(1120,550,'Dashed threshold',16,muted);text(1120,576,f'{threshold:.3f} Nm',24,white,1)
    status='Healthy baseline' if t<ONSET else ('Wear ramp active' if t<alarm else 'Alarm latched')
    text(870,622,status,20,teal if t<ONSET else gold if t<alarm else red,1)
    turn=int(t//10);u=t%10
    stage='Approach' if u<1 else 'Lower gripper' if u<2.3 else 'Grasp cube' if u<3.2 else 'Lift cube' if u<4.5 else 'Carry cube' if u<7.1 else 'Lower cube' if u<8.42 else 'Release and retract'
    text(24,674,f'Transfer {turn+1} of 4',24,fg,1)
    text(210,675,('Table A → Table B' if turn%2==0 else 'Table B → Table A')+'   ·   '+stage,22,muted)
    text(1410,675,'Wear onset  14.00 s' if t>=ONSET else 'Wear onset pending',20,gold if t>=ONSET else muted,0,'rt')
    if t>=alarm:text(1410,711,'First alarm  16.25 s    ·    Delay  2.25 s',20,red,1,'rt')
    for n in range(4):
        x=24+158*n;w=146
        line(x,725,x+w,725,grid,5)
        pct=np.clip((t-n*10)/10,0,1)
        if pct:line(x,725,x+w*pct,725,teal,5)
    if k in (123,325,550):canvas.resize((1008,532)).save(f'work/transfer-frame-{k}.jpg')
    proc.stdin.write(canvas.tobytes())
proc.stdin.close();assert proc.wait()==0
renderer.close();sim.env.close()
