from transfer_view import *
import subprocess
import cv2
source=cv2.VideoCapture('outputs/PandaOmron-two-table-live-detector.mp4')
assert source.get(cv2.CAP_PROP_FRAME_COUNT)==800
rec=np.load('work/transfer-wear.npz');states=rec['states'];data=rec['data']
result=np.load('work/classifier-scores.npz')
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
proc=subprocess.Popen([str(ff),'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1440x760','-r','20','-i','-','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-preset','veryfast','-movflags','+faststart','work/classifier-final.mp4'],stdin=subprocess.PIPE)
for k in range(800):
    t=k/HZ
    ok,frame=source.read()
    assert ok
    scene=Image.fromarray(cv2.cvtColor(frame[74:654,:840],cv2.COLOR_BGR2RGB))
    canvas=Image.new('RGB',(W,H),bg)
    canvas.paste(scene,(0,74));dr=ImageDraw.Draw(canvas)
    def text(x,y,msg,sz=18,col=fg,b=0,anchor=None):
        dr.text((x,y),msg,font=fonts[sz,b],fill=col,anchor=anchor)
    def line(x0,y0,x1,y1,color,width=1):
        dr.line((x0,y0,x1,y1),fill=color,width=width)
    text(24,17,'PandaOmron',36,fg,1);text(273,29,'Two-table pick and place',24,muted)
    text(1410,25,f'{t:05.2f} s  /  40.00 s',22,fg,1,'rt')
    text(870,94,'Drive-signal classifier',30,fg,1)
    text(871,142,'Nearest-neighbor wear score (0–1)',20,muted)
    L,R,T,B=922,1405,230,474
    def xx(t):return L+(R-L)*t/40
    ymax=1.0
    def yy(s):return B-(B-T)*s/ymax
    for y in np.linspace(0,ymax,6):
        line(L,yy(y),R,yy(y),grid);text(L-12,yy(y),f'{y:.1f}',16,muted,0,'rm')
    for x in [0,10,20,30,40]:
        text(xx(x),B+10,str(x),16,muted,0,'mt')
    text((L+R)//2,B+31,'Episode time (s)',16,muted,0,'mt')
    for xpos in range(L,R,13):line(xpos,yy(threshold),min(R,xpos+6),yy(threshold),white,2)
    for et,col in [(ONSET,gold),(alarm,red)]:
        if t>=et:line(xx(et),T,xx(et),B,col,2)
    if t>=ONSET:text(xx(ONSET)-4,T-12,'Wear onset',16,gold,1,'rs')
    if t>=alarm:text(xx(alarm)+4,T-12,'First alarm',16,red,1,'ls')
    points=[]
    for j in range(k):
        if np.isfinite(scores[j]):
            points.append((xx((j+1)/HZ), yy(scores[j])))
        else:
            if len(points)>1:dr.line(points, fill=teal,width=3)
            points=[]
    if len(points)>1:dr.line(points,fill=teal,width=3)
    v=scores[k-1] if k else np.nan
    text(871,550,'Live score',16,muted);text(871,576,f'{v:.3f}' if np.isfinite(v) else 'Collecting samples',24,teal,1)
    text(1120,550,'Dashed threshold',16,muted);text(1120,576,f'{threshold:.3f}',24,white,1)
    status='Healthy baseline' if t<ONSET else ('Alarm latched' if t>=alarm else 'Wear ramp active')
    text(870,622,status,20,teal if t<ONSET else gold if t<alarm else red,1)
    turn=int(t//10);u=t%10
    stage='Approach' if u<1 else 'Lower gripper' if u<2.3 else 'Grasp cube' if u<3.2 else 'Lift cube' if u<4.5 else 'Carry cube' if u<7.1 else 'Lower cube' if u<8.42 else 'Release and retract'
    text(24,674,f'Transfer {turn+1} of 4',24,fg,1)
    text(210,675,('Table A → Table B' if turn%2==0 else 'Table B → Table A')+'   ·   '+stage,22,muted)
    text(1410,675,'Wear onset  14.00 s' if t>=ONSET else 'Wear onset pending',20,gold if t>=ONSET else muted,0,'rt')
    if not np.isfinite(alarm) and k==799:text(1410,711,'No alarm during run',20,muted,1,'rt')
    if t>=alarm:text(1410,711,f'First alarm  {alarm:.2f} s    ·    Delay  {alarm-ONSET:.2f} s',20,red,1,'rt')
    for n in range(4):
        x=24+158*n;w=146
        line(x,725,x+w,725,grid,5)
        pct=np.clip((t-n*10)/10,0,1)
        if pct:line(x,725,x+w*pct,725,teal,5)
    if k in (123,325,550):canvas.resize((1008,532)).save(f'work/classifier-frame-{k}.jpg')
    proc.stdin.write(canvas.tobytes())
proc.stdin.close();assert proc.wait()==0
source.release()
