from pathlib import Path
import subprocess
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
out=Path('outputs')
names=['two-table-live-detector','momentum-observer','friction-estimator','drive-classifier']
caps=[cv2.VideoCapture(str(out/f'PandaOmron-{name}.mp4')) for name in names]
assert all(c.get(7)==800 and c.get(5)==20 for c in caps)
ff=next(Path('work/mani').rglob('ffmpeg-macos-aarch64-v9.0'))
p=subprocess.Popen([str(ff),'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','20','-i','-','-c:v','libx264','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart','work/four-grid.mp4'],stdin=subprocess.PIPE)
bg='#10242d';fg='#edf4f3';muted='#abc0c3'
def font(size,bold=False):
    return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if bold else '')+'.ttf',size)
title=font(37,True);label=font(28,True);small=font(22)
alarms=[16.25,29.85,18.9,16.4]
for k in range(800):
    t=k/20
    canvas=Image.new('RGB',(1920,1080),bg);draw=ImageDraw.Draw(canvas)
    draw.text((28,20),'PandaOmron   /   Four-detector comparison',font=title,fill=fg)
    draw.text((1890,24),f'{t:05.2f} s  /  40.00 s',font=label,fill=fg,anchor='rt')
    for i,c in enumerate(caps):
        ok,f=c.read();assert ok
        frame=Image.fromarray(cv2.cvtColor(f,cv2.COLOR_BGR2RGB))
        if i==0:
            canvas.paste(frame.crop((0,74,840,654)),(0,180))
            canvas.paste(frame.crop((8,655,805,745)),(0,765))
            draw.text((22,902),'Wear onset   14.00 s',font=label,fill='#ffcd67')
            draw.text((22,950),'Gold marker   Wear onset     /     Coral marker   First alarm',font=small,fill=muted)
        x=854+(i%2)*531;y=89+(i//2)*490
        panel=frame.crop((852,82,1434,614)).resize((522,477),Image.Resampling.LANCZOS)
        canvas.paste(panel,(x,y))
        if i==0:
            draw.rectangle((x,y,x+520,y+45),fill=bg)
            draw.text((x+16,y+9),'Empirical torque baseline',font=label,fill=fg)
        if t>=alarms[i]:
            draw.text((x+368,y+465),f'Alarm  {alarms[i]:.2f} s',font=small,fill='#ffa38d',anchor='ls')
    p.stdin.write(canvas.tobytes())
p.stdin.close();assert p.wait()==0
for c in caps:c.release()
c=cv2.VideoCapture('work/four-grid.mp4')
assert c.get(7)==800 and c.get(5)==20
c.set(1,650);ok,im=c.read();assert ok and im.shape==(1080,1920,3)
cv2.imwrite('work/grid-check.jpg',cv2.resize(im,(960,540)))
c.release()
Path('work/four-grid.mp4').replace(out/'PandaOmron-four-detector-grid.mp4')
