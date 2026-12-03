import sys, math, copy
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).parent/'v1'))
from simulate import Robo
HZ=20
DURATION=40
ONSET=14.
THRESHOLD_SEEDS=[24,61,73,52]
def scene(xml):
    root=ET.fromstring(xml)
    world=root.find('worldbody'); a=world.find("body[@name='table']")
    a.set('pos','-0.025 -0.34 0.875')
    for g in a.findall('geom'):
        name=g.get('name')
        if 'leg' in name:
            x,y,z=map(float,g.get('pos').split());g.set('pos',f'{np.sign(x)*.125} {np.sign(y)*.115} -.4375');g.set('size','.013 .4375')
        else:g.set('size','.17 .16 .025')
    b=copy.deepcopy(a);b.set('pos','-0.025 0.34 0.875')
    for e in b.iter():
        if e.get('name'):e.set('name',e.get('name')+'_b')
    world.append(b)
    for g in root.iter('geom'):
        if g.get('name') in ('cube_g0','cube_g0_vis'):
            g.set('size','.023 .023 .023')
            if g.get('name').endswith('vis'):
                g.attrib.pop('material',None);g.set('rgba','0.98 0.36 0.05 1')
    return ET.tostring(root,encoding='unicode')
def smooth(x):
    x=np.clip(x,0,1);return x*x*(3-2*x)
def interp(t,knots):
    for (t0,v0),(t1,v1) in zip(knots,knots[1:]):
        if t<=t1:return v0+(v1-v0)*smooth((t-t0)/(t1-t0))
    return knots[-1][1]

class Transfer:
    def __init__(self):
        s=Robo(0,42);self.env=s.env
        self.env._xml_processors.append(scene); self.env.reset()
        self.m=m=self.env.sim.model._model; self.d=d=self.env.sim.data._data
        self.site=m.site('gripper0_right_grip_site').id; self.cube=m.body('cube_main').id
        self.arm=np.array([m.joint(f'robot0_joint{i}').qposadr.item() for i in range(1,8)])
        self.dof=np.array([m.joint(f'robot0_joint{i}').dofadr.item() for i in range(1,8)])
        self.base=m.joint('mobilebase0_joint_mobile_side').qposadr.item()
        cube=m.joint('cube_joint0').qposadr.item();d.qpos[cube:cube+7]=[-.055,-.34,.924,1,0,0,0]
        d.qpos[self.base]=-.23
        mj.mj_forward(m,d)
        self.ik=mj.MjData(m);self.rest=d.qpos[self.arm].copy();self.initial=d.site_xpos[self.site].copy()
        self.pickxy=np.array([-.055,-.34])
    def tick(self,k,worn,friction=.42):
        m,d=self.m,self.d
        t=k/HZ;turn=int(t//10);u=t%10;sgn=1 if turn%2==0 else -1
        ys=-.34*sgn;yd=-ys
        if u==0:self.pickxy=d.xpos[self.cube,:2].copy()
        dest=np.array([-.055,yd])
        xy=self.pickxy+(dest-self.pickxy)*smooth((u-4.5)/2.6)
        top=1.12
        low=.925
        z=interp(u,[(0,top),(1,top),(2.3,low),(3.2,low),(4.5,top),(7.1,top),(8.3,low+.002),(8.9,low+.002),(10,top)])
        pos=np.r_[xy,z]
        if t<1:pos=self.initial+(pos-self.initial)*smooth(t)
        # Index 4 closes in place before the elbow begins lifting.
        grip=1 if 2.3<=u<8.42 else -1
        by=(-.23*sgn)*(1-2*smooth((u-4.15)/3.25))
        bcmd=np.clip(8*(by-d.qpos[self.base]),-.95,.95)
        ik=self.ik;ik.qpos[:]=d.qpos
        R=np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,-1.]])
        for _ in range(8):
            mj.mj_kinematics(m,ik);mj.mj_comPos(m,ik)
            diff=np.r_[pos-ik.site_xpos[self.site],Rotation.from_matrix(R@ik.site_xmat[self.site].reshape(3,3).T).as_rotvec()]
            if np.linalg.norm(diff)<.0003:break
            a=np.zeros((3,m.nv));b=np.zeros_like(a);mj.mj_jacSite(m,ik,a,b,self.site)
            J=np.vstack([a[:,self.dof],b[:,self.dof]])
            inc=J.T@np.linalg.solve(J@J.T+.00025*np.eye(6),diff)
            ik.qpos[self.arm]+=np.clip(inc,-.12,.12)
        act=np.zeros(self.env.action_dim);act[:7]=ik.qpos[self.arm];act[9]=bcmd;act[11]=grip
        sev=(2.75*smooth((t-ONSET)/9) if worn else 0)
        elbow=self.dof[3];d.qfrc_applied[elbow]=-(friction+sev)*np.tanh(d.qvel[elbow]/.1)
        self.env.step(act)
        return [d.qfrc_actuator[elbow],*d.xpos[self.cube],*d.site_xpos[self.site],d.qpos[self.base]]
def run(worn,friction=.42):
    sim=Transfer();data=[];states=[sim.d.qpos.copy()]
    for k in range(HZ*DURATION):
        data.append(sim.tick(k,worn,friction));states.append(sim.d.qpos.copy())
    sim.env.close()
    return np.array(data),np.array(states)
if __name__=='__main__':
    data,states=run(True)
    np.savez('work/transfer-wear.npz',data=data,states=states)
    for t in [2.3,3,4.5,6,8.4,9.9,14.5,19.9,24.5,29.9,34.5,39.9]:
        print(t,data[round(t*HZ),1:].round(3))
