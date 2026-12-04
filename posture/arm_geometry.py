"""Shared calibrated arm geometry for the distributed-spine solver.

Body transforms and optimization live solely in solver.py.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import ConvexHull

from paths import ROOT
sys.path.insert(0, str(ROOT / 'vendor'))
from performer.arm import Arm
from performer.kinematics import axis_matrix,basis,loc_rot_scale,mat3_q,q_axis,q_mat3,q_mul
from performer.contacts import segment_distances

def rotation(axis,degrees):return axis_matrix(axis,math.radians(float(degrees)))
def around(R,p):
    m=np.eye(4);m[:3,:3]=R;m[:3,3]=p-R@p;return m
def segment_distance(points,a,b):
    d=b-a;t=np.clip((points-a)@d/(d@d),0,1)
    return np.linalg.norm(points-(a+t[:,None]*d),axis=1)

class Solver:
    def __init__(self,folder):
        folder=Path(folder);self.data=json.loads((folder/'rig.json').read_text(encoding='utf-8'))
        self.arms={h:Arm(self.data['hands'][h],np.array(self.data['arm_world'])) for h in 'LR'}
        self.pivot=np.array(self.data['torso']['pivot'])
        keys=self.data['keyboard'];pitches=sorted(map(int,keys))
        centers=[(np.array(keys[str(p)]['bounds_min'])+np.array(keys[str(p)]['bounds_max']))/2 for p in (pitches[0],pitches[-1])]
        self.playing_right=centers[1]-centers[0];self.playing_right[2]=0;self.playing_right/=np.linalg.norm(self.playing_right)
        self.shoulders=self.data['shoulders']
        self.hand_axes={}
        world=np.array(self.data['arm_world']);bones=self.data['neutral_bones']
        for h,arm in self.arms.items():
            wrist=world@np.array(bones[arm.names['wrist']])
            names=self.data['hands'][h]['fingers']
            middle=(world@np.array(bones[names['3']['names'][0]]))[:3,3]
            index=(world@np.array(bones[names['2']['names'][0]]))[:3,3]
            little=(world@np.array(bones[names['5']['names'][0]]))[:3,3]
            forward=np.linalg.solve(wrist[:3,:3],middle-wrist[:3,3]);forward/=np.linalg.norm(forward)
            across=np.linalg.solve(wrist[:3,:3],index-little);normal=np.cross(forward,across);normal/=np.linalg.norm(normal)
            self.hand_axes[h]=(forward,np.cross(normal,forward),normal)
        for h,row in self.shoulders.items():
            for k in ('world','pre','upper_pre'):row[k]=np.array(row[k])
        with np.load(folder/'collision_source.npz') as z:
            self.coords=z['coords'].copy();ids=z['body_ids'];p=self.coords[ids]
            keep=(p[:,2]>self.pivot[2]+.02)&(p[:,2]<.91)
            self.body_points=p[keep];self.body_ids=ids[keep]
            self.hull=ConvexHull(self.body_points);self.planes=self.hull.equations
            # A single convex hull fills the natural waist/armpit concavities.
            # Overlapping height sections retain these spaces; exact native
            # triangle checks remain the independent final authority.
            self.sections=[]
            for lo,hi in ((.63,.71),(.69,.78),(.76,.85),(.83,.92)):
                part=self.body_points[(self.body_points[:,2]>=lo)&(self.body_points[:,2]<=hi)]
                if len(part)>=8:self.sections.append(ConvexHull(part).equations)
            self.radii={}
            for h,arm in self.arms.items():
                # Native neutral arm endpoint coordinates, measured from the
                # actual arm skin rather than a universal human arm radius.
                b=self.data['neutral_bones'];world=np.array(self.data['arm_world'])
                s,e,w=[(world@np.array(b[arm.names[k]]))[:3,3] for k in ('upper','elbow','wrist')]
                pts=self.coords[z[h+'_arm_ids']]
                d1=segment_distance(pts,s,e);d2=segment_distance(pts,e,w)
                self.radii[h]=np.array([np.quantile(d1[d1<d2],.95)+.002,np.quantile(d2[d2<=d1],.95)+.002])
        self.sample_upper=np.linspace(.30,1.,10)
        self.sample_lower=np.linspace(.02,.95,12)

    @staticmethod
    def elbow(s,w,arm,angle):
        d=w-s;dist=np.linalg.norm(d);u=d/max(dist,1e-8)
        legal=np.clip(dist,abs(arm.l1-arm.l2)+.0002,arm.l1+arm.l2-.0002)
        a=(arm.l1**2-arm.l2**2+legal**2)/(2*legal)
        radius=math.sqrt(max(0,arm.l1**2-a*a))
        down=np.array([0.,0.,-1.]);t=down-u*(down@u)
        if np.linalg.norm(t)<.01:t=np.array([arm.side,0.,0.])-u*arm.side*u[0]
        t/=np.linalg.norm(t);v=np.cross(u,t)
        radians=math.radians(angle)
        return s+a*u+radius*(t*math.cos(radians)+v*math.sin(radians)),dist

    def interarm_gaps(self,geom):
        points={h:[geom[h][k] for k in ('shoulder','elbow','wrist')] for h in 'LR'}
        starts=[];ends=[];other_starts=[];other_ends=[];radius=[]
        for a in (0,1):
            for b in (0,1):
                starts.append(points['L'][a]);ends.append(points['L'][a+1])
                other_starts.append(points['R'][b]);other_ends.append(points['R'][b+1])
                radius.append(self.radii['L'][a]+self.radii['R'][b])
        return segment_distances(np.array(starts),np.array(ends),np.array(other_starts),np.array(other_ends))-radius

    def arm_pose(self,h,vector,row):
        arm=self.arms[h];shoulder,elbow,wrist,pre=[row[k] for k in ('shoulder','elbow','wrist','pre')]
        upper_dir=(elbow-shoulder)/arm.l1;forearm_dir=(wrist-elbow)/arm.l2
        hinge=np.cross(upper_dir,forearm_dir);hinge=hinge/np.linalg.norm(hinge)*arm.polarity
        upper_q=q_mul(mat3_q(basis(hinge,upper_dir)@arm.rest_upper_basis.T),arm.rest_upper_q)
        lower_q=q_mul(mat3_q(basis(hinge,forearm_dir)@arm.rest_elbow_basis.T),arm.rest_elbow_q)
        upper=loc_rot_scale(shoulder,upper_q,arm.scale['upper']);lower=loc_rot_scale(elbow,lower_q,arm.scale['elbow'])
        twist=q_axis((0,1,0),vector[4]);twist4=np.eye(4);twist4[:3,:3]=q_mat3(twist)
        palm=loc_rot_scale(wrist,self.palm_q(h,vector),arm.scale['wrist'])
        before=lower@arm.elbow_twist_link@twist4@arm.twist_wrist_link
        return np.array([mat3_q(np.linalg.inv(pre)@upper),mat3_q(np.linalg.inv(upper@arm.upper_elbow_link)@lower),
            mat3_q(np.linalg.inv(before)@palm),twist])

    def palm_q(self,h,vector):
        q=self.arms[h].palm_q(vector[3],vector[4])
        if len(vector)>5:
            forward=q_mat3(q)@self.hand_axes[h][0]
            axis=np.cross(forward,np.array([0.,0.,1.]));axis/=np.linalg.norm(axis)
            q=q_mul(q_axis(axis,-vector[5]),q)
        return q
