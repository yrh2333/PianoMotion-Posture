"""Three-joint FK. Each local increment follows its moving parent's frame."""
import math
import numpy as np

# Each row: local forward bend, side bend, axial turn, in degrees.
LOW=np.array([[0.,-9.,-30.],[0.,-8.,-30.],[0.,-10.,-35.]]).ravel()
HIGH=np.array([[15.,9.,30.],[12.,8.,30.],[15.,10.,35.]]).ravel()
SCALE=np.array([[12.,8.,25.],[10.,7.,25.],[12.,9.,30.]]).ravel()
SPEED=np.array([[28.,24.,36.],[24.,22.,36.],[28.,26.,42.]]).ravel()

def rotation(axis,degrees):
    x,y,z=np.asarray(axis,dtype=float);c=math.cos(math.radians(degrees));s=math.sin(math.radians(degrees));C=1-c
    return np.array([[x*x*C+c,x*y*C-z*s,x*z*C+y*s],
        [y*x*C+z*s,y*y*C+c,y*z*C-x*s],[z*x*C-y*s,z*y*C+x*s,z*z*C+c]])

def around(R,p):
    M=np.eye(4);M[:3,:3]=R;M[:3,3]=p-R@p;return M

class Spine:
    def __init__(self,data,right):
        self.nodes=data['spine_chain'];self.world=[np.array(n['world']) for n in self.nodes]
        self.pre=[np.array(n['pre']) for n in self.nodes]
        self.inverse_pre=[np.linalg.inv(m) for m in self.pre]
        self.basis=[np.array(n['basis']) for n in self.nodes]
        right=np.asarray(right,float);forward=np.cross([0.,0.,1.],right)
        self.frame=np.column_stack([right,forward,[0.,0.,1.]])

    def forward(self,q):
        T=np.eye(4);transforms=[T.copy()];local=[];world=[]
        for i,(pitch,side,yaw) in enumerate(np.asarray(q[:9]).reshape(3,3)):
            # yaw first defines the direction in which this segment then leans.
            R=rotation((0,0,1),yaw)@rotation((0,1,0),side)@rotation((1,0,0),-pitch)
            D=around(self.frame@R@self.frame.T,self.world[i][:3,3])
            # T @ D: the increment's axes follow all preceding spine joints.
            W=T@D@self.world[i]
            local.append(self.inverse_pre[i]@D@self.world[i])
            T=T@D;transforms.append(T.copy());world.append(W)
        return dict(transforms=transforms,local=local,world=world,rotation=T[:3,:3],delta=T)

    def totals(self,fk):
        R=self.frame.T@fk['rotation']@self.frame
        forward=R[:,1];heading=math.degrees(math.atan2(-forward[0],forward[1]))
        pitch=math.degrees(math.atan2(-forward[2],np.linalg.norm(forward[:2])))
        side=math.degrees(math.asin(float(np.clip(R[2,0],-1,1))))
        return np.array([pitch,side,heading])

    def deform(self,coords,weights,fk,extra=()):
        out=np.zeros((len(coords),3))
        for i,T in enumerate(list(fk['transforms'])+list(extra)):
            if not np.any(weights[:,i]):continue
            points=coords[:,i] if coords.ndim==3 else coords
            out+=weights[:,i,None]*(points@T[:3,:3].T+T[:3,3])
        return out
