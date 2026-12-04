"""Bounded continuous search for difficult two-handed chords, on the same rig."""
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

from cross_priority import CLEARANCE, CONTACT, Option, route_error, tier
from key_surface import elbow_circle
from review_solver import body_pose
from spine import LOW,HIGH


def rotate_z(points, degrees):
    c,s=np.cos(np.radians(degrees)),np.sin(np.radians(degrees))
    return points@np.array([[c,s,0.],[-s,c,0.],[0.,0.,1.]])


def pad_residual(points,palm):
    lo,hi,nlo,nhi,front,back,top=palm.rows.T
    x,y,z=points.T
    from performer.pose import NARROW_TRANSITION
    mix=1./(1.+np.exp(-np.clip((y-palm.ysplit)/NARROW_TRANSITION,-50,50)))
    return np.column_stack((x-np.clip(x,lo+mix*(nlo-lo),hi+mix*(nhi-hi)),
                            y-np.clip(y,front,back),z-top))


def refine(sampler, seed, palms, surface, primary,hands,values,state,depths):
    solver=sampler.solver
    source=np.array([p.target for p in palms])
    geometry,_=solver.geometry(seed.q,dict(zip('LR',seed.wrists)))
    heading=np.sign(sampler.sides[primary])
    totals=seed.q[:9].reshape(3,3).sum(axis=0)
    x=list(totals)+list(seed.q[9:11])
    lower=[0.,-24.,0. if heading>0 else -80.,-18.,-18.]
    upper=[20.,24.,80. if heading>0 else 0.,28.,28.]
    max_z=surface.height-.00065
    for j,h in enumerate('LR'):
        shoulder,elbow,wrist=[geometry[h][k] for k in ('shoulder','elbow','wrist')]
        u=(elbow-shoulder)/sampler.lengths[j,0]
        f=(wrist-elbow)/sampler.lengths[j,1]
        cap=np.degrees(np.arccos(np.clip((shoulder[2]-max_z[j])/sampler.lengths[j,0],-1.,1.)))
        x.extend([np.degrees(np.arctan2(u[1],u[0])),np.degrees(np.arccos(np.clip(-u[2],-1,1)))/max(cap,1.),
                  np.degrees(np.arctan2(f[1],f[0])),np.degrees(np.arcsin(np.clip(f[2],-1,1))),seed.wrists[j,3]])
        lower.extend([-360.,.015,-360.,-75.,-80.]);upper.extend([360.,1.,360.,75.,80.])
    start=np.clip(x,np.array(lower)+1.e-6,np.array(upper)-1.e-6)
    derivatives=[]
    for h,p in zip('LR',palms):
        hand=hands.solvers[h];hand.pitch=p.target[5]
        matrix=hand.palm(p.target[:3],p.target[3],p.target[4])
        jac=[];bounds=[]
        for index,d in enumerate(state[h]):
            columns=[]
            for k in range(4):
                copy={**values[h],d:values[h][d].copy()};copy[d][k]+=.2
                point=hand.contact_point(hand.pad_world(d,copy,matrix))
                columns.append((point-p.pads[index])/.2)
            jac.append(np.array(columns).T)
            f=hands.rig.fingers[h][d]
            bounds.append([np.maximum(-18.,f.lower-values[h][d]),np.minimum(18.,f.upper-values[h][d])])
        jac=np.asarray(jac);jt=jac.transpose(0,2,1)
        derivatives.append((jac,jt@np.linalg.inv(jac@jt+np.eye(3)*1.e-7),np.array(bounds)))
    gap_bias=np.zeros(2)

    def evaluate(v,finish=False):
        q=seed.q.copy()
        q[:9]=np.clip(q[:9]+body_pose(*(v[:3]-totals))[:9],LOW,HIGH)
        q[9:11]=v[3:5]
        shoulders,chest,axes=sampler.body(tuple(q[:11]))
        rows=[np.maximum(0.,abs(axes)-[23.5,25.5,81.5])/.2,
              np.array([v[0]/20.,v[1]/24.,v[2]/80.])*.18]
        wrists=source.copy();elbows=[];units=[];miss=[];debt=[];drift=[];fingers={};approx_gap=[]
        for j,h in enumerate('LR'):
            l1,l2=sampler.lengths[j];s=shoulders[j];p=palms[j]
            az,frac,fa,fp,yaw=v[5+j*5:10+j*5]
            cap=np.arccos(np.clip((s[2]-max_z[j])/l1,-1.,1.))
            a=frac*cap
            az,fa,fp=np.radians((az,fa,fp))
            u=np.array([np.cos(az)*np.sin(a),np.sin(az)*np.sin(a),-np.cos(a)])
            f=np.array([np.cos(fa)*np.cos(fp),np.sin(fa)*np.cos(fp),np.sin(fp)])
            e=s+l1*u;w=e+l2*f
            elbows.append(e);units.append(u)
            wrists[j,:3]=w;wrists[j,3]=yaw
            pads=w+rotate_z(p.pads-p.target[:3],yaw-p.target[3])
            jac,inverse,bounds=derivatives[j]
            yaw_delta=yaw-p.target[3];change=np.zeros((len(pads),4))
            for _ in range(2):
                correction=rotate_z(-pad_residual(pads,p),-yaw_delta)
                change=np.clip(change+np.einsum('dij,dj->di',inverse,correction),bounds[:,0],bounds[:,1])
                pads=w+rotate_z(p.pads-p.target[:3]+np.einsum('dij,dj->di',jac,change),yaw_delta)
            rows.append(change.ravel()/30.)
            if finish:
                fingers[h]={d:v.copy() for d,v in values[h].items()}
                for d,dv in zip(state[h],change):fingers[h][d]+=dv
                before=hands.evaluate(h,wrists[j],values[h],state[h],depths)
                after=hands.evaluate(h,wrists[j],fingers[h],state[h],depths)
                if after[0]>=before[0] or after[1]>max(.001,before[1]+.00015):
                    fingers[h]=values[h]
                hand=hands.solvers[h];hand.pitch=wrists[j,5];matrix=hand.palm(w,yaw,wrists[j,4])
                pads=np.array([hand.contact_point(hand.pad_world(d,fingers[h],matrix)) for d in state[h]])
            r=pad_residual(pads,p);error=np.linalg.norm(r,axis=1).max()
            miss.append(error)
            # Translation that would align the planted fingers, at this yaw.
            correction=(r.max(axis=0)+r.min(axis=0))/2
            drift.append(np.linalg.norm(correction) if error>CONTACT else 0.)
            rows.append(r.ravel()/(.0018 if j==primary else .0024))
            F,A,N=solver.palm_axes(h,tuple(wrists[j]))
            lat=np.degrees(np.arctan2(f@A,f@F));flex=np.degrees(np.arcsin(np.clip(f@N,-1,1)))
            wrench=max(0.,(-20.-lat)/12.,(lat-45.)/12.,(abs(flex)-45.)/12.)
            if j==primary:
                wrench=max(wrench,float(route_error(float(sampler.sides[j]*u@chest[:,0]),u@chest[:,1],
                    np.asarray(f@sampler.forward),sampler.sides[j]*(e@sampler.right-surface.lateral[j]),
                    np.degrees(fp),np.mean(p.rows[:,4:6])-s[1],l2)))
            debt.append(wrench)
            rows.append(np.array([wrench*3.5,max(0.,np.linalg.norm(w-s)-l1-l2+.0008)/.0005,
                                max(0.,e[2]-max_z[j])/.001,max(0.,np.degrees(a)-45.)/35.]))
            pts=np.array([s+k*(e-s) for k in (.35,.65,1.)]+[e+k*(w-e) for k in (.15,.55,.9)])
            cells=((pts-shoulders.mean(axis=0))@(chest@solver.spine.frame.T)+sampler.rest_center-sampler.origin)/sampler.cell
            gaps=map_coordinates(sampler.field,cells.T,order=1,mode='constant',cval=.12,prefilter=False)-np.repeat(sampler.radii[j],3)
            approx_gap.append(gaps.min())
            rows.append(np.maximum(0.,.009+gap_bias[j]-gaps)/.002)
        if not finish:
            return np.concatenate(rows),np.array(approx_gap)
        w=wrists[:,:3]
        dist,axis,center,radius,_,_=elbow_circle(shoulders,w,sampler.lengths)
        if np.any(dist>sampler.spans-.00020) or np.any(np.asarray(elbows)[:,2]>max_z+1e-8) or np.any(abs(axes)>[24.,26.,82.]):
            return None
        down=np.array([0.,0.,-1.])
        for j in range(2):
            t=down+axis[j]*axis[j,2]
            if np.linalg.norm(t)<.01:
                alt=np.array([sampler.sides[j],0.,0.]);t=alt-axis[j]*(alt@axis[j])
            t/=np.linalg.norm(t);d=elbows[j]-center[j]
            q[11+j]=np.degrees(np.arctan2(d@np.cross(axis[j],t),d@t))
        geom,_=solver.geometry(q,dict(zip('LR',wrists)))
        gap=np.array([geom[h]['gap'].min() for h in 'LR'])
        inter=solver.interarm_gaps(geom).min()
        contact=np.array(miss)
        violation=np.maximum.reduce([np.array(debt),(CLEARANCE-gap)/.006,
                                   (contact-CONTACT)/.005,np.full(2,(CLEARANCE-inter)/.006),np.zeros(2)])
        a,b=violation[primary],violation[1-primary]
        return Option(q,wrists,np.array(drift),axes,np.array(units),tier(a,b),
                      float(.8*(v[0]/12)**2+.45*(v[1]/10)**2+.2*(v[2]/45)**2),
                      2,seed.crossed,float(a),float(b),contact,gap,fingers)

    gap_bias[:]=np.clip(evaluate(start)[1]-seed.gap,0.,.035)
    result=least_squares(lambda v:evaluate(v)[0],start,bounds=(lower,upper),x_scale='jac',max_nfev=28,
                         ftol=.002,xtol=.00025)
    feasible=[option for fraction in (1.,.8,.5)
              if (option:=evaluate(start+fraction*(result.x-start),True)) is not None]
    return min(feasible,key=lambda o:(o.rank,o.primary_error+o.secondary_error)) if feasible else None
