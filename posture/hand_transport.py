"""Experimental palm transport, preserving note ownership and contact regions.

Original global yaw bounds are not anatomical wrist limits. The experimental
worker may rotate a palm globally while the arm solver limits its *relative*
wrist bend. Production module files and the planner are never changed.
"""
import json
import math
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import least_squares
from solver import ROOT,rotation,around,q_mat3
from performer.kinematics import Rig
from performer.regions import performer_solvers
from performer import pose as POSE
import anatomy
from numerics import bounded_delta
from performer.checks import BRUSH_DEPTH
from guarded_heightfield import GuardedHeightfield

class PalmSolver(POSE.PoseSolver):
    def palm(self,wrist,yaw,roll):
        m=super().palm(wrist,yaw,roll)
        if self.pitch:
            forward=(m[:3,:3]@self.forward_local);forward/=np.linalg.norm(forward)
            axis=np.cross(forward,[0.,0.,1.]);axis/=np.linalg.norm(axis)
            from performer.kinematics import axis_matrix
            m[:3,:3]=axis_matrix(axis,-math.radians(self.pitch))@m[:3,:3]
        return m

class Transport:
    def __init__(self,assets,body_solver):
        self.rig=Rig(Path(assets)/'rig.json');base=performer_solvers(self.rig)
        self.solvers={}
        for h in 'LR':
            p=PalmSolver(self.rig,h,base[h].regions,GuardedHeightfield(base[h].heightfield))
            p.pitch=0.;p.forward_local=body_solver.hand_axes[h][0]
            p.key_boxes=[(pitch,np.array(key['bounds_min']),np.array(key['bounds_max'])) for pitch,key in p.regions.keys.items()]
            self.solvers[h]=p
        self.body=body_solver

    def evaluate(self,h,vector,values,active,depths,allow_brush=False):
        p=self.solvers[h];p.pitch=float(vector[5]);palm=p.palm(vector[:3],vector[3],vector[4]);brush={}
        if allow_brush:
            for d,pitch in active.items():
                clear=(palm@p.local_clearance(d,values))[:3].T;hard,wanted=p.heightfield.split(clear,depths,pitch)
                for key,depth in wanted.items():brush[key]=max(brush.get(key,0.),min(BRUSH_DEPTH,depth+.0001))
        actual=dict(depths);actual.update(brush)
        error=max((np.linalg.norm(p.regions.residual(pitch,depths.get(pitch,0.),p.contact_point(p.pad_world(d,values,palm)))) for d,pitch in active.items()),default=0.)
        clearance=max(float(p.clearance_residual(d,values,palm,actual,active.get(d)).max(initial=0)*.0005) for d in range(1,6))
        return float(error),clearance,brush

    def points(self,h,vector,values,active,depths):
        p=self.solvers[h];p.pitch=float(vector[5]) if len(vector)>5 else 0.;palm=p.palm(*[vector[:3],vector[3],vector[4]])
        out={}
        for d in range(1,6):
            point=p.contact_point(p.pad_world(d,values,palm))
            if d in active:
                err=p.regions.residual(active[d],depths.get(active[d],0.),point)
                point=point+err*np.array([1.,1.,-1.])
            out[d]=point
        return out

    def adjust(self,h,vector,values,active,depths,yaw,pitch,previous=None,soft_weights=None,_retry=True,other_wrist=None,forearm_hint=None,arm_context=None,allow_brush=False,orientation_window=None,fixed_palm=False):
        if arm_context is not None and arm_context.get('phase')!='preflight':raise ValueError('Body-guided hand candidates are permitted only before target freezing')
        natural_angle=None
        if arm_context is not None:
            probe=dict(arm_context['targets'])
            # Previous hands are a continuity prior, never the current reach
            # target. At a cross-body transition they can lie on the opposite
            # side and incorrectly suppress the new frame's elbow guidance.
            geometry,_=self.body.geometry(arm_context['q'],probe)
            if not anatomy.passed(geometry[h]['anatomy']):
                natural_angle,natural_yaw=self.body.natural_seed(arm_context['q'],h,probe)
                if _retry:yaw=natural_yaw
        p=self.solvers[h];points=self.points(h,vector,values,active,depths);p.pitch=pitch
        hint=np.r_[vector[:3],yaw,vector[4],pitch]
        # Keep the active pad centroid roughly stationary while changing the
        # palm frame. This is only an initial guess; actual contacts are solved.
        digits=list(active) or list(range(1,6));palm=p.palm(hint[:3],hint[3],hint[4])
        shift=np.mean([points[d]-p.contact_point(p.pad_world(d,values,palm)) for d in digits],axis=0)
        hint[:3]+=shift
        if fixed_palm:hint=np.r_[vector[:3],yaw,vector[4],pitch]
        nearby=[(key,lo,hi) for key,lo,hi in p.key_boxes if hi[0]>=hint[0]-.17 and lo[0]<=hint[0]+.17]
        obstacles={}
        for d in range(1,6):
            boxes=[(lo,hi-np.array([0.,0.,depths.get(key,0.)+(.0008 if key==active.get(d) else (BRUSH_DEPTH if allow_brush and d in active and depths.get(key,0.)==0 else 0.))])) for key,lo,hi in nearby]
            obstacles[d]=(np.array([a for a,b in boxes]),np.array([b for a,b in boxes]))
        seed={d:np.array(v) for d,v in values.items()}
        start=seed if previous is None else previous
        # A rotated palm can move its wrist by nearly twice its finger reach
        # while keeping the same key contacts. The old +/-8 cm box was centred
        # on the rejected wrist pose and blocked this legitimate transport.
        hand_reach=max(float(np.linalg.norm((palm[:3,:3]@p.local_pad(d,values)[:3]).T,axis=1).max()) for d in range(1,6))
        travel=max(.08,2.*hand_reach)
        lower=np.r_[vector[:3]-travel,-80.,-20.,-5.,np.concatenate([self.rig.fingers[h][d].lower for d in range(1,6)])]
        upper=np.r_[vector[:3]+travel,80.,20.,30.,np.concatenate([self.rig.fingers[h][d].upper for d in range(1,6)])]
        if orientation_window is not None:
            if np.ndim(orientation_window)==0:orientation_window=(yaw-orientation_window,yaw+orientation_window)
            lower[3]=max(lower[3],orientation_window[0]);upper[3]=min(upper[3],orientation_window[1])
        x=np.r_[hint,np.concatenate([start[d] for d in range(1,6)])]
        if not fixed_palm and arm_context is not None and natural_angle is None and previous is not None and '_wrist' in previous:
            x[:6]=previous['_wrist'][:6]
        if arm_context is not None:
            lower=np.r_[lower,-360.];upper=np.r_[upper,360.]
            x=np.r_[x,arm_context['q'][self.body.elbow_index(h)] if natural_angle is None else natural_angle]
        def arm_geometry(v):
            q=arm_context['q'].copy();q[self.body.elbow_index(h)]=v[26]
            targets=dict(arm_context['targets']);targets[h]=v[:6]
            return self.body.geometry(q,targets)[0]
        def output(v):return v[:6].copy() if arm_context is None else np.r_[v[:6],v[26]]
        previous_arm=None
        if arm_context is not None and 'previous_q' in arm_context and 'previous_targets' in arm_context:
            previous_arm=self.body.geometry(arm_context['previous_q'],arm_context['previous_targets'])[0][h]
        def upper_step(row):
            if previous_arm is None:return 0.
            a=previous_arm['elbow']-previous_arm['shoulder'];b=row['elbow']-row['shoulder']
            return float(np.degrees(np.arccos(np.clip(a@b/(np.linalg.norm(a)*np.linalg.norm(b)),-1,1))))
        def quality_of(v,error,clearance):
            score=max(error/.00075,clearance/.0009)
            if arm_context is not None:
                geom=arm_geometry(v);r=geom[h];arm=self.body.arms[h]
                score=max(score,(.004-float(r['gap'].min()))/.003,
                    (.004-float(self.body.interarm_gaps(geom).min()))/.003,
                    anatomy.wrist_quality(r['wrist_lateral'],r['wrist_flex']),
                    (.0035-(arm.l1+arm.l2-r['distance']))/.002)
                ar=r['anatomy'];score=max(score,(ar['upper_to_down_degrees']-42)/3,(ar['elbow_above_wrist_m']-.0005)/.0015)
                if previous_arm is not None:score=max(score,(upper_step(r)-25.)/5.)
                if ar['cross_body']:
                    score=max(score,(-.08*arm.l1-ar['upper_outward_m'])/(.02*arm.l1),
                        (.015-ar['upper_forward_m'])/.015,(ar['elbow_above_wrist_m']-.0005)/.0015,
                        (abs(ar['forearm_pitch_degrees'])-10)/5)
            return score
        def unpack(v):return {d:v[6+4*(d-1):10+4*(d-1)] for d in range(1,6)}
        block_slices={}
        def residual(v,only=None,reference=None):
            vals=unpack(v);p.pitch=float(v[5]);palm=p.palm(v[:3],v[3],v[4]);rows=[(v[:3]-hint[:3])/.025*.12,
                np.array([(v[3]-yaw)/10*.20,(v[4]-vector[4])/15*.10,(v[5]-pitch)/10*.15])]
            if previous is not None and '_wrist' in previous:
                prior=previous['_wrist'];rows.extend([(v[:3]-prior[:3])/.012*.5,(v[3:6]-prior[3:6])/10*.3])
            if other_wrist is not None:
                minimum=sum(self.body.radii[side][1] for side in 'LR')+.004
                rows.append(np.array([max(0,minimum-np.linalg.norm(v[:3]-other_wrist))/.001*5]))
            if forearm_hint is not None:
                direction=v[:3]-forearm_hint;direction/=max(np.linalg.norm(direction),1e-9)
                q=self.body.palm_q(h,v[:6]);F,A,N=[q_mat3(q)@a for a in self.body.hand_axes[h]]
                lateral=math.degrees(math.atan2(float(direction@A),float(direction@F)))
                flex=math.degrees(math.asin(float(np.clip(direction@N,-1,1))))
                rows.append(anatomy.wrist_residual(lateral,flex))
            if arm_context is not None:
                geom=arm_geometry(v);r=geom[h];arm=self.body.arms[h]
                rows.extend([np.maximum(0,.004-r['gap'])/.002*5,
                    np.maximum(0,.004-self.body.interarm_gaps(geom))/.002*5,
                    np.array([max(0,r['distance']-arm.l1-arm.l2+.002),max(0,abs(arm.l1-arm.l2)+.002-r['distance'])])/.002*8,
                    anatomy.wrist_residual(r['wrist_lateral'],r['wrist_flex']),
                    np.array([((v[26]-arm_context['q'][self.body.elbow_index(h)]+180)%360-180)/90*.2])])
                rows.append(anatomy.residual(r['anatomy']))
                if previous_arm is not None:rows.append(np.array([max(0,upper_step(r)-29.)/2.*5.]))
            for d in range(1,6):
                if only is not None and d not in only:
                    rows.append(reference[block_slices[d]]);continue
                begin=sum(len(row) for row in rows)
                weight=1. if d in active else (soft_weights or {}).get(d,.002)
                point=p.contact_point(p.pad_world(d,vals,palm))
                if d in active:
                    # Keep the same key and depth, allowing the pad to move
                    # inside its valid region instead of pinning old XY points.
                    rows.append(p.regions.residual(active[d],depths.get(active[d],0.),point)/.0001)
                    rows.append((point-points[d])/.02*.06)
                else:rows.append((point-points[d])/.0005*weight*.1)
                rows.append((vals[d]-seed[d])/50*.035)
                clearance=p.clearance_residual(d,vals,palm,depths,active.get(d),brush=allow_brush and d in active)
                rows.append(np.maximum(0,clearance-.6)*3.)
                # A raster height field has no sideways derivative: a finger
                # under a neighbouring black key can only be pushed upward.
                # Continuous box barriers also offer the correct escape past
                # that key's front/side edges. Exact native skin remains the gate.
                clear=(palm@p.local_clearance(d,vals))[:3].T
                lo,hi=obstacles[d]
                if len(lo):
                    gaps=np.stack([clear[None,:,0]-lo[:,None,0]+.0015,hi[:,None,0]-clear[None,:,0]+.0015,
                        clear[None,:,1]-lo[:,None,1]+.0015,hi[:,None,1]-clear[None,:,1]+.0015,
                        hi[:,None,2]-clear[None,:,2]-.0003],axis=-1)
                    # One union-of-obstacles residual per skin point keeps the
                    # least-squares system small; every nearby key is tested.
                    rows.append(np.maximum(0,gaps.min(axis=-1).max(axis=0))/.0005*2.)
                block_slices[d]=slice(begin,sum(len(row) for row in rows))
            return np.concatenate(rows)
        steps=np.r_[np.full(3,1e-5),.02,.02,.02,np.full(20,.02)]
        if arm_context is not None:steps=np.r_[steps,.02]
        def jacobian(v,columns=None):
            r0=residual(v);jac=np.zeros((len(r0),len(v)))
            for j in (range(len(steps)) if columns is None else columns):
                step=steps[j]
                v1=v.copy();v1[j]+=bounded_delta(v[j],step,lower[j],upper[j])
                only=None
                if 6<=j<26:
                    owner=1+(j-6)//4
                    only={d for d in range(1,6) if owner==d or owner in p.pad_digits[d] or owner in p.clearance_digits[d]}
                r1=residual(v1,only,r0)
                if getattr(self,'verify_jacobian',False):
                    if not np.allclose(r1,residual(v1),atol=1e-9,rtol=1e-9):raise AssertionError('Finger dependency Jacobian mismatch')
                jac[:,j]=(r1-r0)/(v1[j]-v[j])
            self.verify_jacobian=False
            return jac
        x=np.clip(x,lower+1e-8,upper-1e-8)
        if fixed_palm:
            # A held thumb can remain on its key while new chord fingers join.
            # Fit only fingers first; a failed fit is returned for the caller
            # to reject, never silently expanded into a moving wrist.
            base=x.copy();base[:6]=hint[:6]
            def fixed_vector(v):
                trial=base.copy();trial[6:26]=v;return trial
            fit=least_squares(lambda v:residual(fixed_vector(v)),base[6:26],
                jac=lambda v:jacobian(fixed_vector(v),range(6,26))[:,6:26],bounds=(lower[6:26],upper[6:26]),
                max_nfev=20,ftol=1e-7,xtol=1e-7,gtol=1e-6)
            trial=fixed_vector(fit.x);vals=unpack(trial)
            error,_,_=self.evaluate(h,trial[:6],vals,active,depths,allow_brush)
            return output(trial),vals,float(error)
        # A single active contact often transports exactly by the centroid
        # shift above. Accept a genuinely clear, accurate seed before spending
        # iterations changing all 20 finger variables.
        direct=x.copy();direct[6:26]=np.concatenate([seed[d] for d in range(1,6)])
        direct=np.clip(direct,lower+1e-8,upper-1e-8)
        direct_values=unpack(direct);de,dc,_=self.evaluate(h,direct[:6],direct_values,active,depths,allow_brush)
        if de<=.0004 and dc<=.0006 and quality_of(direct,de,dc)<=1:
            return output(direct),direct_values,de
        # When the arm is already feasible, try moving just the fingers first.
        # Repeated notes change key travel without requiring a new shoulder or
        # elbow branch. Full joint fitting remains the fallback when needed.
        if arm_context is not None:
            initial_geometry=arm_geometry(x)
            initial=initial_geometry[h]
            if (anatomy.passed(initial['anatomy']) and
                    anatomy.wrist_passed(initial['wrist_lateral'],initial['wrist_flex'])):
                base=x.copy()
                def finger_vector(v):
                    trial=base.copy();trial[6:26]=v;return trial
                fixed=least_squares(lambda v:residual(finger_vector(v)),x[6:26],
                    jac=lambda v:jacobian(finger_vector(v),range(6,26))[:,6:26],bounds=(lower[6:26],upper[6:26]),
                    max_nfev=45,ftol=1e-7,xtol=1e-7,gtol=1e-6)
                trial=finger_vector(fixed.x);vals=unpack(trial)
                error,clearance,_=self.evaluate(h,trial[:6],vals,active,depths,allow_brush)
                if quality_of(trial,error,clearance)<=1:
                    return output(trial),vals,float(error)
                x=trial
        result=least_squares(residual,x,bounds=(lower,upper),
            jac=jacobian,max_nfev=30 if arm_context is not None else 45,ftol=1e-6,xtol=1e-6,gtol=1e-5)
        vals=unpack(result.x);p.pitch=float(result.x[5]);palm=p.palm(result.x[:3],result.x[3],result.x[4])
        error,clearance,_=self.evaluate(h,result.x[:6],vals,active,depths,allow_brush)
        if quality_of(result.x,error,clearance)>1:
            result=least_squares(residual,result.x,bounds=(lower,upper),jac=jacobian,
                max_nfev=40 if arm_context is not None else 100,ftol=1e-8,xtol=1e-8,gtol=1e-7)
            vals=unpack(result.x);p.pitch=float(result.x[5]);palm=p.palm(result.x[:3],result.x[3],result.x[4])
            error,clearance,_=self.evaluate(h,result.x[:6],vals,active,depths,allow_brush)
        if quality_of(result.x,error,clearance)>1 and _retry:
            best=(output(result.x),vals,float(error));quality=quality_of(result.x,error,clearance)
            for angle in (float(result.x[3]),float(result.x[3]-15),float(result.x[3]+15),0.):
                cold=self.adjust(h,vector,values,active,depths,float(np.clip(angle,-70,70)),float(result.x[5]),None,None,False,other_wrist,forearm_hint,arm_context,allow_brush,orientation_window)
                p.pitch=float(cold[0][5]);cm=p.palm(cold[0][:3],cold[0][3],cold[0][4])
                _,cc,_=self.evaluate(h,cold[0][:6],cold[1],active,depths,allow_brush)
                cx=np.r_[cold[0][:6],np.zeros(20)] if arm_context is None else np.r_[cold[0][:6],np.zeros(20),cold[0][6]]
                candidate=quality_of(cx,cold[2],cc)
                if candidate<quality:best=cold;quality=candidate
                if quality<=1:break
            return best
        return output(result.x),vals,float(error)

def active_notes(plan,t):
    result={h:{} for h in 'LR'}
    for row in plan['notes']:
        if row.get('touch',row['start'])-1e-8<=t<=row['physical_release']+1e-8:
            result[row['hand']][row['finger']]=row['pitch']
    return result
