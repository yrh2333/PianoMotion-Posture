"""Fixed-wrist, elbow-guided inverse solve over a real three-joint spine.

The same body serves both hands. A shoulder is always obtained by FK; it is
never an independent position variable. Failed hard constraints block baking.
"""
import numpy as np
from functools import lru_cache
from scipy.optimize import least_squares,minimize
from scipy.spatial import ConvexHull
from arm_geometry import Solver as ArmGeometry,ROOT,rotation,around,q_mat3,mat3_q,basis,q_mul,loc_rot_scale
from spine import Spine,LOW as SPINE_LOW,HIGH as SPINE_HIGH,SCALE as SPINE_SCALE
import anatomy

LOW=np.r_[SPINE_LOW,[-20.,-20.,-180.,-180.]]
HIGH=np.r_[SPINE_HIGH,[30.,30.,180.,180.]]
SCALE=np.r_[SPINE_SCALE,[25.,25.,90.,90.]]
BODY_COUNT=11
MAX_TOTAL=np.array([35.,20.,80.])

class Solver(ArmGeometry):
    @staticmethod
    def elbow_index(h):return 11+'LR'.index(h)

    def natural_seed(self,q,h,targets):
        best=None
        for phi in np.arange(-150.,151.,10.):
            probe=q.copy();probe[self.elbow_index(h)]=phi;r=self.geometry(probe,targets)[0][h]
            cost=float(np.sum(anatomy.residual(r['anatomy'])**2)+np.sum(anatomy.wrist_residual(r['wrist_lateral'],r['wrist_flex'])**2)+np.sum(np.maximum(0,.004-r['gap'])**2)*1e7)
            if best is None or cost<best[0]:best=(cost,phi,r)
        r=best[2];fore=r['wrist']-r['elbow'];neutral=q_mat3(self.arms[h].palm_q(0.,0.))@self.hand_axes[h][0]
        delta=(np.degrees(np.arctan2(neutral[0],neutral[1])-np.arctan2(fore[0],fore[1]))+180)%360-180
        return best[1],float(np.clip(delta-np.clip(delta,-25,25),-80,80))

    def __init__(self,folder):
        super().__init__(folder)
        self.spine=Spine(self.data,self.playing_right)
        from pathlib import Path
        with np.load(Path(folder)/'spine_skin.npz') as z:
            self.bind=z['bind_points'];self.skin_weights=z['weights']
        self.proxy_sections=[]
        for lo,hi in ((.63,.71),(.69,.78),(.76,.85),(.83,.92)):
            ids=self.body_ids[(self.coords[self.body_ids,2]>=lo)&(self.coords[self.body_ids,2]<=hi)]
            if len(ids)>8:
                hull=ConvexHull(self.coords[ids]);ids=ids[hull.vertices]
                self.proxy_sections.append((self.bind[ids],self.skin_weights[ids]))
        self.neutral_segment={}
        self.inverse_shoulder_pre={h:np.linalg.inv(r['pre']) for h,r in self.shoulders.items()}
        self.segment_basis={}
        for h,a in self.arms.items():
            self.neutral_segment[h]=[np.linalg.inv(np.array(self.data['arm_world'])@np.array(self.data['neutral_bones'][a.names[k]])) for k in ('upper','elbow')]
            self.segment_basis[h]=[a.rest_upper_basis.T@q_mat3(a.rest_upper_q),a.rest_elbow_basis.T@q_mat3(a.rest_elbow_q)]

    def transforms(self,q):
        return self._transforms(tuple(q[:11]))

    @lru_cache(maxsize=512)
    def _transforms(self,key):
        q=np.array(key)
        fk=self.spine.forward(q);T=fk['delta'];pre={};clav={};extra=[]
        for j,h in enumerate('LR'):
            r=self.shoulders[h];P=around(rotation((0,0,1),self.arms[h].side*q[9+j]),r['world'][:3,3])
            pre[h]=T@P@r['upper_pre'];extra.append(T@P)
            clav[h]=mat3_q(self.inverse_shoulder_pre[h]@P@r['world'])
        fk['clav_deltas']=extra
        return fk,pre,clav

    def segment_frames(self,h,row):
        a=self.arms[h];s,e,w=[row[k] for k in ('shoulder','elbow','wrist')]
        upper=(e-s)/a.l1;fore=(w-e)/a.l2;hinge=np.cross(upper,fore)
        hinge=hinge/max(np.linalg.norm(hinge),1e-12)*a.polarity
        matrices=[]
        for k,(p,d,scale) in enumerate(((s,upper,a.scale['upper']),(e,fore,a.scale['elbow']))):
            m=np.eye(4);m[:3,:3]=(basis(hinge,d)@self.segment_basis[h][k])*scale;m[:3,3]=p;matrices.append(m)
        return matrices

    @lru_cache(maxsize=1024)
    def palm_axes(self,h,values):
        R=q_mat3(self.palm_q(h,np.array(values)))
        return tuple(R@v for v in self.hand_axes[h])

    def geometry(self,q,targets):
        return self._geometry(tuple(q),tuple(targets['L']),tuple(targets['R']))

    @lru_cache(maxsize=2048)
    def _geometry(self,key,left,right):
        q=np.array(key);targets={'L':np.array(left),'R':np.array(right)}
        fk,pre,clav=self.transforms(q);out={};segment_deltas={}
        chest=fk['rotation']@self.spine.frame
        for j,h in enumerate('LR'):
            a=self.arms[h];s=pre[h][:3,3];w=np.asarray(targets[h][:3])
            e,dist=self.elbow(s,w,a,q[11+j]);pts=np.concatenate([s+(e-s)*self.sample_upper[:,None],e+(w-e)*self.sample_lower[:,None]])
            r=dict(shoulder=s,elbow=e,wrist=w,pre=pre[h],distance=dist,clavicle_q=clav[h],samples=pts)
            F,A,N=self.palm_axes(h,tuple(targets[h]))
            fore=(w-e)/max(np.linalg.norm(w-e),1e-12)
            r['wrist_lateral']=float(np.degrees(np.arctan2(fore@A,fore@F)))
            r['wrist_flex']=float(np.degrees(np.arcsin(np.clip(fore@N,-1,1))))
            r['anatomy']=anatomy.measurements(s,e,w,a.side,self.playing_right,chest[:,0],chest[:,1])
            segment_deltas[h]=[new@old_inverse for new,old_inverse in zip(self.segment_frames(h,r),self.neutral_segment[h])]
            out[h]=r
        extra=fk['clav_deltas']+[segment_deltas[h][k] for k in (0,1) for h in 'LR']
        planes=[ConvexHull(self.spine.deform(p,w,fk,extra)).equations for p,w in self.proxy_sections]
        for h,r in out.items():
            signed=np.min([np.max(r['samples']@p[:,:3].T+p[:,3],axis=1) for p in planes],axis=0)
            radius=np.r_[np.repeat(self.radii[h][0],len(self.sample_upper)),np.repeat(self.radii[h][1],len(self.sample_lower))]
            r['gap']=signed-radius
        return out,fk

    def residual(self,q,targets,previous=None,lookahead=None):
        geom,fk=self.geometry(q,targets);out=[]
        for h,r in geom.items():
            a=self.arms[h];s,e,w=[r[k] for k in ('shoulder','elbow','wrist')]
            out.extend(np.maximum(0,.004-r['gap'])/.002*5)
            out.extend([max(0,r['distance']-a.l1-a.l2+.002)/.002*8,max(0,abs(a.l1-a.l2)+.002-r['distance'])/.002*8])
            out.extend(anatomy.residual(r['anatomy']));out.extend(anatomy.wrist_residual(r['wrist_lateral'],r['wrist_flex']))
            # Inverse elbow guide: a cross-body forearm approaches the wrist
            # laterally, retaining a small piano-depth gap and height margin.
            if r['anatomy']['cross_body']:
                forward=self.spine.frame[:,1]
                out.extend([(e[2]-w[2])/.06*.25,((w-e)@forward-.035)/.08*.2])
            else:out.extend([0.,0.])
        out.extend(np.maximum(0,.004-self.interarm_gaps(geom))/.002*5)
        totals=self.spine.totals(fk)
        out.extend(np.maximum(0,abs(totals)-MAX_TOTAL)/2*15)
        out.extend(q[:11]/SCALE[:11]*.13)
        # Share rotation across joints rather than concentrating it at one.
        fractions=q[:9].reshape(3,3)/np.array([[15,9,30],[12,8,30],[15,10,35]])
        out.extend((np.diff(fractions,axis=0)*.3).ravel())
        if previous is not None:out.extend((q-previous)/SCALE*np.r_[np.repeat(.28,11),.06,.06])
        if lookahead is not None:
            for h in 'LR':
                distance=np.linalg.norm(lookahead[h]-geom[h]['shoulder'],axis=-1)
                out.extend(np.maximum(0,distance-self.arms[h].l1-self.arms[h].l2+.004)/.01*.5)
        return np.asarray(out)

    def feasibility_margins(self,q,targets):
        geom,fk=self.geometry(q,targets);out=[]
        totals=self.spine.totals(fk);out.extend(MAX_TOTAL-.02-abs(totals))
        for h,r in geom.items():
            a=self.arms[h];m=r['anatomy']
            out.extend((r['gap']-.0011)/.001)
            out.extend([(a.l1+a.l2-r['distance']-.0016)/.01,(r['distance']-abs(a.l1-a.l2)-.0016)/.01,
                r['wrist_lateral']+19.98,44.98-r['wrist_lateral'],44.98-abs(r['wrist_flex']),
                44.98-m['upper_to_down_degrees'],(.00195-m['elbow_above_wrist_m'])/.001])
            # Always allocate these slots: finite differences must not change
            # residual dimension when a shoulder crosses a classification edge.
            out.extend([(m['upper_outward_m']+.10*a.l1-.00005)/.001 if m['cross_body'] else 1.,
                (m['upper_forward_m']-.00005)/.001 if m['cross_body'] else 1.,
                14.98-abs(m['forearm_pitch_degrees']) if m['cross_body'] else 1.])
        out.extend((self.interarm_gaps(geom)-.0011)/.001)
        return np.asarray(out)

    def check(self,q,targets):
        geom,fk=self.geometry(q,targets);hands={}
        for h,r in geom.items():
            a=self.arms[h]
            hands[h]=dict(minimum_gap_mm=float(r['gap'].min()*1000),reach_margin_mm=float((a.l1+a.l2-r['distance'])*1000),
                upper_length_error_mm=float(abs(np.linalg.norm(r['elbow']-r['shoulder'])-a.l1)*1000),
                lower_length_error_mm=float(abs(np.linalg.norm(r['wrist']-r['elbow'])-a.l2)*1000),
                wrist_lateral_degrees=r['wrist_lateral'],wrist_flex_degrees=r['wrist_flex'],
                anatomy=r['anatomy'],anatomy_passed=anatomy.passed(r['anatomy']))
        totals=self.spine.totals(fk);between=float(self.interarm_gaps(geom).min()*1000)
        passed=all(r['minimum_gap_mm']>=1. and r['reach_margin_mm']>=1.5 and max(r['upper_length_error_mm'],r['lower_length_error_mm'])<.05
            and r['anatomy_passed'] and anatomy.wrist_passed(r['wrist_lateral_degrees'],r['wrist_flex_degrees']) for r in hands.values())
        return dict(passed=bool(passed and between>=1. and np.all(abs(totals)<=MAX_TOTAL+.001) and np.all(q>=LOW-1e-6) and np.all(q<=HIGH+1e-6)),
            hands=hands,interarm_gap_mm=between,body_total_degrees=totals.tolist(),fixed_wrist=True)

    def polish(self,targets,seed,lower=LOW,upper=HIGH,max_iterations=70):
        seed=np.clip(seed,lower+1e-8,upper-1e-8)
        fit=minimize(lambda q:float(np.sum(((q-seed)/SCALE)**2)),seed,method='SLSQP',bounds=list(zip(lower,upper)),
            constraints=[dict(type='ineq',fun=lambda q:self.feasibility_margins(q,targets))],options=dict(maxiter=max_iterations,ftol=1e-8,eps=.001))
        return fit.x,self.check(fit.x,targets),float(fit.fun)

    def transition_margins(self,q,targets,previous=None,previous_targets=None):
        """Physical margins plus the existing 30-degree upper-arm step gate."""
        margins=self.feasibility_margins(q,targets)
        if previous is None or previous_targets is None:return margins
        before,_=self.geometry(previous,previous_targets);after,_=self.geometry(q,targets)
        dots=[]
        for h in 'LR':
            a=before[h]['elbow']-before[h]['shoulder'];b=after[h]['elbow']-after[h]['shoulder']
            dots.append((float(a@b)/(np.linalg.norm(a)*np.linalg.norm(b))-np.cos(np.radians(29.98)))/.05)
        return np.r_[margins,dots]

    def choose_posture(self,targets,reference,seed,previous=None,previous_targets=None,
                       body_bounds=None,max_iterations=18):
        """Choose a low-effort feasible pose near a rolling preference.

        This is used before hand freezing. It does not change any hand target.
        Unlike solve(), feasibility is followed by comparing posture costs;
        holding an old feasible pose is not an unconditional early return.
        """
        from posture_policy import BODY_SCALE,effort
        saved={h:np.array(v,copy=True) for h,v in targets.items()}
        lower=LOW.copy();upper=HIGH.copy()
        if body_bounds is not None:
            lower[:11]=np.maximum(lower[:11],body_bounds[0]);upper[:11]=np.minimum(upper[:11],body_bounds[1])
        if np.any(lower>=upper):
            check=dict(self.check(seed,targets),passed=False,transition_passed=False,reason='Empty motion bounds')
            return np.array(seed,copy=True),check,float('inf')
        def constraints(q):return self.transition_margins(q,targets,previous,previous_targets)
        def objective(q):
            value=.25*effort(q)+float(np.sum(((q[:11]-reference[:11])/BODY_SCALE)**2))
            fractions=q[:9].reshape(3,3)/np.array([[15,9,30],[12,8,30],[15,10,35]])
            value+=.04*float(np.sum(np.diff(fractions,axis=0)**2))
            if previous is not None:
                value+=.12*float(np.sum(((q[:11]-previous[:11])/BODY_SCALE)**2))
                elbow=(q[11:]-previous[11:]+180.)%360.-180.
                value+=.03*float(np.sum((elbow/90.)**2))
            return value
        def inspect(q):
            check=self.check(q,targets);m=constraints(q)
            valid=bool(check['passed'] and np.all(q>=lower-1e-7) and np.all(q<=upper+1e-7)
                       and float(m.min())>=-1e-5)
            check=dict(check,passed=valid,transition_passed=valid)
            return q,check,objective(q),float(np.sum(np.minimum(0,m)**2))
        candidates=[]
        for value in (seed,reference,previous):
            if value is None:continue
            q=np.clip(value,lower+1e-9,upper-1e-9)
            if not any(np.array_equal(q,c[0]) for c in candidates):candidates.append(inspect(q))
        feasible=[c for c in candidates if c[1]['passed']]
        if feasible and min(c[2] for c in feasible)<1e-12:
            best=min(feasible,key=lambda c:c[2])
        else:
            start=min(candidates,key=lambda c:(not c[1]['passed'],c[3],c[2]))[0]
            fit=minimize(objective,start,method='SLSQP',bounds=list(zip(lower,upper)),
                constraints=[dict(type='ineq',fun=constraints)],
                options=dict(maxiter=max_iterations,ftol=1e-8,eps=.001))
            candidates.append(inspect(fit.x));feasible=[c for c in candidates if c[1]['passed']]
            best=min(feasible,key=lambda c:c[2]) if feasible else min(candidates,key=lambda c:c[3])
        if any(not np.array_equal(targets[h],saved[h]) for h in targets):
            raise AssertionError('Posture selection changed hand targets')
        return best[:3]

    def seed(self,targets,yaw=0.,pitch=0.):
        q=np.zeros(13);q[:9]=np.array([pitch/3,0,yaw/3]*3);q[9:11]=5.
        # Enumerate the elbow circle before solving the body. Wrist targets do
        # not change during this or any subsequent body optimization.
        for j,h in enumerate('LR'):
            best=(float('inf'),0.)
            for phi in np.arange(-150.,151.,15.):
                probe=q.copy();probe[11+j]=phi;r=self.geometry(probe,targets)[0][h]
                cost=float(np.sum(anatomy.residual(r['anatomy'])**2)+np.sum(anatomy.wrist_residual(r['wrist_lateral'],r['wrist_flex'])**2)+np.sum(np.maximum(0,.004-r['gap'])**2)*1e7)
                if cost<best[0]:best=(cost,phi)
            q[11+j]=best[1]
        return np.clip(q,LOW+1e-7,HIGH-1e-7)

    def solve(self,targets,previous=None,lookahead=None,max_evaluations=70,body_bounds=None):
        frozen={h:np.array(v,copy=True) for h,v in targets.items()};lower=LOW.copy();upper=HIGH.copy()
        def ranked(candidate):
            q,check,_=candidate
            # SLSQP's movement objective and least-squares' feasibility error
            # have different units. Rank every branch by the same violations;
            # an infeasible stationary point must not win with zero movement.
            return q,check,float(np.sum(np.minimum(0,self.feasibility_margins(q,targets))**2))
        if body_bounds is not None:lower[:11]=np.maximum(lower[:11],body_bounds[0]);upper[:11]=np.minimum(upper[:11],body_bounds[1])
        best=None
        if previous is not None:
            check=self.check(previous,targets)
            if check['passed']:return previous.copy(),check,0.
            candidate=ranked(self.polish(targets,previous,lower,upper,max_iterations=max_evaluations))
            if candidate[1]['passed']:return candidate
            # A narrow temporal box clips all global restarts to effectively
            # the same body pose. Return the local failure for backward
            # anticipation repair instead of repeating those expensive fits.
            if body_bounds is not None:return candidate
            best=candidate
        # Priority: ordinary/near cross-body local arm first, then progressively
        # distributed trunk assistance. Both hands are evaluated together.
        seeds=[previous] if previous is not None else [self.seed(targets)]
        center=np.mean([targets[h][0] for h in 'LR']);direction=-1. if center>0 else 1.
        seeds += [self.seed(targets,yaw=direction*turn,pitch=pitch) for turn,pitch in ((25,12),(50,20),(75,28),(-40,18))]
        for seed in seeds:
            fit=least_squares(self.residual,np.clip(seed,lower+1e-7,upper-1e-7),bounds=(lower,upper),args=(targets,previous,lookahead),
                max_nfev=max_evaluations,diff_step=1e-3,ftol=2e-5,xtol=2e-5,gtol=1e-4)
            q=fit.x;check=self.check(q,targets);score=float(np.sum(np.minimum(0,self.feasibility_margins(q,targets))**2))
            candidate=(q,check,score)
            if not check['passed']:candidate=ranked(self.polish(targets,q,lower,upper,max_iterations=max_evaluations))
            if best is None or candidate[1]['passed'] or candidate[2]<best[2]:best=candidate
            if best[1]['passed']:break
        if any(not np.array_equal(targets[h],frozen[h]) for h in targets):raise AssertionError('Body solver changed a hard wrist target')
        return best
