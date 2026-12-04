"""Cross-hand-first review IK. World X follows pitch, +Y faces the keys, Z is height."""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import map_coordinates

from key_surface import elbow_circle, height_ceiling
from performer.pose import NARROW_TRANSITION
from review_solver import body_pose
from spine import LOW, HIGH
from turn_first import TURN_ONLY, TurnFirstSampler

VERSION = 'distributed-spine-cross-first-v7'
CONTACT = .001
CLEARANCE = .001


def crossing(active, key_x, shoulder_x, sides):
    """Classify from played keys, independently of a projected or retreating wrist."""
    return np.asarray(active) & (-sides * (key_x - shoulder_x) > .025)


def tier(primary, secondary):
    # Both arms share a torso. Once the protected side has a feasible route,
    # the other side can spend its reserve without forfeiting feasibility.
    a,b=np.ceil(np.maximum(0.,np.array([primary,secondary])-1e-7)).astype(int)
    if not a:
        return (0,0,int(b))
    # No protected solution: don't trade a millimetre on that side for
    # missing the other hand's chord by several keys.
    return (1,int(max(1.5*a,b)),int(2*a+b))


@dataclass
class Palm:
    target: np.ndarray
    pads: np.ndarray
    rows: np.ndarray
    ysplit: np.ndarray

    def error(self, shift):
        if not len(self.rows):
            return np.zeros(np.shape(shift)[:-1])
        pts = self.pads + np.asarray(shift)[...,None,:]
        x,y,z = np.moveaxis(pts,-1,0)
        lo,hi,nlo,nhi,front,back,top = self.rows.T
        mix=1./(1.+np.exp(-np.clip((y-self.ysplit)/NARROW_TRANSITION,-50.,50.)))
        dx=np.maximum.reduce([lo+mix*(nlo-lo)-x,x-hi-mix*(nhi-hi),np.zeros_like(x)])
        dy=np.maximum.reduce([front-y,y-back,np.zeros_like(y)])
        return np.sqrt(dx*dx+dy*dy+(z-top)**2).max(axis=-1)


def palms(hand, target, values, notes, depths, direction):
    hand.pitch=float(target[5])
    matrix=hand.palm(target[:3],target[3],target[4])
    points=np.array([hand.contact_point(hand.pad_world(d,values,matrix)) for d in notes]).reshape(-1,3)
    regions=[hand.regions.rows[p] for p in notes.values()]
    rows=np.array([[*r['wide'],*r['narrow'],*r['y'],r['top']-depths[p]]
                   for r,p in zip(regions,notes.values())]).reshape(-1,7)
    split=np.array([r['split'] for r in regions])
    result=[Palm(target.copy(),points,rows,split)]
    if not notes:
        return result
    # Rotate the palm about the sounding pads. For a chord, fit the
    # translation to the permitted region of EVERY assigned finger.
    for offset in (0.,direction*22.,direction*45.,-direction*22.,direction*65.):
        yaw=float(np.clip(target[3]+offset,-80.,80.))
        a=np.radians(yaw-target[3]);c,s=np.cos(a),np.sin(a)
        rot=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
        rotated=(points-target[:3])@rot.T+target[:3]
        shift=(points-rotated).mean(axis=0)
        for _ in range(3):
            residual=np.array([hand.regions.residual(p,depths[p],point) for p,point in zip(notes.values(),rotated+shift)])
            residual[:,2]*=-1
            shift+=(residual.max(axis=0)+residual.min(axis=0))/2
        trial=target.copy();trial[:3]+=shift;trial[3]=yaw
        if not any(np.allclose(trial,p.target,atol=1e-6,rtol=0) for p in result):
            result.append(Palm(trial,rotated+shift,rows,split))
    return result


def route_error(outward,forward,depth,lateral,rise,reach_depth,fore_length):
    # Depth and shoulder-to-key clearance are along +Y. Sideways approach
    # of the forearm relative to the played chord is along keyboard X.
    return np.maximum.reduce([np.zeros_like(depth),(-.10-outward)/.09,-forward/.09,(.12-depth)/.10,
                              (.18-lateral/fore_length)/.12,(np.abs(rise)-25.)/15.,
                              np.broadcast_to((.30-reach_depth/fore_length)/.15,depth.shape)])


@dataclass
class Option:
    q: np.ndarray
    wrists: np.ndarray
    emergency: np.ndarray
    axes: np.ndarray
    upper: np.ndarray
    rank: tuple
    cost: float
    phase: int
    crossed: tuple
    primary_error: float
    secondary_error: float
    contact: np.ndarray
    gap: np.ndarray
    fingers: dict | None = None


class CrossSampler(TurnFirstSampler):
    def __init__(self,solver):
        super().__init__(solver)
        axes=self.grid.q[:,:9].reshape(-1,3,3).sum(axis=1)
        # A bounded search over shared shoulders, with distinct clavicle
        # combinations and intermediate turns available to the free arm.
        self.grid=self.grid.subset(np.isclose(axes[:,0,None],[0.,8.,16.,20.]).any(axis=1)
            & np.isclose(abs(axes[:,1,None]),[0.,10.,15.]).any(axis=1)
            & np.isclose(abs(axes[:,2,None]),[0.,8.,25.,45.,55.,80.]).any(axis=1))
        # A lateral movement in the lower spine translates both shoulders.
        # The remaining twist can occur higher up without pulling the free
        # shoulder backwards as far. Respect each calibrated joint's limits.
        extra=[]
        for yaw in (-65.,-45.,-30.,-16.,16.,30.,45.,65.):
            for side in (-24.,-18.,18.,24.):
                for pitch in (0.,8.,16.,20.):
                    for clav in ((12.,12.),(23.,0.),(0.,23.),(23.,23.)):
                        q=body_pose(pitch,side,yaw)
                        joints=q[:9].reshape(3,3)
                        joints[:,2]=yaw*np.array([.19,.32,.49])
                        q[9:11]=clav
                        if np.all(q[:9]>=LOW) and np.all(q[:9]<=HIGH):
                            extra.append(q)
        q=np.array(extra)
        sh,ch,angles=map(np.array,zip(*(self.body(tuple(v[:11])) for v in q)))
        ok=(abs(angles[:,0])<=24.) & (abs(angles[:,1])<=26.)
        additional=type(self.grid)(q[ok],sh[ok],ch[ok],angles[ok],np.full(ok.sum(),2))
        self.grid=type(self.grid)(*[np.concatenate([getattr(self.grid,k),getattr(additional,k)]) for k in vars(self.grid)])
        self.axes=self.grid.q[:,:9].reshape(-1,3,3).sum(axis=1)

    def arm_options(self,j,bank,palms_,fitted,shifts,legal,surface,protected):
        h='LR'[j]; s=bank.shoulders[:,j];l1,l2=self.lengths[j]
        best=np.full(len(s),np.inf)
        selected=None
        down=np.array([0.,0.,-1.])
        for k,p in enumerate(palms_):
            w=fitted[k]
            dist,axis,center,radius,vertical,lowest=elbow_circle(s[:,None,:],w[:,None,:],self.lengths[j:j+1])
            dist,axis,center,radius,vertical,lowest=[x[:,0] for x in (dist,axis,center,radius,vertical,lowest)]
            cap=height_ceiling(surface,np.tile(lowest[:,None],(1,2)),np.tile((dist/(l1+l2))[:,None],(1,2)))[:,j]
            lo,hi=self.keys.ends
            fitted_x=w@self.right
            edge=((surface.lateral[j]<=(lo+hi)/2)&(fitted_x<=lo+.22*(hi-lo)))|((surface.lateral[j]>(lo+hi)/2)&(fitted_x>=hi-.22*(hi-lo)))
            cap=np.where(edge,cap,np.minimum(cap,surface.height[j]-.0004))
            u=down+axis*axis[:,2,None];singular=np.linalg.norm(u,axis=1)<.01
            alt=np.array([self.sides[j],0.,0.])
            u[singular]=alt-axis[singular]*(axis[singular]@alt)[:,None]
            u/=np.maximum(np.linalg.norm(u,axis=1)[:,None],1e-12);v=np.cross(axis,u)
            mid=np.arctan2(-v[:,2],-u[:,2])
            half=np.arccos(np.clip((center[:,2]-cap)/np.maximum(vertical,1e-12),-1.,1.))
            phi=mid[:,None]+half[:,None]*np.linspace(-1.,1.,13)
            e=center[:,None]+radius[:,None,None]*(u[:,None]*np.cos(phi)[:,:,None]+v[:,None]*np.sin(phi)[:,:,None])
            upper=(e-s[:,None])/l1;fore=(w[:,None]-e)/l2
            F,A,N=self.solver.palm_axes(h,tuple(p.target))
            lat=np.degrees(np.arctan2(fore@A,fore@F)); flex=np.degrees(np.arcsin(np.clip(fore@N,-1.,1.)))
            angular=np.maximum.reduce([np.zeros_like(lat),(-20.-lat)/12.,(lat-45.)/12.,(abs(flex)-45.)/12.])
            if protected:
                outward=self.sides[j]*np.einsum('bai,bi->ba',upper,bank.chest[:,:,0])
                forward=np.einsum('bai,bi->ba',upper,bank.chest[:,:,1])
                lateral=self.sides[j]*((e@self.right)-surface.lateral[j])
                rise=np.degrees(np.arcsin(np.clip(fore[:,:,2],-1.,1.)))
                playing_y=np.mean(p.rows[:,4:6]) if len(p.rows) else p.target[1]
                angular=np.maximum(angular,route_error(outward,forward,fore@self.forward,lateral,rise,
                                                      (playing_y-s[:,1])[:,None],l2))
            # Match the v6 coarse torso proxy; finalists get both deformed arms.
            transform=bank.chest@self.solver.spine.frame.T
            pivot=bank.shoulders.mean(axis=1)
            def cell(pos):
                return (np.einsum('bai,bij->baj',pos-pivot[:,None],transform)+self.rest_center-self.origin)/self.cell
            S,E,W=cell(s[:,None]),cell(e),cell(w[:,None])
            points=np.stack([S+.35*(E-S),S+.65*(E-S),E,E+.15*(W-E),E+.55*(W-E),E+.9*(W-E)],axis=-2)
            signed=map_coordinates(self.field,points.reshape(-1,3).T,order=1,mode='constant',cval=.12,prefilter=False)
            gap=(signed.reshape(points.shape[:-1])-np.repeat(self.radii[j],3)).min(axis=-1)
            delta=w-p.target[:3]; contact=p.error(delta)
            # Fingertips are a stronger constraint than movement of a silent
            # wrist. A legitimate change of palm pose is not emergency drift.
            miss=np.maximum(contact-CONTACT,0)/.005
            approx=np.maximum(angular,np.maximum((CLEARANCE-gap)/.006,miss[:,None]))
            incline=np.degrees(np.arccos(np.clip(-upper[:,:,2],-1.,1.)))
            comfort=.02*(lat/35.)**2+.05*(np.maximum(incline-45.,0.)/10.)**2
            comfort+=.08*(np.maximum(0,.007-gap)/.007)**2
            score=100*np.ceil(approx*2-1e-7)+approx+comfort+.08*k+shifts[k][:,None]/.06
            score[~(legal[k]&(lowest<=cap+1e-7)&(dist<=l1+l2-.00019)),:]=np.inf
            ix=score.argmin(axis=1);b=np.arange(len(s));vscore=score[b,ix]
            cols=(phi[b,ix],angular[b,ix],approx[b,ix],contact,shifts[k],gap[b,ix],
                  np.column_stack([w,np.broadcast_to(p.target[3:],(len(s),3))]))
            if selected is None:selected=[x.copy() for x in cols]
            take=vscore<best
            for out,x in zip(selected,cols):out[take]=x[take]
            best=np.minimum(best,vscore)
        return selected,np.isfinite(best)

    def options(self,source,hands,values,state,depths,surface,prior=None):
        crossed=crossing(surface.active,surface.lateral,self.neutral@self.right,self.sides)
        primary=int(np.flatnonzero(crossed)[0]) if crossed.sum()==1 else None
        direction=self.sides[primary] if primary is not None else 0.
        masks=(self.axes[:,2]*direction>=-1e-6) if direction else np.ones(len(self.axes),bool)
        if direction:
            masks &= (abs(self.axes[:,2])>1e-6)|np.all(abs(self.axes[:,:2])<1e-6,axis=1)
        bank=self.grid.subset(masks)
        if prior is not None:
            extra=self.bank([prior])
            if len(extra.q) and (not direction or extra.totals[0,2]*direction>0):
                bank=type(bank)(*[np.concatenate([getattr(bank,k),getattr(extra,k)]) for k in vars(bank)])
        local=bank.q[:,:9].reshape(-1,3,3).sum(axis=1)
        pure=np.max(abs(local[:,:2]),axis=1)<1e-5
        phase=np.where(pure & (abs(local[:,2])<1e-5),0,np.where(pure&(abs(local[:,2])<=TURN_ONLY+.001),1,2))
        source_xyz=np.array([source[h][:3] for h in 'LR'])
        palmlist=[];fits=[];approx=[]
        for j,h in enumerate('LR'):
            direction_h=float(self.sides[j] if crossed[j] else -self.sides[j])
            variants=palms(hands.solvers[h],source[h],values[h],state[h],depths,direction_h)
            palmlist.append(variants)
            data=[]
            for p in variants:
                wrists=source_xyz.copy();wrists[j]=p.target[:3]
                fitted,shift,allowed=self.projected_wrists(bank.shoulders,wrists,surface)
                f,ds,ok=fitted[:,j],shift[:,j],allowed[:,j]
                data.append((f,ds,ok))
            fits.append(data)
            approx.append(np.min([np.where(ok,p.error(f-p.target[:3])+ds*(.12 if state[h] else .35),1.)
                                  for p,(f,ds,ok) in zip(variants,data)],axis=0))
        # Keep multiple shared-body solutions per turn/depth band. A far
        # free-side wrist must not remove a valid protected route here.
        a,b=approx
        lead,other=(approx[primary],approx[1-primary]) if primary is not None else (np.maximum(a,b),np.minimum(a,b))
        economy=.03*(abs(local[:,2])/45)**2+.13*(local[:,0]/12)**2+.1*(local[:,1]/10)**2
        bins=np.column_stack([phase,np.rint(local[:,2]/18),np.sign(local[:,1]),abs(local[:,1])>16])
        _,groups=np.unique(bins,axis=0,return_inverse=True)
        ids=set()
        for group in range(groups.max()+1):
            ix=np.flatnonzero(groups==group)
            for order in (np.lexsort((economy[ix],other[ix],np.ceil(lead[ix]/.003))),
                          np.argsort((lead[ix]+other[ix])/.006+economy[ix]),
                          np.lexsort((other[ix],lead[ix],economy[ix]))):
                ids.add(int(ix[order[0]]))
        if prior is not None and len(bank.q)>masks.sum():ids.add(len(bank.q)-1)
        ids=np.array(sorted(ids));bank=bank.subset(ids);phase=phase[ids];local=local[ids]
        arms=[];valid=np.ones(len(ids),bool)
        for j in range(2):
            fit,shift,legal=zip(*[(f[ids],ds[ids],ok[ids]) for f,ds,ok in fits[j]])
            arm,ok=self.arm_options(j,bank,palmlist[j],fit,shift,legal,surface,crossed[j])
            arms.append(arm);valid&=ok
        if not valid.any():
            raise ValueError('No common key-height-safe review body in the bounded search')
        pred=np.array([arm[2] for arm in arms])
        lead,other=(pred[primary],pred[1-primary]) if primary is not None else (pred.max(axis=0),pred.min(axis=0))
        # Free-side assistance: keep available lateral lean, prefer reducing
        # yaw before adding more turn. Only feasible protected routes compete.
        cost=.3*(local[:,0]/12)**2+.18*(local[:,1]/10)**2+.22*(local[:,2]/45)**2
        finalists=set()
        for mask in [phase==p for p in (0,1,2)]+[np.abs(local[:,2])>=30, np.abs(local[:,2])<30]:
            ix=np.flatnonzero(mask&valid)
            if len(ix):
                order=np.lexsort((cost[ix],np.ceil(other[ix]),np.ceil(lead[ix])))
                finalists.update(ix[order[:3]])
                compromise=np.maximum(1.5*lead[ix],other[ix])
                finalists.update(ix[np.argsort(compromise+.01*cost[ix])[:3]])
        options=[]
        for k in sorted(finalists):
            q=bank.q[k].copy();q[11:]=np.degrees([a[0][k] for a in arms])
            wrists=np.array([a[6][k] for a in arms]);ts=dict(zip('LR',wrists))
            geom,fk=self.solver.geometry(q,ts)
            gap=np.array([geom[h]['gap'].min() for h in 'LR'])
            inter=self.solver.interarm_gaps(geom).min()
            contact=np.array([a[3][k] for a in arms])
            shifts=np.array([a[4][k] for a in arms])
            v=np.maximum.reduce([np.array([a[1][k] for a in arms]),(CLEARANCE-gap)/.006,
                                 (contact-CONTACT)/.005,np.full(2,(CLEARANCE-inter)/.006),np.zeros(2)])
            p1,p2=(v[primary],v[1-primary]) if primary is not None else (v.max(),v.min())
            score=cost[k]+.15*np.sum((np.maximum(.006-gap,0.)/.006)**2)
            score+=.1*np.sum((shifts/.018)**2)+.02*np.sum(((wrists[:,3]-[source[h][3] for h in 'LR'])/15)**2)
            rank=tier(p1,p2)
            upper=np.array([(geom[h]['elbow']-geom[h]['shoulder'])/self.lengths[j,0] for j,h in enumerate('LR')])
            options.append(Option(q,wrists,shifts,bank.totals[k],upper,rank,float(score),int(phase[k]),
                                  tuple(crossed),float(p1),float(p2),contact,gap))
        if primary is not None and all(surface.active):
            seed=min(options,key=lambda o:(o.rank,o.cost))
            if max(seed.contact)>.032 or (max(seed.contact)>.015 and min(seed.gap)<-.010):
                from cross_refine import refine
                seeds=[seed]
                if seed.primary_error>1 and min(seed.gap)<0.:
                    turned=[o for o in options if abs(o.axes[2]-seed.axes[2])>15.]
                    if turned:seeds.append(min(turned,key=lambda o:(o.primary_error,o.secondary_error,o.cost)))
                for start in seeds:
                    refined=refine(self,start,[ps[0] for ps in palmlist],surface,primary,hands,values,state,depths)
                    if refined is not None:options.append(refined)
        anchor=min(options,key=lambda o:(int(np.ceil(max(0.,o.primary_error-1.e-7))),o.phase,
                            abs(o.axes[0])+.45*abs(o.axes[1])+.15*abs(o.axes[2]))) if primary is not None else None
        best=min(o.rank for o in options)
        options=[o for o in options if o.rank==best]
        if best==(0,0,0):
            stage=min(o.phase for o in options)
            for o in options:o.cost+=6.*(o.phase-stage)
        if anchor is not None:
            # With the protected side secured, extending only the free arm
            # is cheapest. A forward assist may retain lateral support and
            # unwind the torso without spending the protected arm's reserve.
            for o in options:
                more_pitch=max(0.,o.axes[0]-anchor.axes[0])
                added_yaw=max(0.,abs(o.axes[2])-abs(anchor.axes[2]))
                removing_side=max(0.,abs(anchor.axes[1])-np.sign(anchor.axes[1])*o.axes[1])
                o.cost+=.6*(more_pitch/8.)**2+.5*(added_yaw/12.)**2+.25*(removing_side/8.)**2
        return sorted(options,key=lambda o:o.cost)[:6]
