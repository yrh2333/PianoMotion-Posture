"""Keep conventional playable passages and use the cross-arm solution where it helps."""
from dataclasses import replace
import numpy as np
from scipy.ndimage import gaussian_filter1d

from cross_priority import CONTACT, Option, crossing, route_error
from cross_track import choose_path
from key_surface import elbow_circle, height_ceiling


def load_track(path,times,pitches,depths):
    with np.load(path) as archive:
        data=dict(archive)
    if (not np.array_equal(times,data['times']) or not np.array_equal(pitches,data['key_pitches'])
            or not np.array_equal(depths,data['key_depth'])):
        raise ValueError('The retained motion uses different times or piano key curves')
    return data


def retained_option(data,i):
    wrists=np.array([np.r_[data[h+'_wrist'][i],data['wrist_pitch'][i,j]] for j,h in enumerate('LR')])
    fingers={h:dict(enumerate(data[h+'_values'][i],1)) for h in 'LR'}
    return Option(data['upper_body_parameters'][i],wrists,data['review_reach_correction'][i],
                  None,None,(),0.,0,(),0.,0.,None,None,fingers)


def sequence(sampler,transport,track,motion,targets,states,surfaces,ref=None):
    conventional=load_track(ref,motion['times'],motion['key_pitches'],motion['key_depth']) if ref else None
    qpath=np.array([o.q for o in track])
    smoothed=gaussian_filter1d(qpath,sigma=4.,axis=0,mode='nearest')
    solver=sampler.solver
    frames=[];provenance=[]
    for i,(raw,state,surface) in enumerate(zip(track,states,surfaces)):
        depths=dict(zip(motion['key_pitches'],motion['key_depth'][i]))
        native_source={h:dict(enumerate(motion[h+'_values'][i],1)) for h in 'LR'}
        crossed=crossing(surface.active,surface.lateral,sampler.neutral@sampler.right,sampler.sides)
        primary=int(np.flatnonzero(crossed)[0]) if crossed.sum()==1 else None
        def candidate(base,q):
            ts=dict(zip('LR',base.wrists))
            g,fk=solver.geometry(q,ts)
            s,e,w=[np.array([g[h][k] for h in 'LR']) for k in ('shoulder','elbow','wrist')]
            actual_surface=sampler.keys.at(state,w,lambda p:sampler.keys.keys[p]['top_z']-depths[p])
            dist,*_,lowest=elbow_circle(s,w,sampler.lengths)
            cap=np.minimum(height_ceiling(surface,lowest,dist/sampler.spans),height_ceiling(actual_surface,lowest,dist/sampler.spans))
            if np.any(e[:,2]>cap+1.e-6) or np.any(dist>sampler.spans-.00019):
                return None
            axes=solver.spine.totals(fk)
            u=(e-s)/sampler.lengths[:,0,None];f=(w-e)/sampler.lengths[:,1,None]
            gap=np.array([g[h]['gap'].min() for h in 'LR'])
            inter=solver.interarm_gaps(g).min()
            contact,penetration,route=[],[],[]
            chest=fk['rotation']@solver.spine.frame
            for j,h in enumerate('LR'):
                vals=(base.fingers or native_source)[h]
                err,hit,_=transport.evaluate(h,base.wrists[j],vals,state[h],depths)
                contact.append(err);penetration.append(hit)
                wrist=max(0.,(-20.-g[h]['wrist_lateral'])/12.,(g[h]['wrist_lateral']-45.)/12.,
                          (abs(g[h]['wrist_flex'])-45.)/12.)
                if crossed[j]:
                    key_depth=np.mean([transport.solvers[h].regions.rows[p]['y'] for p in state[h].values()])
                    elbow_error=route_error(sampler.sides[j]*(u[j]@chest[:,0]),u[j]@chest[:,1],
                        np.asarray(f[j]@sampler.forward),sampler.sides[j]*(e[j]@sampler.right-surface.lateral[j]),
                        np.degrees(np.arcsin(np.clip(f[j,2],-1,1))),key_depth-s[j,1],sampler.lengths[j,1])
                    wrist=max(wrist,float(elbow_error))
                route.append(max(wrist,(.001-gap[j])/.006,(.001-inter)/.006))
            contact=np.array(contact);penetration=np.array(penetration)
            route=np.maximum(0.,route)
            # Perfectly playable cross-side routes take precedence. On an
            # unplayable chord, rank the larger real pad / collision error
            # across both hands before fine differences in arm aesthetics.
            failures=np.maximum(route,np.maximum(0.,contact-CONTACT)/.005)
            a,b=(failures[primary],failures[1-primary]) if primary is not None else (failures.max(),failures.min())
            valid_primary=a<=1e-5
            failed_pad=max(0.,max(contact)-CONTACT)
            danger=max(0.,-min(gap),-inter,failed_pad,max(penetration)-.002)
            # A large off-key displacement or collision takes priority over
            # a minor posture violation on the other side of a shared torso.
            safety_band=int(np.ceil(max(danger-.002,0.)/.005))
            wrong_way=(primary is not None and axes[2]*sampler.sides[primary]<-4.
                       and (axes[0]>5. or route[primary]>.01))
            rank=(safety_band,int(not valid_primary),int(wrong_way),int(np.ceil(max(a,b)-1.e-6)))
            joints=q[:9].reshape(3,3).sum(axis=0)
            pure=max(abs(joints[:2]))<1e-5
            phase=0 if pure and abs(joints[2])<.001 else (1 if pure and abs(joints[2])<=45.001 else 2)
            # Non-neutral conventional motions can bridge a return when they
            # remain geometrically admissible. Cost favours the simpler body.
            cost=.7*(axes[0]/10.)**2+.45*(axes[1]/10.)**2+.35*(axes[2]/45.)**2
            cost+=2.*wrong_way+.45*np.sum(route)+.12*np.sum((contact/.005)**2)
            return replace(base,q=q,axes=axes,upper=u,rank=rank,cost=float(cost),phase=phase,
                           crossed=tuple(crossed),primary_error=float(a),secondary_error=float(b),
                           contact=contact,gap=gap)

        opts=[];names=[]
        def add(option,name):
            if option is not None:
                opts.append(option);names.append(name)
        add(candidate(raw,raw.q),'cross')
        old=None
        if conventional is not None:
            old=retained_option(conventional,i)
            # Reject mismatched rig calibration independently of the key tracks.
            sh=sampler.body(tuple(old.q[:11]))[0]
            if np.max(abs(sh-conventional['joint_world'][i,:,0]))>.0001:
                raise ValueError('Conventional reference has different shoulder calibration')
            add(candidate(old,old.q),'conventional')
        # Reuse the body on either side of a transition while re-solving only
        # the two elbows. Fingers and wrists of each proposal stay together.
        if np.max(abs(smoothed[i,:9]-raw.q[:9]))>1.5 or not opts:
            guesses=[(raw,smoothed[i])]
            if old is not None:guesses.append((raw,old.q))
            for base,proposal in guesses:
                bank=sampler.bank([proposal])
                if not len(bank.q):continue
                choice=sampler.inspect(bank,dict(zip('LR',base.wrists)),surface,previous=base.q)
                if choice is not None:add(candidate(base,choice.q),'local')
        if not opts:raise ValueError(f'No admissible native elbow height in retained frame {i+1}')
        # Keep comparable trajectories open. Contact/mesh safety bands limit
        # the continuity budget; a wrong-way forward rescue cannot replace a
        # clear correctly turning cross-body solution in the same band.
        protected=min(o.rank[1] for o in opts)
        admissible=[j for j,o in enumerate(opts) if o.rank[1]==protected]
        safe=min(opts[j].rank[0] for j in admissible)
        admissible=[j for j in admissible if opts[j].rank[0]==safe]
        direction=min(opts[j].rank[2] for j in admissible)
        admissible=[j for j in admissible if opts[j].rank[2]==direction]
        frames.append([opts[j] for j in admissible]);provenance.append([names[j] for j in admissible])
        if (i+1)%1000==0:print('BILATERAL_CONTINUITY',i+1,len(track),flush=True)
    path=choose_path(frames,np.stack([targets[h] for h in 'LR'],axis=1))
    labels=[ns[next(k for k,x in enumerate(opts) if x is selected)] for ns,opts,selected in zip(provenance,frames,path)]
    return path,dict(reference=ref.name if ref else None,
                     selections={name:labels.count(name) for name in set(labels)})
