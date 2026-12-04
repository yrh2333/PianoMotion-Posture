"""Prepare alternatives independently, then choose a continuous sequence of feasible tiers."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from cross_priority import CONTACT, CrossSampler
from hand_transport import Transport
from paths import ASSETS
from solver import Solver

_worker = None


def init_worker():
    global _worker
    solver=Solver(ASSETS)
    _worker=CrossSampler(solver),Transport(ASSETS,solver)


def process_chunk(chunk):
    sampler,transport=_worker
    results=[]
    for targets,values,state,depths,surface in chunk:
        options=sampler.options(targets,transport,values,state,depths,surface)
        results.append(options)
    return results


def choose_path(frames,source):
    back=[];running=None
    for i,opts in enumerate(frames):
        costs=np.array([o.cost+.35*(o.primary_error**2+o.secondary_error**2) for o in opts])
        axes=np.array([o.axes for o in opts]);upper=np.array([o.upper for o in opts])
        # Measure corrections relative to the source, so a fast passage on the
        # keyboard is not mistaken for a solver-induced wrist jump.
        delta=np.array([o.wrists for o in opts])-source[i]
        if running is None:
            running=costs
        else:
            turn=np.abs(prev_axes[:,None]-axes)
            movement=np.sum((turn/[3.,3.,4.])**2,axis=2)+8.*(turn[:,:,2]>10.)
            dot=np.einsum('ahk,bhk->abh',prev_upper,upper)
            movement+=.4*np.sum((np.degrees(np.arccos(np.clip(dot,-1,1)))/14.)**2,axis=2)
            wrist=prev_delta[:,None]-delta
            movement+=.22*np.sum((wrist/[.012,.012,.012,9.,9.,9.])**2,axis=(2,3))
            paths=running[:,None]+movement
            parent=np.argmin(paths,axis=0)
            back.append(parent);running=paths[parent,np.arange(len(opts))]+costs
        prev_axes,prev_upper,prev_delta=axes,upper,delta
    path=[int(np.argmin(running))]
    for parent in reversed(back):path.append(int(parent[path[-1]]))
    return [f[j] for f,j in zip(frames,reversed(path))]


def plan_track(sampler,motion,targets,states,surfaces,workers):
    sequence=np.stack([targets[h] for h in 'LR'],axis=1)
    chunks=[];chunk=[]
    for i,state in enumerate(states):
        values={h:dict(enumerate(motion[h+'_values'][i],1)) for h in 'LR'}
        depths={p:z for p,z in zip(motion['key_pitches'],motion['key_depth'][i]) if z or any(p in st.values() for st in state.values())}
        chunk.append((dict(zip('LR',sequence[i])),values,state,depths,surfaces[i]))
        if len(chunk)==48 or i==len(states)-1:
            chunks.append(chunk);chunk=[]
    options=[]
    if workers==1:
        global _worker
        _worker=sampler,Transport(ASSETS,sampler.solver)
        try:
            for chunk in chunks:options.extend(process_chunk(chunk))
        finally:
            _worker=None
    else:
        with ProcessPoolExecutor(max_workers=workers,initializer=init_worker) as pool:
            for group in pool.map(process_chunk,chunks):
                options.extend(group)
                if len(options)%480==0 or len(options)==len(states):
                    print('CROSS_ROUTES',len(options),len(states),flush=True)
    return choose_path(options,sequence)


def fit_contacts(transport,h,target,values,notes,depths,reference=None):
    """Small bounded joint corrections on sounding fingers. Keep only native pad improvements."""
    if not notes:
        return values
    palm_solver=transport.solvers[h];palm_solver.pitch=float(target[5])
    palm=palm_solver.palm(target[:3],target[3],target[4])
    def residuals(v):
        points=[palm_solver.contact_point(palm_solver.pad_world(d,v,palm)) for d in notes]
        return np.concatenate([palm_solver.regions.residual(notes[d],depths[notes[d]],p) for d,p in zip(notes,points)])
    def peak(r):return np.max(np.linalg.norm(r.reshape(-1,3),axis=1))
    current={d:v.copy() for d,v in values.items()}
    limits=values if reference is None else reference
    base=residuals(current)
    if peak(base)<=CONTACT:return values
    for _ in range(3):
        columns=[];slots=[]
        for digit in notes:
            for k in range(4):
                trial={**current,digit:current[digit].copy()}
                trial[digit][k]+=.08
                columns.append((residuals(trial)-base)/.08);slots.append((digit,k))
        jac=np.array(columns).T
        step=-jac.T@np.linalg.solve(jac@jac.T+np.eye(len(base))*1.e-8,base)
        trial={d:v.copy() for d,v in current.items()}
        for (d,k),change in zip(slots,step):
            f=transport.rig.fingers[h][d]
            trial[d][k]=np.clip(trial[d][k]+np.clip(change,-7.,7.),
                                 max(f.lower[k],limits[d][k]-18.),min(f.upper[k],limits[d][k]+18.))
        r=residuals(trial)
        if peak(r)>=peak(base)-.00005:break
        current,base=trial,r
        if peak(r)<=CONTACT:break
    if all(np.array_equal(current[d],values[d]) for d in notes):return values
    old=transport.evaluate(h,target,values,notes,depths)
    new=transport.evaluate(h,target,current,notes,depths)
    return current if new[0]<old[0] and new[1]<=max(.001,old[1]+.00015) else values


def prepare_fingers(track, transport, motion, states):
    """Give a freshly calculated track the same fingers as a retained first pass."""
    for i,(option,state) in enumerate(zip(track,states)):
        depths=dict(zip(motion['key_pitches'],motion['key_depth'][i]))
        fingers={}
        for j,h in enumerate('LR'):
            source=dict(enumerate(motion[h+'_values'][i],1))
            values=option.fingers[h] if option.fingers and state[h] else source
            if state[h] and option.contact[j]>CONTACT:
                values=fit_contacts(transport,h,option.wrists[j],values,state[h],depths,source)
            fingers[h]=values
        option.fingers=fingers
