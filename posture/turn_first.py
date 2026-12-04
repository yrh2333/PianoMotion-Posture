"""Review IK. Keep elbows below the played keys and exhaust yaw before leaning."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import ConvexHull

from key_surface import Keyboard, SURFACE_MARGIN, elbow_circle, height_ceiling
from posture_policy import BODY_SPEED
from review_solver import body_pose


VERSION = 'distributed-spine-turn-first-v6'
TURN_ONLY = 45.
MAX_PITCH = 20.        # Distributed input; the measured chest pitch is bounded separately.
MAX_CHEST_PITCH = 24.
MAX_SIDE = 15.
MAX_TURN = 80.
HEIGHT_EPS = 1e-7


def posture_stage(q):
    joints = np.asarray(q)[..., :9].reshape(*np.shape(q)[:-1], 3, 3)
    sideways = np.max(abs(joints[..., 1]), axis=-1) > 1e-5
    tilting = np.max(abs(joints[..., 0]), axis=-1) > 1e-5
    extended_turn = abs(joints[..., 2].sum(axis=-1)) > TURN_ONLY + 1e-5
    return np.where(sideways, 2, np.where(tilting | extended_turn, 1, 0))


@dataclass
class Bank:
    q: np.ndarray
    shoulders: np.ndarray
    chest: np.ndarray
    totals: np.ndarray
    stage: np.ndarray

    def subset(self, ids):
        return Bank(*(a[ids] for a in (self.q, self.shoulders, self.chest, self.totals, self.stage)))


@dataclass
class Choice:
    q: np.ndarray
    targets: dict
    correction: np.ndarray
    violation: float
    cost: float
    stage: int
    returning: bool = False

    @property
    def rank(self):
        # Within a small nonzero violation band, the simpler body wins.
        return (int(np.ceil(max(0., self.violation - 1e-6))), self.stage, self.cost)


class TurnFirstSampler:
    def __init__(self, solver):
        self.solver = solver
        self.right = solver.playing_right
        self.forward = solver.spine.frame[:, 1]
        self.keys = Keyboard(solver.data['keyboard'], self.right)
        self.lengths = np.array([(solver.arms[h].l1, solver.arms[h].l2) for h in 'LR'])
        self.sides = np.array([solver.arms[h].side for h in 'LR'])
        self.neutral = np.array([solver.arms[h].pre_upper_world[:3, 3] for h in 'LR'])
        self.spans = self.lengths.sum(axis=1)
        self.radii = np.array([solver.radii[h] for h in 'LR'])
        self.make_clearance_field()
        rows = []
        for pitch in (0., 4., 8., 12., 16., MAX_PITCH):
            for side in (0., -5., 5., -10., 10., -MAX_SIDE, MAX_SIDE):
                for yaw in (0., -8., 8., -16., 16., -25., 25., -35., 35., -45., 45.,
                            -55., 55., -68., 68., -MAX_TURN, MAX_TURN):
                    clavicles = ((0.,0.), (12.,12.), (23.,23.), (0.,23.), (23.,0.))
                    for clav in clavicles:
                        q = body_pose(pitch, side, yaw)
                        q[9:11] = clav
                        rows.append(q)
        self.grid = self.bank(np.array(rows))
        self.stages = [self.grid.subset(self.grid.stage == k) for k in range(3)]
        self.full_searches = 0
        self.tick = 0
        self.recent = {}

    def make_clearance_field(self):
        """Cheap ranking from the seated avatar's sliced hulls; finalists use joint-deformed hulls."""
        points = self.solver.coords[self.solver.body_ids]
        self.cell = .012
        self.origin = points.min(axis=0)-.10
        shape = np.ceil((points.max(axis=0)+.10-self.origin)/self.cell).astype(int)+1
        grid = np.moveaxis(np.indices(shape),0,-1).reshape(-1,3)*self.cell+self.origin
        distance = np.full(len(grid), np.inf)
        for lo, hi in ((.63,.71),(.69,.78),(.76,.85),(.83,.92)):
            section = points[(points[:,2]>=lo)&(points[:,2]<=hi)]
            if len(section) <= 8:
                continue
            planes = ConvexHull(section).equations
            for a in range(0,len(grid),4096):
                part = grid[a:a+4096]
                signed = (part @ planes[:,:3].T + planes[:,3]).max(axis=1)
                distance[a:a+len(part)] = np.minimum(distance[a:a+len(part)],signed)
        self.field = distance.reshape(shape)
        self.rest_center = self.body(tuple(body_pose()[:11]))[0].mean(axis=0)

    def estimated_gap(self, bank, elbows, wrists):
        chest_to_rest = bank.chest @ self.solver.spine.frame.T
        pivot = bank.shoulders.mean(axis=1)[:,None,None,:]
        def cells(points):
            return (np.einsum('bhpj,bjk->bhpk',points-pivot,chest_to_rest)
                    + self.rest_center-self.origin)/self.cell
        s, e, w = cells(bank.shoulders[:,:,None,:]), cells(elbows), cells(wrists)
        samples = np.stack((s+.35*(e-s), s+.65*(e-s), e, e+.15*(w-e), e+.55*(w-e), e+.90*(w-e)),axis=-2)
        signed = map_coordinates(self.field,samples.reshape(-1,3).T,order=1,
                                 mode='constant',cval=.12,prefilter=False).reshape(samples.shape[:-1])
        return np.min(signed-np.repeat(self.radii,3,axis=1)[None,:,None,:],axis=-1)

    @lru_cache(maxsize=2048)
    def body(self, key):
        fk, pre, _ = self.solver.transforms(np.r_[key, 0., 0.])
        return (np.array([pre[h][:3, 3] for h in 'LR']),
                fk['rotation'] @ self.solver.spine.frame, self.solver.spine.totals(fk))

    def bank(self, qs):
        qs = np.atleast_2d(qs)
        shoulders, chest, totals = (np.array(col) for col in zip(*(self.body(tuple(q[:11])) for q in qs)))
        joint_sum = qs[:, :9].reshape(-1, 3, 3).sum(axis=1)
        valid = (np.max(abs(joint_sum) - [MAX_PITCH, MAX_SIDE, MAX_TURN], axis=1) <= 1e-5)
        valid &= np.max(abs(totals) - [MAX_CHEST_PITCH, 19., 82.], axis=1) <= 1e-5
        return Bank(qs, shoulders, chest, totals, posture_stage(qs)).subset(valid)

    def body_cost(self, bank, reference, previous):
        pitch, side, turn = bank.q[:, :9].reshape(-1, 3, 3).sum(axis=1).T
        cost = .75*(turn/45.)**2 + 1.8*(pitch/12.)**2 + 2.*(side/10.)**2
        cost += .04*np.sum((bank.q[:, 9:11]/12.)**2, axis=1)
        if previous is not None:
            axes = previous[:9].reshape(3, 3).sum(axis=0)
            change = np.column_stack((pitch, side, turn)) - axes
            cost += np.sum((change / [3., 3., 6.])**2, axis=1)
            cost += .12*np.sum(((bank.q[:, 9:11] - previous[9:11])/4.)**2, axis=1)
        if reference is not None:
            change = (bank.q[:, :9]-reference[:9]).reshape(-1, 3, 3).sum(axis=1)
            cost += .6*np.sum((change / [3., 3., 6.])**2, axis=1)
        return cost

    def inspect(self, bank, targets, surface, reference=None, previous=None, old_upper=None, cache_key=None):
        """Screen full elbow circles, then check paired finalists against the deformed torso."""
        if not len(bank.q):
            return None
        wrists = np.array([targets[h][:3] for h in 'LR'])
        distance, axis, center, radius, vertical, lowest = elbow_circle(bank.shoulders, wrists, self.lengths)
        ceiling = height_ceiling(surface, lowest, distance/self.spans)
        reach = ((distance >= abs(self.lengths[:, 0]-self.lengths[:, 1])+.0003)
                 & (distance <= self.spans-.0003) & (lowest <= ceiling+HEIGHT_EPS))
        keep = np.flatnonzero(reach.all(axis=1))
        if not len(keep):
            return None
        bank = bank.subset(keep)
        axis, center, radius = axis[keep], center[keep], radius[keep]
        vertical, ceiling = vertical[keep], ceiling[keep]
        down = np.array([0., 0., -1.])
        t = down + axis*axis[..., 2, None]
        norm = np.linalg.norm(t, axis=-1)
        # Match Solver.elbow's basis for a vertical shoulder-wrist line.
        singular = norm < .01
        if singular.any():
            alt = np.column_stack([self.sides, np.zeros((2, 2))])
            t[singular] = (alt - axis*np.sum(axis*alt, axis=-1, keepdims=True))[singular]
        t /= np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-12)
        v = np.cross(axis, t)
        # Center the allowed arc on the true lowest point even for the
        # near-vertical basis fallback and include both surface intersections.
        middle = np.arctan2(-v[..., 2], -t[..., 2])
        half = np.arccos(np.clip((center[..., 2]-ceiling)/np.maximum(vertical, 1e-12), -1., 1.))
        angle = middle[..., None] + half[..., None]*np.linspace(-1., 1., 17)
        if previous is not None:
            offset = (np.radians(previous[11:])-middle+np.pi) % (2*np.pi) - np.pi
            angle = np.concatenate((angle, (middle + np.clip(offset, -half, half))[..., None]), axis=2)
        elbows = center[:, :, None] + radius[:, :, None, None]*(
            t[:, :, None]*np.cos(angle)[..., None]+v[:, :, None]*np.sin(angle)[..., None])
        upper = (elbows-bank.shoulders[:, :, None])/self.lengths[None, :, None, 0, None]
        fore = (wrists[None, :, None]-elbows)/self.lengths[None, :, None, 1, None]
        axes = np.array([self.solver.palm_axes(h, tuple(targets[h])) for h in 'LR'])
        local = np.einsum('bhpj,hkj->bhpk', fore, axes)
        lateral = np.degrees(np.arctan2(local[..., 1], local[..., 0]))
        flex = np.degrees(np.arcsin(np.clip(local[..., 2], -1., 1.)))
        incline = np.degrees(np.arccos(np.clip(-upper[..., 2], -1., 1.)))
        # Cross-body space is measured in two different frames: the upper
        # arm follows the chest, the forearm must retain room along the keys.
        cross = np.clip((-self.sides*((wrists-self.neutral)@self.right)-.025)/.09, 0., 1.)
        outward = self.sides[None, :, None]*np.einsum('bhpj,bj->bhp', upper, bank.chest[:, :, 0])
        forward = np.einsum('bhpj,bj->bhp', upper, bank.chest[:, :, 1])
        depth_gap = fore @ self.forward
        x_gap = self.sides[None, :, None]*((elbows @ self.right)-surface.lateral[None, :, None])
        fore_pitch = np.degrees(np.arcsin(np.clip(fore[..., 2], -1., 1.)))
        cross_error = np.maximum.reduce([(-.10-outward)/.09, -forward/.09,
            (.12-depth_gap)/.10, (.18-x_gap/self.lengths[None, :, None, 1])/.12,
            (abs(fore_pitch)-25.)/15.])
        violation = np.maximum.reduce([np.zeros_like(incline), (-20.-lateral)/12.,
            (lateral-45.)/12., (abs(flex)-45.)/12., cross[None, :, None]*cross_error])
        # The 45 degree inclination is a preference inside a playable route.
        comfort = (.8*(np.maximum(0., incline-45.)/10.)**2 + .10*(lateral/40.)**2
                   + .08*(flex/35.)**2 + .04*(fore_pitch/30.)**2)
        if old_upper is not None:
            step = np.degrees(np.arccos(np.clip(np.sum(upper*old_upper[None, :, None], axis=-1), -1., 1.)))
            comfort += .7*(step/12.)**2
        # Keep an alternate branch on each side of the circle for clothing /
        # inter-arm clearance, in addition to the independently best branch.
        body_cost = self.body_cost(bank,reference,previous)
        if len(bank.q) > 48 and bank.stage[0] != 0:
            # Consider every height-feasible body. Use four elbow branches for
            # a cheap clearance estimate, then test the full arc on finalists.
            b, h = np.ogrid[:len(bank.q),:2]
            best_wrist = np.argmin(1000*violation+comfort,axis=2)
            probes = np.stack([best_wrist,*[np.full_like(best_wrist,k) for k in (4,8,12)]],axis=-1)
            explored = elbows[b[:,:,None],h[:,:,None],probes]
            gap = self.estimated_gap(bank,explored,wrists[None,:,None,:])
            possible = np.maximum(violation[b[:,:,None],h[:,:,None],probes],(.001-gap)/.006)
            priority = np.min(possible,axis=2).max(axis=1)
            ordered = np.lexsort((body_cost,np.ceil(priority*4)))
            keep = list(ordered[:20])
            for sector in np.array_split(np.argsort(bank.totals[:,2]),9):
                chosen = sector[np.lexsort((body_cost[sector],priority[sector]))[:2]]
                keep.extend(chosen)
            keep = np.unique(keep)
            bank = bank.subset(keep)
            elbows, angle, middle = elbows[keep], angle[keep], middle[keep]
            violation, comfort, body_cost = violation[keep], comfort[keep], body_cost[keep]
        if cache_key is not None:
            self.recent[int(bank.stage[0])] = self.tick, cache_key, bank
        estimated = np.maximum(0., (.001-self.estimated_gap(bank,elbows,wrists[None,:,None,:]))/.006)
        proxy = np.maximum(violation,estimated)
        branch_order = 1000*np.ceil(4*proxy-1e-7) + comfort
        picks = np.stack([np.argmin(branch_order, axis=2),
            np.argmin(np.where(angle < middle[..., None]-.12, branch_order, np.inf), axis=2),
            np.argmin(np.where(angle > middle[..., None]+.12, branch_order, np.inf), axis=2)], axis=-1)
        left = picks[:, 0, [0, 1, 2, 0, 0, 1, 2, 1, 2]]
        right = picks[:, 1, [0, 0, 0, 1, 2, 1, 1, 2, 2]]
        ids = np.arange(len(bank.q))[:, None]
        lower = np.maximum(violation[ids, 0, left], violation[ids, 1, right])
        cost = body_cost[:, None]+comfort[ids, 0, left]+comfort[ids, 1, right]
        predicted = np.maximum(proxy[ids,0,left],proxy[ids,1,right])
        order = np.lexsort((cost.ravel(), np.ceil(4*predicted.ravel()-1e-6)))
        seen = set()
        best = None
        for flat in order:
            b, pair = divmod(int(flat), left.shape[1])
            phi = (angle[b, 0, left[b, pair]], angle[b, 1, right[b, pair]])
            key = (b, round(float(phi[0]), 7), round(float(phi[1]), 7))
            if key in seen:
                continue
            seen.add(key)
            rank = (int(np.ceil(max(0., lower[b, pair]-1e-6))), int(bank.stage[b]), float(cost[b, pair]))
            if best is not None and rank >= best.rank:
                if len(seen) >= 16:
                    break
                continue  # Measured clearance can only worsen this pair.
            q = bank.q[b].copy()
            q[11:] = np.degrees(phi)
            geom, _ = self.solver.geometry(q, targets)
            gap = min(geom['L']['gap'].min(), geom['R']['gap'].min(), self.solver.interarm_gaps(geom).min())
            error = max(lower[b, pair], (.001-gap)/.006, 0.)
            row = Choice(q, targets, np.zeros(2), float(error), float(cost[b, pair]), int(bank.stage[b]))
            if best is None or row.rank < best.rank:
                best = row
            if row.violation <= 1e-6 or len(seen) >= 10:
                break
        return best

    def projected_wrists(self, shoulders, wrists, surface):
        """Keep exact wrists where possible, otherwise fit the two segments below each key plane."""
        s = shoulders
        l1, l2 = self.lengths[:, 0], self.lengths[:, 1]
        dist, axis, _, _, _, lowest = elbow_circle(s, wrists, self.lengths)
        exact = ((lowest <= height_ceiling(surface, lowest, dist/self.spans))
                 & (dist >= abs(l1-l2)+.0003) & (dist <= self.spans-.0003))
        # Project onto the upper-arm sphere cut by the ordinary key plane.
        # Select the nearest/farthest elbow according to the missing reach.
        delta = wrists-s
        cap_z = (surface.height-2*SURFACE_MARGIN-s[..., 2])/l1
        allowed = (cap_z >= -1.) | exact
        def cap_direction(direction):
            z = np.minimum(direction[..., 2], np.clip(cap_z, -1., 1.))
            horizontal = direction[..., :2]
            norm = np.linalg.norm(horizontal, axis=-1, keepdims=True)
            horizontal = np.where(norm>1e-10, horizontal/np.maximum(norm, 1e-10), self.forward[:2])
            return np.concatenate([horizontal*np.sqrt(np.maximum(0.,1.-z*z))[...,None],z[...,None]],axis=-1)
        near, far = cap_direction(axis), cap_direction(-axis)
        near_error = abs(np.linalg.norm(delta-near*l1[:,None],axis=-1)-l2)
        far_error = abs(np.linalg.norm(delta-far*l1[:,None],axis=-1)-l2)
        upper = np.where((near_error<=far_error)[...,None],near,far)
        elbow = s+upper*l1[:, None]
        fore = delta-upper*l1[:, None]
        fore /= np.maximum(np.linalg.norm(fore, axis=-1, keepdims=True), 1e-12)
        dot = (upper*fore).sum(axis=-1, keepdims=True)
        perp = fore-dot*upper
        norm = np.linalg.norm(perp, axis=-1, keepdims=True)
        fallback = self.forward-upper*(upper@self.forward)[..., None]
        fallback = np.where(np.linalg.norm(fallback, axis=-1, keepdims=True)>.01, fallback, np.cross(upper, self.right))
        perp = np.where(norm>1e-8, perp, fallback)
        perp /= np.maximum(np.linalg.norm(perp, axis=-1, keepdims=True), 1e-12)
        dot = np.clip(dot, -np.cos(np.radians(7.)), np.cos(np.radians(7.)))
        fore = dot*upper+np.sqrt(1.-dot*dot)*perp
        fitted = np.where(exact[..., None], wrists, elbow+l2[:, None]*fore)
        correction = np.linalg.norm(fitted-wrists, axis=-1)
        return fitted, correction, allowed

    def project(self, targets, surface, reference, previous, old_upper):
        """Find a small fixed-bone wrist correction only after all exact stages failed."""
        wrists = np.array([targets[h][:3] for h in 'LR'])
        fitted, correction, legal = self.projected_wrists(self.grid.shoulders, wrists, surface)
        allowed = legal.all(axis=1)
        weighted = np.max(correction*np.where(surface.active, 1., .8), axis=1)
        order = np.lexsort((self.body_cost(self.grid, reference, previous), np.ceil(weighted/.001)))
        best = None
        for i in order[allowed[order]][:16]:
            new = {h: np.r_[fitted[i, j], targets[h][3:]] for j, h in enumerate('LR')}
            row = self.inspect(self.grid.subset([i]), new, surface, reference, previous, old_upper)
            if row is None:
                continue
            row.correction = correction[i].copy()
            rank = (int(np.ceil(weighted[i]/.002)), row.rank)
            if best is None or rank < best[0]:
                best = rank, row
        if best is None:
            raise ValueError('No height-safe wrist correction found in the bounded seated posture bank')
        return best[1]

    def solve(self, targets, surface, reference=None, previous=None, old_upper=None, required=None, dt=1/24):
        local = None
        self.tick += 1
        # At most three nearby playback frames can reuse the assisted shortlist.
        # Pure turns are always searched afresh. Every reused body is checked
        # against today's wrists, chord and key depths; lost reach reopens the bank.
        signature = None
        if previous is not None:
            signature = np.r_[*[targets[h][:3]/.006 for h in 'LR'], *[targets[h][3:]/3. for h in 'LR'],
                              surface.height/.003, surface.lateral/.018, 2.*surface.edge, 2.*surface.active]
            seeds = [previous, reference, required]
            bodies = [body_pose()]
            for q in seeds:
                if q is None:
                    continue
                pure = q.copy()
                pure[:9].reshape(3, 3)[:, :2] = 0.
                pure[[2, 5, 8]] *= min(1., TURN_ONLY/max(abs(pure[[2, 5, 8]].sum()), 1e-9))
                sagittal = q.copy()
                sagittal[[1,4,7]] = 0.
                bodies.extend((q, sagittal, pure))
            local = self.bank(np.unique(np.array(bodies), axis=0))
        best = None
        for stage, grid in enumerate(self.stages):
            local_win = None if local is None else self.inspect(local.subset(local.stage == stage), targets, surface,
                                                                 reference, previous, old_upper)
            if local_win is not None and local_win.violation <= 1e-6:
                best = local_win
                break
            broad = None
            cached = self.recent.get(stage) if stage and signature is not None else None
            if cached and self.tick-cached[0]<=3 and np.max(abs(signature-cached[1]))<=1.:
                broad = self.inspect(cached[2], targets, surface, reference, previous, old_upper)
            if broad is None:
                self.full_searches += 1
                broad = self.inspect(grid, targets, surface, reference, previous, old_upper, cache_key=signature if stage else None)
            for row in (local_win, broad):
                if row is not None and (best is None or row.rank < best.rank):
                    best = row
            if best is not None and best.violation <= 1e-6:
                break
        if best is None:
            return self.project(targets, surface, reference, previous, old_upper)
        # Ease out of an earlier necessary lean. Every intermediate pose must
        # pass the same bilateral geometry; no blending of baked arm rotations.
        if previous is not None:
            q = previous.copy()
            previous_stage = int(posture_stage(previous))
            returning = previous_stage > best.stage
            if previous_stage == best.stage:
                prev_axes = previous[:9].reshape(3,3).sum(axis=0)
                next_axes = best.q[:9].reshape(3,3).sum(axis=0)
                returning = np.linalg.norm(next_axes/[12.,10.,45.]) < np.linalg.norm(prev_axes/[12.,10.,45.])
            delta = best.q[:11]-previous[:11]
            if returning:
                delta *= -np.expm1(-dt/.32)
            q[:11] += np.clip(delta, -BODY_SPEED*dt, BODY_SPEED*dt)
            if np.max(abs(q[:11]-best.q[:11])) > .25:
                smooth = self.inspect(self.bank([q]), targets, surface, reference, previous, old_upper)
                if smooth is not None and smooth.rank[0] <= best.rank[0]:
                    smooth.stage, smooth.returning = best.stage, returning
                    return smooth
        return best
