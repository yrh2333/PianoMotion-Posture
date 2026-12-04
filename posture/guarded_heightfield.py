"""Conservative raster lookup near float32-sensitive cell boundaries."""
import numpy as np
from performer.checks import Heightfield,CELL

UNCERTAINTY_M=.00001


class GuardedHeightfield(Heightfield):
    def __init__(self,base):self.__dict__.update(base.__dict__)

    def boundary_points(self,points):
        cell=(points[:,:2]-self.origin)/CELL;fraction=cell-np.floor(cell)
        return np.flatnonzero(np.any((fraction<=UNCERTAINTY_M/CELL)|(fraction>=1-UNCERTAINTY_M/CELL),axis=1))

    def penetration(self,points,depths,own=None,brush=False):
        result=super().penetration(points,depths,own,brush);ids=self.boundary_points(points)
        if not len(ids):return result
        subset=None if own is None else (own[0],own[1][ids])
        for x,y in ((-1,-1),(-1,1),(1,-1),(1,1)):
            trial=points[ids].copy();trial[:,:2]+=np.array([x,y])*UNCERTAINTY_M
            result[ids]=np.maximum(result[ids],super().penetration(trial,depths,subset,brush))
        return result

    def split(self,points,depths,own_pitch):
        hard,wanted=super().split(points,depths,own_pitch);ids=self.boundary_points(points)
        for x,y in ((-1,-1),(-1,1),(1,-1),(1,1)) if len(ids) else ():
            trial=points[ids].copy();trial[:,:2]+=np.array([x,y])*UNCERTAINTY_M
            more,brush=super().split(trial,depths,own_pitch);hard[ids]=np.maximum(hard[ids],more)
            for pitch,depth in brush.items():wanted[pitch]=max(wanted.get(pitch,0.),depth)
        return hard,wanted
