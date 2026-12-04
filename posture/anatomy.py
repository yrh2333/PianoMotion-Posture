"""Floor-relative upper-arm limits, independent of Blender bone local axes."""
import numpy as np

MAX_UPPER_DEGREES=45.
VERSION='distributed-spine-fixed-wrist-v2'
MAX_CROSS_FOREARM_PITCH_DEGREES=15.
MAX_ELBOW_ABOVE_WRIST_M=.002
WRIST_RADIAL_DEGREES=20.
WRIST_ULNAR_DEGREES=45.
WRIST_FLEX_DEGREES=45.


def wrist_passed(lateral,flex):
    return bool(-WRIST_RADIAL_DEGREES-.005<=lateral<=WRIST_ULNAR_DEGREES+.005 and abs(flex)<=WRIST_FLEX_DEGREES+.005)


def wrist_residual(lateral,flex):
    return np.array([max(0,-lateral-(WRIST_RADIAL_DEGREES-1)),max(0,lateral-(WRIST_ULNAR_DEGREES-1)),max(0,abs(flex)-(WRIST_FLEX_DEGREES-1))])/2*8


def wrist_quality(lateral,flex):
    return max(-lateral-(WRIST_RADIAL_DEGREES-1),lateral-(WRIST_ULNAR_DEGREES-1),abs(flex)-(WRIST_FLEX_DEGREES-1))


def measurements(shoulder,elbow,wrist,side,right_axis=(1.,0.,0.),chest_right=None,chest_forward=None):
    shoulder,elbow,wrist=map(lambda x:np.asarray(x,float),(shoulder,elbow,wrist))
    right=np.asarray(right_axis,float).copy();right[2]=0.;right/=np.linalg.norm(right)
    forward=np.cross([0.,0.,1.],right)
    upper=elbow-shoulder;lower=wrist-elbow;length=np.linalg.norm(upper)
    crossing=bool(-side*((wrist-shoulder)@right)>.025)
    # Cross-task classification stays in the piano frame. Only the direction
    # of a naturally forward/outward upper arm follows the turned chest.
    body_right=right if chest_right is None else np.asarray(chest_right,float)
    body_forward=forward if chest_forward is None else np.asarray(chest_forward,float)
    return dict(upper_to_down_degrees=float(np.degrees(np.arccos(np.clip(-upper[2]/length,-1,1)))),
        upper_outward_m=float(side*(upper@body_right)),upper_forward_m=float(upper@body_forward),
        elbow_above_wrist_m=float(elbow[2]-wrist[2]),
        forearm_pitch_degrees=float(np.degrees(np.arctan2(lower[2],np.linalg.norm(lower[:2])))),
        cross_body=crossing,upper_length_m=float(length),upper_delta=upper.tolist())


def passed(row):
    return bool(row['upper_to_down_degrees']<=MAX_UPPER_DEGREES+.001 and row['elbow_above_wrist_m']<=MAX_ELBOW_ABOVE_WRIST_M+1e-6 and
        (not row['cross_body'] or (row['upper_outward_m']>=-.10*row['upper_length_m']-1e-6 and
        row['upper_forward_m']>=-1e-6 and row['elbow_above_wrist_m']<=MAX_ELBOW_ABOVE_WRIST_M+1e-6 and
        abs(row['forearm_pitch_degrees'])<=MAX_CROSS_FOREARM_PITCH_DEGREES+.001)))


def residual(row):
    result=[max(0,row['upper_to_down_degrees']-42.)/2*12,max(0,row['elbow_above_wrist_m']-.0005)/.002*6]
    if row['cross_body']:
        result.extend([max(0,-.08*row['upper_length_m']-row['upper_outward_m'])/.002*6,
            max(0,.015-row['upper_forward_m'])/.002*6,
            max(0,row['elbow_above_wrist_m']-.0005)/.002*6,
            max(0,abs(row['forearm_pitch_degrees'])-10.)/2*6])
    else:result.extend([0.,0.,0.,0.])
    return np.array(result)
