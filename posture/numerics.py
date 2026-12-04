"""Finite differences must keep a full meaningful step near joint bounds."""


def bounded_delta(value,step,lower,upper):
    if value+step<=upper:return step
    if value-step>=lower:return -step
    return upper-value if upper-value>=value-lower else lower-value
