"""Timestamp-aware derivatives; never interpolates or bridges long gaps."""
from __future__ import annotations
from collections import defaultdict
from math import sqrt
from .normalization import wrapped_angle_delta
from .schema import FeatureBundle

MAX_GAP_MS=200
def add_temporal(rows, max_gap_ms=MAX_GAP_MS):
    """Attach velocity/acceleration for same-track signals in chronological rows."""
    previous={}; previous_velocity={}
    speed_history=defaultdict(list)
    for row in rows:
        meta=row.metadata; key=(meta.get("video_uid"),meta.get("session_id")); t=meta.get("timestamp_ms")
        for name,value in row.signals.items():
            track=row.metadata.get(name+".track_id", row.metadata.get("track_id"))
            pkey=(key,name); prior=previous.get(pkey); vel=None; accel=None; has_prior_velocity=False
            if value is not None and prior is not None and track==prior[2] and t is not None:
                dt=(t-prior[0])/1000.0
                if 0 < dt <= max_gap_ms/1000.0:
                    if isinstance(value,(tuple,list)) and isinstance(prior[1],(tuple,list)):
                        delta=[float(a)-float(b) for a,b in zip(value,prior[1])]
                        vel=tuple(x/dt for x in delta); vel_mag=sum(x*x for x in vel)**.5
                    elif isinstance(value,(float,int)):
                        delta=wrapped_angle_delta(value,prior[1]) if "angle" in name else value-prior[1]
                        vel=delta/dt; vel_mag=abs(vel)
                    else: vel_mag=None
                    prevv=previous_velocity.get(pkey)
                    has_prior_velocity=bool(prevv and prevv[2]==track and type(vel)==type(prevv[1]))
                    if has_prior_velocity:
                        if isinstance(vel,(tuple,list)):
                            accel=sum(((a-b)/dt)**2 for a,b in zip(vel,prevv[1]))**.5
                        elif isinstance(vel,(int,float)): accel=(vel-prevv[1])/dt
                    if isinstance(vel,(int,float,tuple,list)): previous_velocity[pkey]=(t,vel,track)
                    else: previous_velocity.pop(pkey,None)
                else: previous_velocity.pop(pkey,None)
            is_eligible=value is not None and prior is not None and track==prior[2] and t is not None and 0<(t-prior[0])/1000<=max_gap_ms/1000
            row.add(f"temporal.velocity.{name}",vel_mag if is_eligible else None,eligible=is_eligible)
            row.add(f"temporal.acceleration.{name}",accel,eligible=is_eligible and has_prior_velocity)
            if is_eligible and vel_mag is not None:
                speed_history[pkey].append((t,float(vel_mag),track))
            window=[v for ts,v,tr in speed_history[pkey] if t is not None and t-200<=ts<=t and tr==track]
            speed_history[pkey]=[(ts,v,tr) for ts,v,tr in speed_history[pkey] if t is not None and t-ts<=200 and tr==track]
            window_eligible=value is not None and t is not None and bool(window)
            for stat,fn in (("mean",lambda a:sum(a)/len(a)),("std",lambda a:sqrt(sum((v-sum(a)/len(a))**2 for v in a)/len(a))),
                            ("min",min),("max",max)):
                row.add(f"temporal.window_200ms.{stat}.{name}",fn(window) if window_eligible else None,eligible=window_eligible)
            if isinstance(value,(tuple,list)):
                displacement=(sum((float(a)-float(b))**2 for a,b in zip(value,prior[1]))**.5) if is_eligible and isinstance(prior[1],(tuple,list)) else None
                row.add(f"temporal.displacement.{name}",displacement,eligible=is_eligible)
                if is_eligible and len(value)>=2 and len(prior[1])>=2:
                    import math
                    direction=math.atan2(float(value[1])-float(prior[1][1]),float(value[0])-float(prior[1][0]))
                else: direction=None
                row.add(f"temporal.direction_rad.{name}",direction,eligible=is_eligible)
                for axis,k in zip(('x','y','z'),range(len(vel or ()))):
                    row.add(f"temporal.velocity_component.{name}.{axis}",vel[k] if is_eligible else None,eligible=is_eligible)
            if value is not None and t is not None: previous[pkey]=(t,value,track)
            else: previous.pop(pkey,None); previous_velocity.pop(pkey,None)

def vector_derivatives(times_ms, values, max_gap_ms=MAX_GAP_MS):
    """Pure numeric helper returning velocity and acceleration per second."""
    velocity=[None]*len(values); acceleration=[None]*len(values)
    for i in range(1,len(values)):
        dt=(times_ms[i]-times_ms[i-1])/1000
        if dt<=0 or dt>max_gap_ms/1000 or values[i] is None or values[i-1] is None: continue
        v=[(a-b)/dt for a,b in zip(values[i],values[i-1])] if isinstance(values[i],(tuple,list)) else (values[i]-values[i-1])/dt
        velocity[i]=v
        if i>1 and velocity[i-1] is not None:
            acceleration[i]=[(a-b)/dt for a,b in zip(v,velocity[i-1])] if isinstance(v,(tuple,list)) else (v-velocity[i-1])/dt
    return velocity,acceleration
