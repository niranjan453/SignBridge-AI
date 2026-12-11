"""Interpretable geometry for MediaPipe's 21-point hand topology."""
from __future__ import annotations

from .normalization import distance, joint_angle, polygon_area
from .schema import FeatureBundle

FINGERS = {"thumb": (1, 2, 3, 4), "index": (5, 6, 7, 8), "middle": (9, 10, 11, 12),
           "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}
ANGLE_TRIPLETS = {**{f"{name}_pip":(ids[0],ids[1],ids[2]) for name,ids in FINGERS.items() if name!="thumb"},
                  **{f"{name}_dip":(ids[1],ids[2],ids[3]) for name,ids in FINGERS.items() if name!="thumb"},
                  "thumb_mcp_proxy":(1,2,3),"thumb_ip":(2,3,4)}

def extract_hand(hand: dict, prefix: str) -> FeatureBundle:
    out = FeatureBundle()
    raw = hand.get("points_xyz_normalized") or []
    pts = [tuple(map(float, p[:3])) if len(p) >= 3 and all(_finite(x) for x in p[:3]) else None for p in raw[:21]]
    pts += [None] * (21-len(pts))
    for i,p in enumerate(pts):
        for axis,v in zip("xyz", p or (None,None,None)): out.add(f"{prefix}.lm{i}.{axis}", v)
    wrist = pts[0]
    palm_width = distance(pts[5],pts[17],3)
    wrist_middle = distance(pts[0],pts[9],3)
    for scale_name, scale in (("palm",palm_width),("wrist_middle",wrist_middle)):
        out.add(f"{prefix}.scale.{scale_name}",scale)
        for i,p in enumerate(pts):
            for axis,k in zip("xyz",range(3)):
                value=(p[k]-wrist[k])/scale if p and wrist and scale and scale>1e-9 else None
                out.add(f"{prefix}.{scale_name}_rel.lm{i}.{axis}",value)
    for i in range(21):
        for j in range(i+1,21): out.add(f"{prefix}.dist.lm{i}_{j}",distance(pts[i],pts[j],3))
    for name,ids in FINGERS.items():
        for a,b in zip(ids,ids[1:]): out.add(f"{prefix}.segment.{name}_{a}_{b}",distance(pts[a],pts[b],3))
        out.add(f"{prefix}.tip_wrist.{name}",distance(pts[0],pts[ids[-1]],3))
    for name,(a,b,c) in ANGLE_TRIPLETS.items(): out.add(f"{prefix}.angle_rad.{name}",joint_angle(pts[a],pts[b],pts[c],3))
    for name,tip in (("thumb_index",4),("thumb_middle",4),("index_middle",8),("middle_ring",12),("ring_pinky",16)):
        other={"thumb_index":8,"thumb_middle":12,"index_middle":12,"middle_ring":16,"ring_pinky":20}[name]
        out.add(f"{prefix}.tip_distance.{name}",distance(pts[tip],pts[other],3))
    out.add(f"{prefix}.palm_area",polygon_area([pts[i] for i in (0,5,9,13,17)]))
    normal=_palm_normal(pts)
    for axis,v in zip("xyz",normal or (None,None,None)): out.add(f"{prefix}.palm_normal.{axis}",v)
    out.metadata.update({f"{prefix}.track_id":hand.get("track_id"),f"{prefix}.handedness":hand.get("handedness"),
                         f"{prefix}.handedness_score":hand.get("handedness_score"),f"{prefix}.track_status":hand.get("track_status")})
    out.quality[f"{prefix}.invalid_landmarks"] = sum(p is None for p in pts)
    out.quality[f"{prefix}.out_of_frame_landmarks"] = sum(p is not None and (p[0]<0 or p[0]>1 or p[1]<0 or p[1]>1) for p in pts)
    return out

def _palm_normal(p):
    if not all(p[i] for i in (0,5,17)): return None
    a=[p[5][i]-p[0][i] for i in range(3)]; b=[p[17][i]-p[0][i] for i in range(3)]
    n=[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
    norm=sum(x*x for x in n)**.5
    return tuple(x/norm for x in n) if norm>1e-9 else None
def _finite(x):
    try: return __import__('math').isfinite(float(x))
    except (ValueError,TypeError): return False
