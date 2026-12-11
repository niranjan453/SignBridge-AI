"""Pose geometry with visibility-gated shoulder-relative coordinates."""
from __future__ import annotations
from .normalization import distance, joint_angle
from .schema import FeatureBundle

KEYS=("nose","left_eye_inner","left_eye","left_eye_outer","right_eye_inner","right_eye","right_eye_outer","left_ear","right_ear","mouth_left","mouth_right","left_shoulder","right_shoulder","left_elbow","right_elbow","left_wrist","right_wrist","left_pinky","right_pinky","left_index","right_index","left_thumb","right_thumb","left_hip","right_hip","left_knee","right_knee","left_ankle","right_ankle","left_heel","right_heel","left_foot_index","right_foot_index")
def extract_pose(landmarks, prefix="pose", min_visibility=.5):
    out=FeatureBundle(); pts={}; world={}; vis={}
    for i,name in enumerate(KEYS):
        l=landmarks[i] if i<len(landmarks) else {}
        try: v=float(l.get("visibility",0)); vis[name]=v
        except (ValueError,TypeError): v=0; vis[name]=v
        try: p=tuple(float(l[k]) for k in ("image_x","image_y","image_z")); pts[name]=p if v>=min_visibility and all(__import__('math').isfinite(x) for x in p) else None
        except (ValueError,TypeError,KeyError): pts[name]=None
        try: world[name]=tuple(float(l[k]) for k in ("world_x_m","world_y_m","world_z_m"))
        except (ValueError,TypeError,KeyError): world[name]=None
        out.add(f"{prefix}.visibility.{name}",v)
        for ax,x in zip("xyz",pts[name] or (None,None,None)): out.add(f"{prefix}.image.{name}.{ax}",x)
        for ax,x in zip("xyz",world[name] or (None,None,None)): out.add(f"{prefix}.world_m.{name}.{ax}",x)
    ls,rs=pts["left_shoulder"],pts["right_shoulder"]; center=tuple((ls[i]+rs[i])/2 for i in range(3)) if ls and rs else None
    sw=distance(ls,rs,2)
    out.add(f"{prefix}.shoulder_width",sw)
    out.add(f"{prefix}.shoulder_roll_rad",__import__('math').atan2(rs[1]-ls[1],rs[0]-ls[0]) if ls and rs else None)
    for name,p in pts.items():
        for axis,i in zip("xyz",range(3)): out.add(f"{prefix}.shoulder_rel.{name}.{axis}",(p[i]-center[i])/sw if p and center and sw and sw>1e-9 else None)
    for side in ("left","right"):
        s,e,w=(pts[f"{side}_shoulder"],pts[f"{side}_elbow"],pts[f"{side}_wrist"])
        out.add(f"{prefix}.elbow_angle_rad.{side}",joint_angle(s,e,w,2))
        out.add(f"{prefix}.arm_length.{side}",(distance(s,e,2)+distance(e,w,2)) if s and e and w else None)
    hip=pts["left_hip"],pts["right_hip"]
    out.add(f"{prefix}.torso_length",distance(center,tuple((hip[0][i]+hip[1][i])/2 for i in range(3)),2) if center and all(hip) else None)
    out.quality[f"{prefix}.below_visibility_threshold"]=sum(p is None for p in pts.values())
    return out
