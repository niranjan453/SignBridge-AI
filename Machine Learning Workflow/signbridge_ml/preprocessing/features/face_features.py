"""Interpretable face geometry from selected MediaPipe face-mesh indices."""
from __future__ import annotations
from .normalization import distance, mean_finite
from .schema import FeatureBundle

def extract_face(landmarks, bbox=None, track_id=None, prefix="face"):
    out=FeatureBundle(); pts=[]
    for p in landmarks:
        try:
            q=tuple(float(v) for v in p[:3]); pts.append(q if all(__import__('math').isfinite(x) for x in q) else None)
        except (TypeError,ValueError): pts.append(None)
    def d(i,j): return distance(pts[i],pts[j],2) if max(i,j)<len(pts) else None
    nose=pts[1] if len(pts)>1 else None
    face_scale=d(234,454) or d(10,152)
    out.add(f"{prefix}.face_width",d(234,454)); out.add(f"{prefix}.face_height",d(10,152))
    out.add(f"{prefix}.scale",face_scale)
    out.add(f"{prefix}.mouth_width",d(61,291)); out.add(f"{prefix}.mouth_opening",d(13,14))
    for axis,k in zip('xy',(0,1)): out.add(f"{prefix}.mouth_center_{axis}",pts[13][k] if len(pts)>13 and pts[13] else None)
    out.add(f"{prefix}.mouth_aspect_ratio",(d(13,14)/d(61,291)) if d(61,291) and d(61,291)>1e-9 else None)
    for side, horiz, vertical in (("right",(33,133),((159,145),(158,153))), ("left",(362,263),((386,374),(385,380)))):
        w=d(*horiz); v=mean_finite(d(*pair) for pair in vertical)
        out.add(f"{prefix}.{side}_eye_width",w); out.add(f"{prefix}.{side}_eye_opening",v)
        out.add(f"{prefix}.{side}_eye_aspect_ratio",v/w if v is not None and w and w>1e-9 else None)
    out.add(f"{prefix}.eye_aspect_ratio",mean_finite(out.values.get(f"{prefix}.{s}_eye_aspect_ratio") for s in ("left","right")))
    right_eye=(pts[33],pts[133]) if len(pts)>133 else (None,None)
    left_eye=(pts[362],pts[263]) if len(pts)>362 else (None,None)
    if all(right_eye) and all(left_eye):
        import math
        rc=tuple((right_eye[0][i]+right_eye[1][i])/2 for i in range(2));lc=tuple((left_eye[0][i]+left_eye[1][i])/2 for i in range(2))
        out.add(f"{prefix}.roll_rad",math.atan2(lc[1]-rc[1],lc[0]-rc[0]))
    else: out.add(f"{prefix}.roll_rad",None)
    for side,brow,eye in (("right",(46,52,53,55,63,65,66,70,105,107),(33,133,159,145)),("left",(276,282,283,285,293,295,296,300,334,336),(362,263,386,374))):
        by=mean_finite(pts[i][1] for i in brow if i<len(pts) and pts[i]); ey=mean_finite(pts[i][1] for i in eye if i<len(pts) and pts[i])
        out.add(f"{prefix}.{side}_brow_eye_gap_norm",(ey-by)/face_scale if by is not None and ey is not None and face_scale and face_scale>1e-9 else None)
    if bbox is not None and len(bbox)>=4:
        x1,y1,x2,y2=map(float,bbox[:4]); out.add(f"{prefix}.bbox_center_x",(x1+x2)/2); out.add(f"{prefix}.bbox_center_y",(y1+y2)/2)
        out.add(f"{prefix}.bbox_width",x2-x1); out.add(f"{prefix}.bbox_height",y2-y1)
    else:
        for k in ("bbox_center_x","bbox_center_y","bbox_width","bbox_height"): out.add(f"{prefix}.{k}",None)
    out.metadata[f"{prefix}.track_id"]=track_id
    out.quality[f"{prefix}.invalid_landmarks"]=sum(p is None for p in pts)
    return out
