"""Exact-frame cross-modal geometry."""
from .normalization import distance
from .schema import FeatureBundle

def extract_fusion(hand_signals, face_signals, pose_signals):
    out=FeatureBundle()
    for slot in ("h0","h1"):
        hx=hand_signals.get(f"{slot}.lm0.x"); hy=hand_signals.get(f"{slot}.lm0.y")
        # Pose wrist alignment and mouth/face relationships use normalized image coordinates.
        for side in ("left","right"):
            px=pose_signals.get(f"pose.image.{side}_wrist.x"); py=pose_signals.get(f"pose.image.{side}_wrist.y")
            out.add(f"fusion.{slot}_wrist_to_{side}_pose_wrist",distance((hx,hy),(px,py),2) if None not in (hx,hy,px,py) else None)
        cx=face_signals.get("face.bbox_center_x"); cy=face_signals.get("face.bbox_center_y")
        out.add(f"fusion.{slot}_wrist_to_face_center",distance((hx,hy),(cx,cy),2) if None not in (hx,hy,cx,cy) else None)
        for finger,tip in (("thumb",4),("index",8),("middle",12),("ring",16),("pinky",20)):
            tx=hand_signals.get(f"{slot}.lm{tip}.x");ty=hand_signals.get(f"{slot}.lm{tip}.y")
            mx=face_signals.get('face.mouth_center_x');my=face_signals.get('face.mouth_center_y')
            out.add(f"fusion.{slot}_{finger}_tip_to_mouth",distance((tx,ty),(mx,my),2) if None not in (tx,ty,mx,my) else None)
    for name in ("mouth_aspect_ratio","eye_aspect_ratio"):
        out.add(f"fusion.context.{name}",face_signals.get(f"face.{name}"))
    return out
