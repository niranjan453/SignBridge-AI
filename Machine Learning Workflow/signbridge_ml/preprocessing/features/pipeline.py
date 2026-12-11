"""Exact-reference Task 6 reader and deterministic Task 7 feature pipeline."""
from __future__ import annotations
import csv, json, time, zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
from .schema import FeatureBundle, FEATURE_SCHEMA_VERSION
from .hand_features import extract_hand
from .face_features import extract_face
from .pose_features import extract_pose
from .fusion_features import extract_fusion
from .temporal_features import MAX_GAP_MS

BASE=Path('/home/akpod/datasets/signbridge/isign_v1_1')
def _jsonl_by_lines(path, wanted):
    result={}
    if not wanted:return result
    with path.open(encoding='utf8') as f:
        for i,line in enumerate(f,1):
            if i in wanted: result[i]=json.loads(line)
            if i>=max(wanted):break
    return result

def _splits():
    out={}
    for split in ('train','validation','test'):
        p=BASE/'prepared_v1'/'splits'/f'{split}.csv'
        with p.open(encoding='utf8',newline='') as f:
            for r in csv.DictReader(f):
                uid=r.get('uid') or r.get('video_uid') or r.get('id')
                if uid: out[uid]=split
    return out

def extract_dataset(source=BASE/'task_6/synchronized/synchronized.jsonl', output=None):
    started=time.perf_counter(); envelopes=[json.loads(x) for x in source.open(encoding='utf8') if x.strip()]
    seen=set(); hand_refs=defaultdict(set); pose_refs=defaultdict(set); uids={}
    for n,e in enumerate(envelopes):
        key=(e['video_uid'],e.get('session_id'),e['source_frame_index'])
        if key in seen: raise ValueError(f'duplicate canonical frame key: {key}')
        seen.add(key)
        if n and envelopes[n-1]['video_uid']==e['video_uid'] and e['source_timestamp_ms']<=envelopes[n-1]['source_timestamp_ms']: raise ValueError('non-increasing timestamps')
        uids[e['video_uid']]=1
        for modality,refs in (('hand',hand_refs),('pose',pose_refs)):
            c=e['components'][modality]
            for obs in c.get('observations',[]): refs[Path(obs['artifact'])].add(int(obs['record']['line']))
    cache={p:_jsonl_by_lines(p,lines) for refs in (hand_refs,pose_refs) for p,lines in refs.items()}
    split=_splits(); face_arrays={}; face_paths={}
    rows=[]; feature_names=set(); state_counts=defaultdict(int)
    for e in envelopes:
        uid=e['video_uid']; frame=e['source_frame_index']; comps=e['components']; bundle=FeatureBundle()
        hands=[]
        hc=comps['hand'];
        for o in hc.get('observations',[]):
            src=cache[Path(o['artifact'])][int(o['record']['line'])]
            if src.get('uid')!=uid or src.get('frame_index')!=frame or src.get('timestamp_ms')!=e['source_timestamp_ms']: raise ValueError(f'hand reference mismatch {uid}/{frame}')
            hands.extend(src.get('hands') or [])
        hands=sorted(hands,key=lambda h:(str(h.get('track_id') if h.get('track_id') is not None else 'zz'),str(h.get('handedness') or '')))
        state_counts['hand_'+hc['state']]+=1; bundle.add('quality.hand_count',len(hands))
        for i in range(2):
            if i<len(hands): bundle.merge(extract_hand(hands[i],f'h{i}'))
            else:
                # Stable hand slots have the full declared schema even when unavailable.
                template=extract_hand({},f'h{i}');
                for name in template.values: template.values[name]=None; template.eligible[name]=False
                bundle.merge(template)
        if len(hands)>=2:
            for a,b in ((4,4),(8,8),(12,12),(16,16)):
                pa=hands[0].get('points_xyz_normalized',[]); pb=hands[1].get('points_xyz_normalized',[])
                val=float(np.linalg.norm(np.asarray(pa[a][:3])-np.asarray(pb[b][:3]))) if len(pa)>a and len(pb)>b else None
                bundle.add(f'hands.interhand.tip_distance.{a}',val)
            p0=hands[0].get('points_xyz_normalized',[]); p1=hands[1].get('points_xyz_normalized',[])
            for ax,k in zip('xyz',range(3)):
                bundle.add(f'hands.interhand.wrist_delta.{ax}',float(p0[0][k])-float(p1[0][k]) if len(p0)>0 and len(p1)>0 else None)
            normals=[bundle.values.get(f'h{i}.palm_normal.{axis}') for i in (0,1) for axis in 'xyz']
            bundle.add('hands.interhand.palm_normal_dot',sum(normals[k]*normals[k+3] for k in range(3)) if all(v is not None for v in normals) else None)
        else:
            bundle.add('hands.interhand.palm_normal_dot',None,eligible=False)
        bundle.metadata.update({'video_uid':uid,'session_id':e.get('session_id'),'frame_index':frame,'timestamp_ms':e['source_timestamp_ms'],'split':split.get(uid,'unassigned'),'hand_state':hc['state']})
        bundle.metadata['hand_source_line']=next((int(o['record']['line']) for o in hc.get('observations',[])),None)
        bundle.metadata['face_source_slot']=next((int(o['record']['frame_slot']) for o in comps['face'].get('observations',[])),None)
        bundle.metadata['pose_source_line']=next((int(o['record']['line']) for o in comps['pose'].get('observations',[])),None)
        bundle.metadata['association_mode']=e.get('synchronization',{}).get('mode')
        bundle.metadata['association_status']=e.get('synchronization',{}).get('status')
        # Face observation is stored in a per-video NPZ; exact frame slot/range comes from Task 6.
        fc=comps['face']; face=None
        for o in fc.get('observations',[]):
            p=Path(o['artifact']); loc=o['record'];
            if p not in face_arrays: face_arrays[p]=dict(np.load(p,allow_pickle=False));
            a=face_arrays[p]; slot=int(loc['frame_slot']); start=int(loc['face_start']); end=int(loc['face_end'])
            if int(a['frame_sequence'][slot])!=frame or int(a['timestamp_ms'][slot])!=e['source_timestamp_ms'] or int(a['frame_face_offsets'][slot])!=start or int(a['frame_face_offsets'][slot+1])!=end: raise ValueError(f'face reference mismatch {uid}/{frame}')
            # Detection selection: largest normalized bbox; index order breaks ties deterministically.
            candidates=[]
            for j in range(start,end):
                box=a['bbox_normalized'][j]; area=max(0,float(box[2]-box[0]))*max(0,float(box[3]-box[1])); candidates.append((area,-j,j))
            if candidates:
                j=max(candidates)[2]; face=(a['landmarks_normalized_xyz'][j],a['bbox_normalized'][j],int(a['track_id'][j]) if 'track_id' in a else None)
        bundle.metadata['face_count']=int(sum(max(0,int(o['record']['face_end'])-int(o['record']['face_start'])) for o in fc.get('observations',[])))
        state_counts['face_'+fc['state']]+=1
        face_bundle=extract_face(*face) if face else extract_face([])
        if not face:
            for name in face_bundle.values: face_bundle.eligible[name]=False
        bundle.merge(face_bundle)
        poses=[]; pc=comps['pose']
        for o in pc.get('observations',[]):
            src=cache[Path(o['artifact'])][int(o['record']['line'])]
            if src.get('uid',src.get('source_id'))!=uid or src.get('frame_index')!=frame or src.get('timestamp_ms')!=e['source_timestamp_ms']: raise ValueError(f'pose reference mismatch {uid}/{frame}')
            poses.extend(src.get('poses') or [])
        state_counts['pose_'+pc['state']]+=1
        pose=poses[0] if poses else None
        pb=extract_pose((pose or {}).get('landmarks') or [])
        if not pose:
            for name in pb.values: pb.eligible[name]=False
        bundle.merge(pb)
        # Feature signals retain trajectories for selected points, keyed by stable track id.
        for i,h in enumerate(hands[:2]):
            points=h.get('points_xyz_normalized') or []
            if points: bundle.signals[f'h{i}.wrist_xy']=tuple(map(float,points[0][:2])); bundle.metadata[f'h{i}.wrist_xy.track_id']=h.get('track_id')
        if face and len(face[0]):
            bundle.signals['face.center_xy']=((float(face[1][0]+face[1][2])/2),(float(face[1][1]+face[1][3])/2))
            bundle.metadata['face.center_xy.track_id']=face[2]
        for side in ('left','right'):
            p=pb.values.get(f'pose.image.{side}_wrist.x'); q=pb.values.get(f'pose.image.{side}_wrist.y')
            if p is not None and q is not None:
                bundle.signals[f'pose.{side}_wrist_xy']=(p,q)
                bundle.metadata[f'pose.{side}_wrist_xy.track_id']=pose.get('track_id')
        for i,h in enumerate(hands[:2]):
            points=h.get('points_xyz_normalized') or []
            if len(points)>20:
                bundle.signals[f'h{i}.index_tip_xy']=tuple(map(float,points[8][:2]))
                bundle.metadata[f'h{i}.index_tip_xy.track_id']=h.get('track_id')
        bundle.metadata['track_id']=hands[0].get('track_id') if hands else None
        bundle.metadata['pose_state']=pc['state']; bundle.metadata['face_state']=fc['state']; bundle.metadata['pose_count']=len(poses)
        bundle.metadata['hand_invalid_landmarks']=sum(not bool(h.get('landmarks_21_finite',False)) for h in hands)
        bundle.metadata['hand_out_of_frame_landmarks']=sum(bundle.quality.get(f'h{i}.out_of_frame_landmarks',0) for i in range(min(2,len(hands))))
        bundle.metadata['face_invalid_landmarks']=face_bundle.quality.get('face.invalid_landmarks',0) if face else 0
        bundle.metadata['pose_invalid_landmarks']=sum(not bool(l.get('valid',False)) for l in ((pose or {}).get('landmarks') or []))
        # Exact-alignment fusion values use the same canonical envelope only.
        fusion=extract_fusion(bundle.values,bundle.values,bundle.values); bundle.merge(fusion)
        rows.append(bundle); feature_names.update(bundle.values)
    # Timestamp-aware derivatives are computed per video and track, sorted canonical order.
    from .temporal_features import add_temporal
    per_video=defaultdict(list)
    for r in rows: per_video[(r.metadata['video_uid'],r.metadata['session_id'])].append(r)
    for group in per_video.values(): add_temporal(group,MAX_GAP_MS)
    feature_names.update(k for r in rows for k in r.values)
    names=sorted(feature_names); values=np.full((len(rows),len(names)),np.nan,dtype=np.float32); eligible=np.zeros_like(values,dtype=np.bool_)
    for i,r in enumerate(rows):
        for j,name in enumerate(names):
            v=r.values.get(name); eligible[i,j]=r.eligible.get(name,True)
            if v is not None and np.isfinite(float(v)): values[i,j]=float(v)
    metadata=[r.metadata for r in rows]
    return {'values':values,'eligible':eligible,'feature_names':names,'metadata':metadata,'rows':rows,
            'runtime_seconds':time.perf_counter()-started,'video_count':len(uids),'state_counts':dict(state_counts),'schema_version':FEATURE_SCHEMA_VERSION}

def write_outputs(result, root):
    root=Path(root); (root/'features').mkdir(parents=True,exist_ok=True); (root/'manifests').mkdir(parents=True,exist_ok=True); (root/'logs').mkdir(parents=True,exist_ok=True)
    np.savez_compressed(root/'features/task7_features.npz',values=result['values'],eligible=result['eligible'],feature_names=np.asarray(result['feature_names']))
    cols=sorted({k for m in result['metadata'] for k in m})
    with (root/'features/rows.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=cols); w.writeheader(); w.writerows(result['metadata'])
    def unit(name):
        if name.startswith('quality.') or name.endswith('_count'): return 'count'
        if '.world_m.' in name: return 'm'
        if 'visibility.' in name or 'presence.' in name or 'handedness_score' in name: return 'detector score [0,1]'
        if 'angle_rad.' in name or 'direction_rad.' in name or 'roll_rad' in name: return 'rad'
        if name.startswith('temporal.velocity') or name.startswith('temporal.acceleration'): return 'normalized units/s' if 'velocity' in name else 'normalized units/s^2'
        if name.startswith('temporal.displacement'): return 'normalized units'
        if 'aspect_ratio' in name or 'brow_eye_gap_norm' in name or 'shoulder_rel.' in name or '_rel.' in name: return 'dimensionless'
        if '.image.' in name or '.bbox_center_' in name or '.bbox_width' in name or '.bbox_height' in name: return 'normalized image coordinate'
        if name.startswith('temporal.'): return 'feature-specific (see feature family definition)'
        if '.dist.' in name or '.segment.' in name or '.tip_' in name or 'shoulder_width' in name or 'face_width' in name or 'face_height' in name or '.scale.' in name: return 'normalized-coordinate units'
        if '.lm' in name: return 'normalized model coordinate'
        return 'feature-specific dimensionless geometry'
    schema={'schema_version':result['schema_version'],'rows':len(result['metadata']),'dimensions':len(result['feature_names']),'features':result['feature_names'],'feature_units':{n:unit(n) for n in result['feature_names']},'timestamp_unit':'ms','max_temporal_gap_ms':MAX_GAP_MS,'face_selection':'largest normalized bbox area; source order tie-break','missing_value':'NaN with explicit eligibility mask'}
    (root/'manifests/schema.json').write_text(json.dumps(schema,indent=2)+'\n')
