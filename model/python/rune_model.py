"""Standalone BGR/NHWC 4-point rune ONNX inference. No ROS/Ultralytics dependency."""
from pathlib import Path
import cv2
import numpy as np

WIDTH, HEIGHT, CHANNELS = 640, 384, 13
NAMES = ('blue_R','blue_T','blue_A','red_R','red_T','red_A')
DEFAULT_MODEL = Path(__file__).resolve().parents[1]/'models/kpt-energy-home613-comp1000-20261111-384x640.onnx'

def preprocess(bgr):
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError('Expected a non-empty BGR image with 3 channels')
    if bgr.dtype != np.uint8:
        raise ValueError('Expected uint8 BGR pixels, 0..255')
    # BGR->RGB, /255 and HWC->CHW are INSIDE this custom ONNX graph.
    resized = cv2.resize(bgr, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(resized[None], dtype=np.float32)

def overlaps(a,b):
    # Cross-class convex quadrilateral SAT suppression. Touching counts as overlap.
    for poly in (a,b):
        for i in range(4):
            edge=poly[(i+1)%4]-poly[i]
            axis=np.array([-edge[1],edge[0]],np.float32)
            pa,pb=a@axis,b@axis
            if pa.max()<pb.min() or pb.max()<pa.min():
                return False
    return True

def decode(raw, original_size, policy='export', topk=128, max_r=1, max_fans=5):
    """Return final source-image pixel coordinates; original_size=(width,height).

    export: color>=.5, tag>=[.3,.5,.5][tag] (historical export verification).
    repository: emulate the 2026-11-15 legacy four-point repository branch,
      including its color<.3 early stop, swapped second-stage thresholds,
      and at most two published target fans. Not an exact replica of every backend's
      tie handling or message publication (e.g. missing R diagonal intersection).
    """
    if policy not in ('export','repository'):raise ValueError('Unknown decode policy')
    pred=np.asarray(raw,dtype=np.float32)
    if pred.ndim==3 and pred.shape[0]==1:pred=pred[0]
    if pred.ndim!=2 or pred.shape[1]!=CHANNELS:raise ValueError(f'Expected [1,N,13] or [N,13], got {pred.shape}')
    ow,oh=original_size
    if ow<=0 or oh<=0:raise ValueError('Invalid original image size')
    color=pred[:,8:10];tag=pred[:,10:13]
    ci=color.argmax(1);ti=tag.argmax(1);cc=color.max(1);tc=tag.max(1);scores=cc*tc
    order=np.argsort(-np.where(np.isfinite(scores),scores,-np.inf),kind='stable')
    if topk>0:order=order[:topk]
    kept=[];nr=nf=0
    for i in order:
        row=pred[i]
        if not np.isfinite(row).all():continue
        if policy=='repository':
            if cc[i]<.3:break
            if tc[i]<.5 or cc[i]<(.3,.5,.5)[ti[i]]:continue
        elif cc[i]<.5 or tc[i]<(.3,.5,.5)[ti[i]]:continue
        pts=row[:8].reshape(4,2)
        if abs(cv2.contourArea(pts))<1e-4:continue
        if ti[i]==0 and nr>=max_r:continue
        if ti[i]!=0 and nf>=max_fans:continue
        if any(overlaps(pts,k['keypoints_input']) for k in kept):continue
        if ti[i]==0:nr+=1
        else:nf+=1
        kept.append({'class_id':int(ci[i]*3+ti[i]),'name':NAMES[ci[i]*3+ti[i]],
                     'color_id':int(ci[i]),'tag_id':int(ti[i]),
                     'color_score':float(cc[i]),'tag_score':float(tc[i]),'score':float(scores[i]),
                     'keypoints_input':pts.copy(),
                     'keypoints':pts*np.array([ow/WIDTH,oh/HEIGHT],np.float32)})
    if policy=='repository':
        # This cap is applied by publish_long_result AFTER overlap suppression.
        result=[];targets=0
        for k in kept:
            if k['tag_id']==1:
                if targets>=2:continue
                targets+=1
            result.append(k)
        kept=result
    return kept

class RuneModel:
    def __init__(self,model=DEFAULT_MODEL,provider='CPUExecutionProvider',policy='export',topk=128):
        import onnxruntime as ort
        if provider not in ort.get_available_providers():
            raise RuntimeError(f'{provider} unavailable; available={ort.get_available_providers()}')
        options=ort.SessionOptions();options.intra_op_num_threads=2
        self.session=ort.InferenceSession(str(model),sess_options=options,providers=[provider])
        inputs=self.session.get_inputs();outputs=self.session.get_outputs()
        if len(inputs)!=1 or len(outputs)!=1:raise ValueError('Expected one input and one output')
        i,o=inputs[0],outputs[0]
        if i.name!='images' or i.shape!=[1,HEIGHT,WIDTH,3] or i.type!='tensor(float)':raise ValueError(f'Wrong model input: {i.name} {i.shape} {i.type}')
        if o.name!='output0' or o.shape!=[1,5040,13] or o.type!='tensor(float)':raise ValueError(f'Wrong model output: {o.name} {o.shape} {o.type}')
        self.input_name=i.name;self.output_name=o.name;self.policy=policy;self.topk=topk
    def predict(self,bgr):
        raw=self.session.run([self.output_name],{self.input_name:preprocess(bgr)})[0]
        return decode(raw,(bgr.shape[1],bgr.shape[0]),self.policy,self.topk)

def draw(bgr,detections):
    out=bgr.copy()
    for d in detections:
        p=np.rint(d['keypoints']).astype(np.int32);color=(255,160,0) if d['color_id']==0 else (0,80,255)
        cv2.polylines(out,[p],True,color,2,cv2.LINE_AA)
        for j,q in enumerate(p):
            cv2.circle(out,tuple(q),3,(0,255,255),-1)
            cv2.putText(out,f'P{j}',tuple(q+np.array([5,-5])),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,255,255),1,cv2.LINE_AA)
        cv2.putText(out,f"{d['name']} {d['score']:.2f}",tuple(p[0]+[0,18]),cv2.FONT_HERSHEY_SIMPLEX,.5,color,1,cv2.LINE_AA)
    return out

def serializable(detections):
    return [{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in d.items()} for d in detections]
