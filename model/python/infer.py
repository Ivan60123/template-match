#!/usr/bin/env python3
"""CPU-first image, image-folder, or single-video demo; paths may be anywhere."""
import argparse,json
from pathlib import Path
import cv2
from rune_model import RuneModel,DEFAULT_MODEL,draw,serializable

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,default=DEFAULT_MODEL)
    p.add_argument('--source',type=Path,help='Image, image directory, or single video')
    p.add_argument('--output',type=Path,default=Path('rune_output'))
    p.add_argument('--provider',default='CPUExecutionProvider')
    p.add_argument('--policy',choices=('export','repository'),default='export')
    p.add_argument('--topk',type=int,default=128,help='0: all candidates; 128: repository-style preselection')
    p.add_argument('--max-frames',type=int,default=0,help='0: entire video')
    p.add_argument('--check',action='store_true',help='Load model and run one zero-image inference')
    a=p.parse_args();m=RuneModel(a.model,a.provider,a.policy,a.topk)
    if a.check:
        import numpy as np
        d=m.predict(np.zeros((384,640,3),np.uint8));print('Model loaded; input/output schema and execution OK; zero-image detections:',len(d))
        if a.source is None:return
    if a.source is None:p.error('--source is required unless --check is used')
    if not a.source.exists():raise FileNotFoundError(a.source)
    if a.output.exists() and any(a.output.iterdir()):raise FileExistsError('Choose an empty --output directory')
    a.output.mkdir(parents=True,exist_ok=True)
    image_ext={'.jpg','.jpeg','.png','.bmp','.tif','.tiff'}
    if a.source.is_dir() or a.source.suffix.lower() in image_ext:
        paths=sorted(x for x in a.source.iterdir() if x.suffix.lower() in image_ext) if a.source.is_dir() else [a.source]
        if not paths:raise ValueError('No images found')
        for i,path in enumerate(paths):
            image=cv2.imread(str(path))
            if image is None:raise ValueError(f'Cannot decode image: {path}')
            detections=m.predict(image);name=f'{i:05d}_{path.stem}'
            if not cv2.imwrite(str(a.output/(name+'.jpg')),draw(image,detections)):raise RuntimeError('Cannot save output image')
            (a.output/(name+'.json')).write_text(json.dumps({'source':str(path),'width':image.shape[1],'height':image.shape[0],'policy':a.policy,'detections':serializable(detections)},ensure_ascii=False,indent=2),encoding='utf-8')
        print(f'Saved {len(paths)} image results to {a.output}')
    else:
        cap=cv2.VideoCapture(str(a.source));writer=None;count=0
        if not cap.isOpened():raise ValueError('Cannot open source video')
        fps=cap.get(cv2.CAP_PROP_FPS)
        if fps<=0:fps=30.
        try:
            with (a.output/'detections.jsonl').open('w',encoding='utf-8') as log:
                while a.max_frames<=0 or count<a.max_frames:
                    ok,frame=cap.read()
                    if not ok:break
                    if writer is None:
                        h,w=frame.shape[:2];writer=cv2.VideoWriter(str(a.output/'prediction.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
                        if not writer.isOpened():raise RuntimeError('MP4 writer unavailable on this system')
                    detections=m.predict(frame);writer.write(draw(frame,detections));log.write(json.dumps({'frame_index':count,'time_seconds':count/fps,'policy':a.policy,'detections':serializable(detections)})+'\n');count+=1
        finally:
            cap.release()
            if writer is not None:writer.release()
        if count==0:raise ValueError('No video frames decoded')
        print(f'Saved {count} video frames to {a.output}')
if __name__=='__main__':main()
