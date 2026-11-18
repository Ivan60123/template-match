"""Contract and postprocessing checks; no model/runtime needed."""
import numpy as np
from rune_model import preprocess,decode

def main():
    image=np.zeros((10,20,3),np.uint8);image[:]=[10,20,30];x=preprocess(image)
    assert x.shape==(1,384,640,3) and x.dtype==np.float32 and x.flags.c_contiguous
    assert np.array_equal(x[0,0,0],[10,20,30]),'Unexpected normalization or color conversion'
    raw=np.zeros((3,13),np.float32)
    raw[0]=[0,0,10,0,10,10,0,10,.9,.1,.2,.8,.1]
    raw[1]=[0,0,10,0,10,10,0,10,.8,.1,.2,.7,.1] # duplicate
    raw[2]=[100,100,110,100,110,110,100,110,.1,.95,.8,.1,.1]
    d=decode(raw,(1920,768));assert len(d)==2
    assert d[0]['class_id']==3 and d[1]['class_id']==1
    assert np.allclose(d[1]['keypoints'][2],[30,20]),'Independent x/y scaling failed'
    row=np.array([[0,0,10,0,10,10,0,10,.4,.1,.8,.1,.1]],np.float32)
    assert not decode(row,(640,384),policy='export')
    assert len(decode(row,(640,384),policy='repository'))==1
    raw[0,0]=np.nan;assert len(decode(raw,(640,384)))==2
    print('Preprocess / channel mapping / coordinate scaling / duplicate suppression / threshold policies OK')
if __name__=='__main__':main()
