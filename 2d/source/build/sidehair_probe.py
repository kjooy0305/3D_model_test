import numpy as np
from PIL import Image
from scipy import ndimage as ndi
M=np.asarray(Image.open('../Crop_and_upscale_character_pose_cf4e5209.png').convert('RGB')).astype(np.float32)
lum=M.mean(2); sat=M.max(2)-M.min(2)
out=Image.fromarray(M.astype(np.uint8)).convert('RGBA')
ov=np.zeros((2720,1530,4),np.uint8)
for n,col in (('B5_side_hair_R',(255,0,0)),('B6_side_hair_L',(0,0,255))):
    a=np.asarray(Image.open('keyed/'+n+'.png').resize((600,600),Image.LANCZOS))[...,3]
    row=a[597]>128
    xs=np.where(row)[0]+462
    print(n,'cut cols',xs.min(),xs.max(),len(xs))
    # passable: light, unsaturated (hair or robe), not dark line
    passable=(lum>150)&(sat<28)
    passable=ndi.binary_opening(passable,iterations=1)
    win=np.zeros_like(passable); win[768:1180, xs.min()-90:xs.max()+90]=True
    seed=np.zeros_like(passable); seed[770:774, xs.min():xs.max()+1]=True
    seed[770:774][:, :]&=True
    cols=np.zeros(1530,bool); cols[xs]=True
    seed[770:774,~cols]=False
    reg=ndi.binary_propagation(seed&passable, mask=passable&win)
    print(' region px',reg.sum())
    ov[reg]=col+(140,)
out.alpha_composite(Image.fromarray(ov))
out.crop((480,700,1040,1200)).resize((1120,1000)).save('qa/src/sidehair_flood.png')
