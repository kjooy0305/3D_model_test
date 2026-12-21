import numpy as np
from PIL import Image, ImageDraw
K='keyed/'
A=['A1_back_hair','A2_body','A3_robe_front','A4_robe_back','A5_arm_R','A6_arm_L','A7_bag']
B=['B1_face_base','B2_brows','B3_nose_mouth','B4_bangs','B5_side_hair_R','B6_side_hair_L','B7_ribbon']
def sheet(names,size,out,cols):
    W,H=size
    rows=(len(names)+cols-1)//cols
    s=Image.new('RGB',(W*cols,H*rows),(255,0,255))
    for i,n in enumerate(names):
        im=Image.open(K+n+'.png'); a=np.asarray(im)[...,3]
        ys,xs=np.where(a>8); print(n,im.size,'bbox',xs.min(),ys.min(),xs.max(),ys.max(),'semi',int(((a>8)&(a<247)).sum()))
        t=im.resize((W,H),Image.LANCZOS); bg=Image.new('RGBA',(W,H),(255,0,255,255)); bg.alpha_composite(t)
        ImageDraw.Draw(bg).text((5,5),n,fill=(0,255,255,255))
        s.paste(bg.convert('RGB'),((i%cols)*W,(i//cols)*H))
    s.save(out)
sheet(A,(400,711),'qa/src/contact_A.png',4)
sheet(B,(500,500),'qa/src/contact_B.png',4)
