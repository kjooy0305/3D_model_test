# 초록 배경 제거 + 이름 정리 + 원본과 겹쳐 보기
import numpy as np, os
from PIL import Image
from scipy import ndimage as ndi
SRC=os.path.expanduser('~/work/3D모델용/레이어/')
MAP={'A1_back_hair':'755dfd16','A2_body':'46dff241','A3_robe_front':'d16093ac','A4_robe_back':'74e8818d',
 'A5_arm_R':'b5d02b06','A6_arm_L':'1f007347','A7_bag':'b918ffb2','B1_face_base':'fcc591a3','B2_brows':'a5abba51',
 'B3_nose_mouth':'68ff01b6','B4_bangs':'5cf38de9','B5_side_hair_R':'48fe80fd','B6_side_hair_L':'92d5bd74','B7_ribbon':'81df4dc9'}
def key(name,h):
    f=[x for x in os.listdir(SRC) if h in x][0]
    a=np.asarray(Image.open(SRC+f).convert('RGB')).astype(np.float32)/255
    r,g,b=a[...,0],a[...,1],a[...,2]
    d=g-np.maximum(r,b)                      # 초록이 얼마나 튀는가
    alpha=1-np.clip((d-0.10)/(0.45-0.10),0,1)
    H,W=alpha.shape
    # 오른쪽 아래 생성기 표식(별) 지우기
    wm=np.zeros_like(alpha,bool); wm[int(H*0.80):int(H*0.96),int(W*0.78):int(W*0.94)]=True
    alpha[wm & (alpha<0.999) | wm & (g>0.6)&(d>0.02)]=0
    # 작은 부스러기 제거
    lab,n=ndi.label(alpha>0.5)
    if n:
        sz=ndi.sum(np.ones_like(lab),lab,range(1,n+1)); keep=np.isin(lab,1+np.where(sz>=(12 if name in('B2_brows','B3_nose_mouth') else 60))[0])
        alpha*=ndi.binary_dilation(keep,iterations=3)
    g2=np.where(alpha<0.999,np.minimum(g,np.maximum(r,b)),g)   # 가장자리 초록 번짐 빼기
    out=np.dstack([r,g2,b,alpha]); im=Image.fromarray((out*255+0.5).astype(np.uint8),'RGBA')
    im.save(f'keyed/{name}.png'); ys,xs=np.where(alpha>0.5)
    print(name,im.size,'bbox',xs.min(),ys.min(),xs.max(),ys.max(),'px',len(xs)); return im
L={k:key(k,v) for k,v in MAP.items()}
# 겹쳐 보기 (전신 1530x2720 기준, 머리 조각은 (462,170)-(1062,770)에 놓는다)
def place(n):
    im=L[n]
    if n[0]=='B':
        c=Image.new('RGBA',(1530,2720),(0,0,0,0)); c.alpha_composite(im.resize((600,600),Image.LANCZOS),(462,170)); return c
    return im
order=['A4_robe_back','A1_back_hair','A2_body','A3_robe_front','A7_bag','A5_arm_R','A6_arm_L','B1_face_base','B3_nose_mouth','B2_brows','B5_side_hair_R','B6_side_hair_L','B4_bangs','B7_ribbon']
comp=Image.new('RGBA',(1530,2720),(255,255,255,255))
for n in order: comp.alpha_composite(place(n))
ref=Image.open(os.path.expanduser('~/work/3D모델용/Crop_and_upscale_character_pose_cf4e5209.png')).convert('RGB')
sheet=Image.new('RGB',(3060,2720),'white'); sheet.paste(ref,(0,0)); sheet.paste(comp.convert('RGB'),(1530,0)); sheet.save('compare.png')
sheet.resize((1530,1360)).save('compare_small.png')
sheet.crop((1530+362,70,1530+1162,870)).save('compare_head.png'); ref.crop((362,70,1162,870)).save('ref_head.png')
