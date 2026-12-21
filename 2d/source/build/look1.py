import numpy as np
from PIL import Image
M=Image.open('../Crop_and_upscale_character_pose_cf4e5209.png').convert('RGB')
def headlayer(n):
    c=Image.new('RGBA',(1530,2720),(0,0,0,0)); c.alpha_composite(Image.open('keyed/'+n+'.png').resize((600,600),Image.LANCZOS),(462,170)); return c
def on(im,bg=(255,0,255)):
    b=Image.new('RGBA',im.size,bg+(255,)); b.alpha_composite(im); return b.convert('RGB')
box=(562,80,962,280)
tiles=[M.crop(box), on(Image.open('keyed/A1_back_hair.png')).crop(box), on(headlayer('B4_bangs')).crop(box), on(headlayer('B5_side_hair_R')).crop(box)]
s=Image.new('RGB',(800*2,400*2))
for i,t in enumerate(tiles): s.paste(t.resize((800,400),Image.LANCZOS),((i%2)*800,(i//2)*400))
s.save('qa/src/crown.png')
# eye region master 3x
M.crop((600,400,930,560)).resize((1320,640),Image.LANCZOS).save('qa/src/eyes_master.png')
