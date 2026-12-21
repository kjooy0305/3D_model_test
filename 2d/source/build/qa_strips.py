# qa/seq 의 연속 촬영을 한 장짜리 띠로 붙인다
import glob, os
from PIL import Image, ImageDraw
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'qa')
def strip(name, box, labels=None, scale=1.0, cols=None):
    fs = sorted(glob.glob(os.path.join(R, 'seq', name + '_*.png')), key=lambda f: int(os.path.basename(f).split('_')[-1].split('.')[0]))
    if not fs: return
    ims = [Image.open(f).convert('RGB').crop(box) for f in fs]
    w, h = int(ims[0].width * scale), int(ims[0].height * scale)
    cols = cols or len(ims); rows = (len(ims) + cols - 1) // cols
    s = Image.new('RGB', (w * cols, h * rows), 'white')
    for i, im in enumerate(ims):
        im = im.resize((w, h), Image.LANCZOS)
        if labels: ImageDraw.Draw(im).text((4, 4), str(labels[i]), fill=(255, 0, 0))
        s.paste(im, ((i % cols) * w, (i // cols) * h))
    s.save(os.path.join(R, f'30_seq_{name}.png')); print(name, s.size)
strip('blink', (150, 250, 672, 520), [1, 0.8, 0.6, 0.45, 0.32, 0.24, 0.16, 0.08, 0], 0.9, cols=3)
strip('mouth', (280, 330, 540, 520), [0, 0.1, 0.16, 0.3, 0.6, 1], 1.0)
strip('yaw', (160, 20, 680, 520), [-30, -20, -10, 0, 10, 20, 30], 0.5)
strip('roll', (120, 0, 720, 560), [-20, -10, 0, 10, 20], 0.55)
strip('pitch', (160, 20, 680, 520), [-30, -15, 0, 15, 30], 0.6)
strip('idle', (150, 120, 672, 560), list(range(16)), 0.5, cols=8)
