from PIL import Image,ImageDraw
from pathlib import Path
p=Path('papers/review_2026-10-27/rendered'); files=sorted(p.glob('*.png')); ims=[]
for f in files:
 im=Image.open(f).convert('RGB'); im.thumbnail((280,360)); canvas=Image.new('RGB',(300,400),'white'); canvas.paste(im,((300-im.width)//2,25)); ImageDraw.Draw(canvas).text((8,5),f.stem,fill='black'); ims.append(canvas)
out=Image.new('RGB',(300*len(ims),400),'#ddd')
for i,im in enumerate(ims): out.paste(im,(300*i,0))
out.save(p/'contact.png')
