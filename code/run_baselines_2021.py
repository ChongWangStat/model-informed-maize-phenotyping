"""KAT4IA and SS-CNN, as published, on the 2021 frames (6 camera rows x 3-5 dates). Their code is run per camera sequence
exactly as for 2024; with 3-5 images the change point and plant count are estimated from those images. Their bands
are matched to the 61 positioned plants by horizontal position (recovered root within 45 px). px->cm: the paper's
2021 geometric scale (0.415886 cm/px, zero intercept), the same constant used for our 2021 estimates.
Needs the 2021 images, their plant-pixel masks (python plant_masks.py 2021) and the SS-CNN weights.
Writes the per-image heights of every band to work/baseline_2021_per_image.csv (+ _info.json), scored by aspub_records.py."""
import os; os.environ["TF_CPP_MIN_LOG_LEVEL"]="3"
import numpy as np, pandas as pd, re, datetime as dt, json
from pathlib import Path
from PIL import Image
from load_models import sscnn_model
from kat4ia_height import early_sequence, late_sequence
from sscnn_sep import separate
from paths import WORK, PHOTOS_2021
ss=sscnn_model(); MASK=WORK/"kat4ia_masks_2021"
files=sorted(PHOTOS_2021.glob("C-0*_2021-*.JPG"))
rows=[]; info=[]
for cam in sorted({p.name.split("_")[0] for p in files}):
    fs=sorted([p for p in files if p.name.startswith(cam+"_")]); dates=[pd.Timestamp(p.stem.split("_")[1]) for p in fs]
    masks=[(np.asarray(Image.open(MASK/f"{p.stem}.png").convert("L"))>127).astype(np.float32) for p in fs]
    try:
        e=early_sequence(masks,cr10=0.1,cr11=0.025,cr12=0.075,sep1=10,p=2,cr20=0.2,sep2=50,cr31=0.1,cr32=0.1,cr3=0.025)
    except Exception as ex:
        info.append(dict(cam=cam,n_images=len(fs),error=str(ex)[:80])); print(cam,"early stage failed:",str(ex)[:80],flush=True); continue
    K,use,ci=e["plant_num"],e["use"],e["change_ind"]
    for r,i in enumerate(use):
        for j in range(K): rows.append(dict(cam=cam,date=dates[i],method="KAT4IA",band=j+1,h_px=e["heights"][j,r],col=e["col_pos"][j,r]))
    cut=int(np.median(e["row_cut"][use,0])) if len(use) else int(0.5*masks[0].shape[0]); lateK=0
    for i in range(ci,len(fs)):
        img=np.asarray(Image.open(fs[i]).convert("RGB"),np.float32)/255
        fg=separate(img,masks[i].astype(np.uint8),ss,cut=cut)
        L=late_sequence([fg.astype(np.float32)],K,cr11=0.075,cr12=0.025,p=2,cr20=0.4,sep=30,cr31=0.15,cr32=0.15,cr33=0.025,cr34=0.01)[0]
        if L["n_plant"]==K:
            lateK+=1
            for j in range(K): rows.append(dict(cam=cam,date=dates[i],method="SS-CNN",band=j+1,h_px=L["heights"][j],col=L["col_pos"][j]))
    info.append(dict(cam=cam,n_images=len(fs),K=K,change_ind=ci,usable_early=len(use),late_images=len(fs)-ci,late_with_K=lateK))
    print(info[-1],flush=True)
B=pd.DataFrame(rows); B.to_csv(WORK/"baseline_2021_per_image.csv",index=False); json.dump(info,open(WORK/"baseline_2021_info.json","w"),indent=1)
print(len(B), "per-image band heights")
