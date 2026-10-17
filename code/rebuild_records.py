"""Rebuild the 2024 manual<->image plant assignment (data/validation_stakes_2024.csv) from the numbered stakes visible in the
images. Every tagged plant carries a white stake with its row number (the plant number of the manual sheet); the stakes read
left-to-right increasing in every camera, and the two cameras of a row overlap by 3-4 plants. Stake columns (px) = number:
  C-M-0006-L  152=2 245=3 337=4 432=5 523=6 620=7 703=8          (49 = 1 at the frame edge, excluded)
  C-M-0006-R  109=5 194=6 286=7 372=8 461=9 552=10 632=11        (25 = 4 at the edge, excluded; 632 is the runt, sheet 25 cm on 5 Jul)
  C-M-0013-L  125=1 212=2 311=3 407=4 504=5 587=6 697=7          (763 = 8 at the edge, excluded)
  C-M-0013-R  141=5 220=6 319=7 415=8 501=9 605=10 714=11        (42 = 4 at the edge, excluded)
  C-W-0010-L  265=1 352=2 442=3 535=4 630=5 726=6
  C-W-0015-R  124=4 209=5 317=6 399=7 493=8 602=9 694=10         (31 = 3 and 763 = 11 at the edges, excluded; 399 is the runt, sheet 15 cm)
Reads data/manual_height_2024.csv (every manual height of the four rows) and the image of each camera and date
(data/proposals_2024.csv). Writes results/validation_stakes_2024.csv and compares it with data/ (whose extra column P_h_cm,
the flat-prior ablation, is added by picture_alone.py).   Usage: python rebuild_records.py"""
import numpy as np, pandas as pd
from paths import DATA, out
man = pd.read_csv(DATA/"manual_height_2024.csv", parse_dates=["date"])
img = pd.read_csv(DATA/"proposals_2024.csv", parse_dates=["date"]).groupby(["camera", "date"]).image.first()
STAKES = {
    "C-M-0006-L.21-M1744-4": ("M-0006", {152: 2, 245: 3, 337: 4, 432: 5, 523: 6, 620: 7, 703: 8}),
    "C-M-0006-R.21-M1744-4": ("M-0006", {109: 5, 194: 6, 286: 7, 372: 8, 461: 9, 552: 10, 632: 11}),
    "C-M-0013-L.23-M1619-4_M1619-8": ("M-0013", {125: 1, 212: 2, 311: 3, 407: 4, 504: 5, 587: 6, 697: 7}),
    "C-M-0013-R.23-M1619-4_M1619-8": ("M-0013", {141: 5, 220: 6, 319: 7, 415: 8, 501: 9, 605: 10, 714: 11}),
    "C-W-0010-L.21-M1745-1": ("W-0010", {265: 1, 352: 2, 442: 3, 535: 4, 630: 5, 726: 6}),
    "C-W-0015-R.23-M1619-5_M1619-8": ("W-0015", {124: 4, 209: 5, 317: 6, 399: 7, 493: 8, 602: 9, 694: 10}),
}
rows = []
for cam, (rowid, m) in STAKES.items():
    imgs = img.loc[cam]
    mp = man[man.row == rowid].pivot_table(index="plant_number", columns="date", values="manual")
    for col, gidx in m.items():
        for t, im in imgs.items():
            if gidx in mp.index and t in mp.columns and np.isfinite(mp.loc[gidx, t]):
                rows.append(dict(plant=f"{rowid}-p{gidx:02d}", cam=cam, date=t, x_col=float(col), manual=float(mp.loc[gidx, t]), image=im, global_id=gidx, view=cam[9]))
R = pd.DataFrame(rows).sort_values(["cam", "global_id", "date"]).reset_index(drop=True)
R["uid"] = R.cam.str[:10]+"_"+R.plant.str[-3:]                 # one identity per camera view
R.to_csv(out("validation_stakes_2024.csv"), index=False)
print("records", len(R), "| plant-views", R.uid.nunique(), "| distinct plants", R.plant.nunique(), "| per camera:", R.groupby("cam").size().to_dict())
ref = pd.read_csv(DATA/"validation_stakes_2024.csv", parse_dates=["date"]).drop(columns="P_h_cm")
print("identical to data/validation_stakes_2024.csv:", ref.reset_index(drop=True).equals(R[ref.columns].reset_index(drop=True)))
