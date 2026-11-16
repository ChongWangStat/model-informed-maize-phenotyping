"""Reproduce R2 reviewer-related comparisons using released numeric observations.

Run from any directory: python code/reviewer_r2_numeric_checks.py
Requires pandas and numpy only. No field photographs are read.
Outputs in results/reviewer_r2_numeric_checks/; never overwrites original paper data.

This verifies existing (not newly estimated) results. It does NOT reproduce
SAM reprompting, image-dependent threshold/segmentation changes, the full
daily-frequency experiment, or benchmark wall-clock runtime.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
OUT = ROOT / 'results' / 'reviewer_r2_numeric_checks'
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20260930
BOOT_N = 4000

def summ(y, h):
    e = np.asarray(h, float)-np.asarray(y, float)
    e = e[np.isfinite(e)]
    return {'n':len(e),'bias':float(np.mean(e)),'rmse':float(np.sqrt(np.mean(e**2))),'mae':float(np.mean(abs(e)))}

def summary_rec(path):
    D=pd.read_csv(path)
    return summ(D.manual,D.L_h_cm)

checks={}
# Reviewer 1 Major 3: retrospective 2021-only configuration choice.
ref21=summary_rec(DATA/'ours_final_2021.csv')
ref24=summary_rec(DATA/'ours_final_2024.csv')
F21=pd.read_csv(DATA/'ours_final_2021.csv')
F24=pd.read_csv(DATA/'ours_final_2024.csv')
flat21=summ(F21.manual,F21.P_h_cm)
flat24=summ(F24.manual,F24.P_h_cm)
V=[]
for f in sorted((DATA/'variants').glob('*_2021.csv')):
    tag=f.stem[:-5]
    A=pd.read_csv(f)
    B=pd.read_csv(DATA/'variants'/f'{tag}_2024.csv')
    a=summ(A.manual,A.L_h_cm);b=summ(B.manual,B.L_h_cm)
    V.append({'model':tag,'rmse_2021':a['rmse'],'bias_2021':a['bias'],
              'rmse_2024':b['rmse'],'bias_2024':b['bias'],
              'passes_2021_rmse':bool(a['rmse']<=flat21['rmse']),
              'passes_both_rmse':bool(a['rmse']<=flat21['rmse'] and b['rmse']<=flat24['rmse']),
              'mean_abs_bias':(abs(a['bias'])+abs(b['bias']))/2})
V=pd.DataFrame(V);V.to_csv(OUT/'variant_selection_2021_to_2024.csv',index=False)
A=V[V.passes_2021_rmse].sort_values(['bias_2021','model'],key=lambda s: s.abs() if s.name=='bias_2021' else s)
ch=A.iloc[0].to_dict()
B=V[V.passes_both_rmse].sort_values(['mean_abs_bias','model']).iloc[0].to_dict()
checks['season_split']={'candidates':len(V),'pass_2021_rmse':len(A),'pass_both_rmse':int(V.passes_both_rmse.sum()),
 'chosen_2021_only':ch['model'],'chosen_2021_only_metrics':{k:ch[k] for k in ('bias_2021','rmse_2021','bias_2024','rmse_2024')},
 'chosen_both_seasons':B['model'],'original_pooled_model':ref24}

# Reviewer 1 minor 5: keep all dates and views of each physical plant in one cluster.
G=pd.read_csv(DATA/'validation_stakes_2024.csv')[['uid','date','plant']].rename(columns={'uid':'plant_view','plant':'physical_plant'})
O24=pd.read_csv(DATA/'paper_records_2024.csv').rename(columns={'plant':'plant_view'})
D24=O24.merge(G,on=['plant_view','date'],how='left',validate='one_to_one')
if D24.physical_plant.isna().any(): raise ValueError('Missing physical-plant mapping')
D21=pd.read_csv(DATA/'paper_records_2021.csv')

def physical_boot(D,group):
    D=D.dropna(subset=['L','S','manual'])
    D=D.assign(eL2=(D.L-D.manual)**2,eS2=(D.S-D.manual)**2)
    agg=D.groupby(group).agg(n=('eL2','size'),lsq=('eL2','sum'),ssq=('eS2','sum'))
    a=agg[['n','lsq','ssq']].to_numpy(float)
    rng=np.random.default_rng(SEED)
    ix=rng.integers(0,len(a),size=(BOOT_N,len(a)))
    sub=a[ix].sum(axis=1)
    bs=np.sqrt(sub[:,1]/sub[:,0])-np.sqrt(sub[:,2]/sub[:,0])
    v=np.sqrt(D.eL2.mean())-np.sqrt(D.eS2.mean())
    return {'records':len(D),'physical_plants':len(a),'rmse_difference':float(v),'ci90':[float(x) for x in np.quantile(bs,[.05,.95])], 'resamples':BOOT_N}
checks['physical_plant_bootstrap']={'2024':physical_boot(D24,'physical_plant'),'2021':physical_boot(D21,'plant')}

# Reviewer 2 C3 and Reviewer 1 M2: compare source-data ablation variants
ablation={}
for tag,title in [('v9_hid_glin_box','longitudinal image-only box prompt'),('v9_hid_glin','longitudinal prediction-only prompt'),('v9_hid_glin_both','longitudinal pooled prompt')]:
    ablation[title]={str(y):summary_rec(DATA/'variants'/f'{tag}_{y}.csv') for y in [2021,2024]}
checks['archived_ablation_variants']=ablation

# Reviewer 1 M2 / Reviewer 2 C3: detector-only TTA-box-top readout,
# derived directly from the archived 36-pass pose proposals, not photographs.
from final_filter_v5 import Data2024, Data2021, to_frame
from picture_alone import detect_plants
checks['tta_tallest_box_top']={}
for year in [2021, 2024]:
    D=Data2024() if year == 2024 else Data2021()
    measured=[]
    for (cam,dt),group in D.rec.groupby(['cam','date']):
        proposals=D.proposals(cam,dt)
        plants=detect_plants(proposals,773)
        cols=np.array([np.average(x[:,0],weights=x[:,3]) for x in plants])
        for record in group.itertuples():
            if len(cols)==0: continue
            idx=int(np.argmin(abs(cols-record.x_root)))
            if abs(cols[idx]-record.x_root)>45: continue
            det=plants[idx]
            top_cm=(np.average(det[:,1],weights=det[:,3])-np.min(det[:,2]))*D.scale
            measured.append((record.manual,top_cm))
    measured=np.array(measured,dtype=float)
    checks['tta_tallest_box_top'][str(year)]=summ(measured[:,0],measured[:,1])

# R1 Major 2 / R2 C3: longitudinal filter with all SAM candidate measurements omitted.
# This is an exact archived-input removal of the segmentation channel; it does
# not claim to reproduce the pixel-classifier removal, which needs re-masking.
from final_filter_v9 import run as particle_run
from run_final import FINAL
from run_replay import load as load_replay
checks['box_only_longitudinal']={}
for year in [2021,2024]:
    D=Data2024() if year == 2024 else Data2021()
    r=load_replay(year)
    r['sam']={k:[] for k in r['sam']}
    records=particle_run(D,g0=(4/D.scale,2/D.scale),replay=r,verbose=False,**FINAL)
    tab=to_frame({k:{kk:vv for kk,vv in v.items() if kk != 'track'} for k,v in records.items()},D,'L_')
    checks['box_only_longitudinal'][str(year)]=summ(tab.manual,tab.L_h_cm)

# Verify rounding in the revised Table 2 for independent archived-input checks.
expected={'tta_tallest_box_top':{'2024':(-9.6,18.3),'2021':(+0.1,12.4)},
          'box_only_longitudinal':{'2024':(-17.7,22.3),'2021':(-2.9,14.5)}}
for analysis,seasons in expected.items():
    for year,(bias,rmse) in seasons.items():
        observed=checks[analysis][year]
        for value,printed in [('bias',bias),('rmse',rmse)]:
            if not np.isclose(observed[value],printed,atol=.051):
                raise AssertionError(f'{analysis} {year}: {value} {observed[value]:.3f} != printed {printed:.1f}')

# Main interval coverage / widths from archived posterior + reference layer.
checks['measurement_intervals']={}
for y in [2021,2024]:
    F=pd.read_csv(DATA/f'ours_reference_{y}.csv')
    info={}
    for name,low,high in [('image_tip','L_q05_cm','L_q95_cm'),('manual_reference','L_r05_cm','L_r95_cm')]:
        info[name]={'coverage_90':float(np.mean((F[low]<=F.manual)&(F.manual<=F[high]))),
                    'width_90_cm':float((F[high]-F[low]).mean())}
    checks['measurement_intervals'][str(y)]=info

# R1 Major 4 / R2 C4: daily pair variance is in the released overlap table;
# the per-record DAILY image model outputs are not in the original archive.
W=pd.read_csv(DATA/'cross_view_2024.csv'); W['d']=W.L1-W.L2
checks['cross_view_overlap']={'physical_plants':W.plant.nunique(),'paired_dates':len(W),
 'mean_difference_cm':float(W.d.mean()),'sd_difference_cm':float(W.d.std())}
# R2 C4: precision of the seven-plant measurement layer, including grouped bootstrap.
W['posterior2']=(W.s1**2+W.s2**2)/2

def measurement_layer(data, key='plant'):
    groups=data.groupby(key).d
    ni=groups.size();means=groups.mean()
    n=len(data);k=len(ni)
    msw=((data.d-data[key].map(means))**2).sum()/(n-k)
    msb=(ni*(means-data.d.mean())**2).sum()/(k-1)
    n0=(n-(ni**2).sum()/n)/(k-1)
    b=np.sqrt(max(0,(msb-msw)/n0/2))
    u=np.sqrt(max(0,msw/2-data.posterior2.mean()))
    return float(np.hypot(b,u)),float(b),float(u)

full,b,u=measurement_layer(W)
loo={str(plant):measurement_layer(W[W.plant!=plant])[0] for plant in W.plant.unique()}
wg=[group.copy() for _,group in W.groupby('plant')]
rng=np.random.default_rng(SEED)
bss=[]
for z in range(BOOT_N):
    selected=[]
    for j,i in enumerate(rng.integers(0,len(wg),len(wg))):
        g=wg[i].copy();g['bootstrap_group']=j;selected.append(g)
    sampled=pd.concat(selected,ignore_index=True)
    bss.append(measurement_layer(sampled,'bootstrap_group')[0])
checks['measurement_layer_precision']={'total_sd_cm':full,'persistent_sd_cm':b,'per_date_sd_cm':u,
   'leave_one_plant_out_range_cm':[float(min(loo.values())),float(max(loo.values()))],
   'bootstrap_90_ci_cm':[float(x) for x in np.quantile(bss,[.05,.95])],
   'bootstrap_seed':SEED,'bootstrap_resamples':BOOT_N}

D=pd.read_csv(DATA/'overlap_daily_2024.csv')
checks['daily_overlap_archive']={'physical_plants':D.plant.nunique(),'paired_dates':len(D),
 'has_daily_manual_height_preds':False,'scope':'archived paired-camera differences only'}

# Exact source limitations, so the report cannot be mistaken for full regeneration.
checks['requires_images_for_full_rerun']=[
 'Table 2: without plant-pixel classifier, re-segmentation of photographs',
 'Supplement S3: SAM re-prompting for changed priors, confidence threshold or noise',
 'Supplement S4: re-prompted masks following deliberately erroneous early masks (cached-replay approximation possible)',
 'Supplement S5: every-2nd/every-3rd/daily-frame image runs (daily image replay inputs not archived)',
 'runtime: full image input through YOLO, pixel classifier and SAM on specified hardware'
]
(OUT/'checks.json').write_text(json.dumps(checks,indent=2,default=lambda a:bool(a) if isinstance(a,np.bool_) else float(a)))
print('R2 NUMERIC CHECKS (archived data only)')
for k,v in checks.items():
 if k not in ('archived_ablation_variants','requires_images_for_full_rerun'):
  print(k,json.dumps(v,default=str))
print('Written:',OUT)
