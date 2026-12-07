"""Describe enabled disturbances and time scales; no policy training or original-output writes."""
from pathlib import Path
import sys
import copy
import csv
import math
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from config import make_v2_config
from disturbances import ExogenousRegimeGenerator
from leach_plant import ZhuyeThreeTankPlant, M_FE

def main():
    names = ['cf_true_gl','csup_true_gl','cmix_true_gl','beta_sol_true','temp_true_c',
             'theta_fast_true','mult_slow_true','mult_fast_true','f_unmeas_true_m3h']
    rows=[]
    for scen in ['S1_stationary_grade','S2_acid_tank_switch','S3_multi_ou_drift','S4_compound_stress']:
        chunks=[]
        for seed in [2001,2002,2003]:
            cfg=make_v2_config('M5'); cfg.disturbance.scenario=scen
            # Match plant env's exogenous seed stream; no ODE needed because exogenous generator is action-independent.
            rng=np.random.default_rng(np.random.SeedSequence(seed).spawn(4)[1])
            gen=ExogenousRegimeGenerator(cfg.plant,cfg.disturbance)
            gen.reset(rng)
            for _ in range(100): gen.step(rng)
            samples=[gen.step(rng) for _ in range(2880)]
            chunks.append(np.array([[getattr(s,k) for k in names] for s in samples]))
        all_x=np.concatenate(chunks)
        for i,name in enumerate(names):
            d5=np.concatenate([x[5:,i]-x[:-5,i] for x in chunks])
            std=float(np.std(all_x[:,i]))
            acf=None if std<1e-12 else float(np.corrcoef(np.concatenate([x[100:,i] for x in chunks]),np.concatenate([x[:-100,i] for x in chunks]))[0,1])
            rows.append(dict(scenario=scen,source=name,min=all_x[:,i].min(),max=all_x[:,i].max(),std=std,
                             mean_abs_change_5min=float(np.abs(d5).mean()),lag100_corr=acf))
    with (HERE/'difficulty_source_stats.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    cfg=make_v2_config('M5'); plant=ZhuyeThreeTankPlant(cfg.plant); snap=plant.reset()
    fe=snap['c_fe3_3_gl']; onset=math.log10(cfg.plant.ksp_fe_ref/(fe/M_FE))/3
    q1=cfg.plant.fa_nom_m3h*.75+cfg.plant.fsup_nom_m3h+cfg.plant.fmix_nom_m3h
    q2=q1+cfg.plant.fa_nom_m3h*.25
    print('M5 nominal pH/Fe/FeOH3',snap['pH3_true'],fe,snap['s_feoh3_3'])
    print('positive-hydrolysis onset at fixed nominal Fe/T',onset)
    print('nominal residence min',[300/q1*60,300/q2*60,300/q2*60])
    print('gamma half-life / horizon min',5*math.log(.5)/math.log(.97),5/(1-.97))
    print('new M6 toggles in M5',cfg.plant.enable_graded_fe_hydrolysis,cfg.disturbance.enable_v2_fe_sup_coupling)
    for r in rows:
        if r['source'] in ['cf_true_gl','beta_sol_true','mult_slow_true','f_unmeas_true_m3h']:
            print(r)

if __name__=='__main__': main()
