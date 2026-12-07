"""Nominal-point isolation: change only Fe-hydrolysis law, not feeds, PID or reward.
Numerical roots use the repository's structural probe; independently settle each returned root.
"""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"
import copy
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import least_squares, brentq
from scipy.integrate import solve_ivp
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
from config import make_v2_config
from leach_plant import ZhuyeThreeTankPlant,solve_tank_ph
from run_m6_diagnostics import _solve_m6_point_worker

def run(kind):
    cfg=make_v2_config("M5")
    if kind=="M5_with_M6_hydrolysis_law_only":
        src=make_v2_config("M6").plant
        for k in ("enable_graded_fe_hydrolysis","ksp_fe_ref","fe_hyd_exponent","k_fe_hyd","fe_hyd_softplus_mol"):
            setattr(cfg.plant,k,getattr(src,k))
    pc=cfg.plant
    pt=dict(m_tot=pc.m_tot_nom_th,alpha_calc=pc.alpha_calc_nom,fsup=pc.fsup_nom_m3h,fmix=pc.fmix_nom_m3h,
            alpha_acid=pc.alpha_acid_nom,cf=pc.cf_nom_gl,csup=pc.csup_nom_gl,cmix=pc.cmix_nom_gl,
            fe3_sup=pc.fe3_sup_gl,beta=pc.beta_sol_nom,temp=pc.temp_nom_c,theta_fast=pc.theta_fast_zno,
            mult_fast=1.,mult_slow=1.,f_unmeas=0.,vol_mults=(1.,1.,1.),k_kin_mult=1.,belt_bias=0.)
    r=_solve_m6_point_worker((cfg,pt))
    out=dict(kind=kind,**{k:r[k] for k in ["fa_350","fa_325","fa_300","local_gain_325"]})
    out["acceptable_acid_width_m3h"]=r["fa_300"]-r["fa_350"]
    for label,target in [("350",3.5),("325",3.25),("300",3.)]:
        plant=ZhuyeThreeTankPlant(cfg.plant)
        u=plant.nominal_inputs()
        u.fa1_m3h=pc.alpha_acid_nom*r["fa_"+label]
        u.fa2_m3h=(1-pc.alpha_acid_nom)*r["fa_"+label]
        ss=plant.compute_steady_state(u,horizon_min=1000)
        ph,_=solve_tank_ph(ss[:,4],ss[:,7],ss[:,5],u.temp_c,pc)
        out["legacy_root_pH_after_1000min_at_"+label]=float(ph[2])
    # Solve the fixed-input mass-balance equations directly; no finite settling time in the roots.
    plant=ZhuyeThreeTankPlant(cfg.plant)
    scale=np.array([1,1,1,1,.01,100,1,1.])
    lower=np.zeros(8);lower[4]=-100.
    max_residual=0.
    failed_attempts=[]
    def equilibrium(fa):
        nonlocal max_residual
        u=plant.nominal_inputs()
        u.fa1_m3h=pc.alpha_acid_nom*fa;u.fa2_m3h=(1-pc.alpha_acid_nom)*fa
        initial=plant.compute_steady_state(u,horizon_min=1000)
        q,j=plant._tank_feed_fluxes(u)
        states=[]
        for i in range(3):
            up=sum(q[:i]);up_x=states[i-1] if i else None
            def fun(z):
                return 1000.*plant._single_tank_rhs(z*scale,pc.tank_volumes_m3[i],up,up_x,q[i],j[i],u.temp_c)/scale
            # Adaptive stiff integration supplies a better initial point than the
            # production fixed-step integrator when the changed hydrolysis law
            # has stiff local dynamics.  Algebraic residuals remain the gate.
            integ=solve_ivp(lambda t,z:fun(z)/1000.,(0.,2000.),initial[i]/scale,
                            method="BDF",rtol=1e-9,atol=1e-11)
            assert integ.success,integ.message
            guess=np.maximum(integ.y[:,-1],lower+1e-12)
            fit=least_squares(fun,guess,
                              bounds=(lower,np.full(8,np.inf)),x_scale="jac",
                              ftol=1e-13,xtol=1e-13,gtol=1e-13,max_nfev=2000)
            err=float(np.max(abs(fun(fit.x))))/1000.
            if not(fit.success and err<1e-7):
                bdf=integ.y[:,-1].copy()
                boundary=bdf.copy();boundary[6]=0.
                failed_attempts.append(dict(fa=fa,tank=i+1,scaled_residual=err,
                    optimizer_message=fit.message,BDF_state=(bdf*scale).tolist(),
                    BDF_scaled_rhs=(fun(bdf)/1000.).tolist(),
                    Fe3_zero_boundary_dCFe_dt=float(fun(boundary)[6]/1000.)))
                raise ValueError((kind,fa,i,err,fit.message))
            max_residual=max(max_residual,err)
            states.append(fit.x*scale)
        x=np.array(states)
        ph,_=solve_tank_ph(x[:,4],x[:,7],x[:,5],pc.temp_nom_c,pc)
        return float(ph[2])
    # Preserve the original failed wide-bracket check instead of silently
    # discarding the nonphysical equilibrium outside the target pH band.
    try:equilibrium(max(60.,r["fa_350"]-20.))
    except ValueError:pass
    try:
        for label,target in [("350",3.5),("325",3.25),("300",3.)]:
            fa=brentq(lambda f: equilibrium(f)-target,max(60.,r["fa_350"]-5.),min(230.,r["fa_300"]+5.),xtol=1e-6)
            ph=equilibrium(fa)
            assert abs(ph-target)<1e-5
            out["equilibrium_fa_"+label]=fa
            out["equilibrium_pH_"+label]=ph
        out["equilibrium_width_m3h"]=out["equilibrium_fa_300"]-out["equilibrium_fa_350"]
        out["target_root_status"]="certified_by_stationary_residual"
    except (ValueError,AssertionError) as exc:
        out["target_root_status"]="not_certified: "+str(exc)
    out["max_scaled_stationary_residual"]=max_residual
    out["failed_attempts"]=json.dumps(failed_attempts)
    return out

if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(run,["M5","M5_with_M6_hydrolysis_law_only"]))
    with (HERE/"buffer_probe.csv").open("w",newline="",encoding="utf8") as f:
        keys=list(dict.fromkeys(k for row in rows for k in row))
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    (HERE/"buffer_probe.json").write_text(json.dumps(rows,indent=2),encoding="utf8")
    for r in rows: print(r)
