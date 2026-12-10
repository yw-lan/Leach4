"""Score fixed 8k actors on the other 30 logged campaigns; never cross resets for deltas."""
from pathlib import Path
import sys,json,os,csv
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
sys.path.insert(0,str(ROOT))
from corl_algorithms.numpy_inference import NumpyOfflinePolicy

def main():
    with np.load(next((ROOT/"datasets").rglob("*60ep.npz"))) as f:
        mask=~np.isin(f["collect_seed"],json.loads((HERE.parent/"protocol.json").read_text())["train_campaigns"])
        obs=f["observations"][mask]; a=f["actions"][mask]*[77.5,52.5]+[97.5,52.5]
        keep=f["step_in_episode"][mask]!=0
    assert len(a)==43200 and keep.sum()==43170
    prev=np.roll(a,1,axis=0)[keep]; actual=a[keep]; obs=obs[keep]
    diff=actual-prev
    axis=np.argmax(abs(diff),axis=1); ix=np.arange(len(actual)); delta=diff[ix,axis]
    event=abs(delta)>=5
    small=np.all(np.abs(diff)<.8,axis=1)
    print("eligible, near-holds, large moves, largest-valve median move", len(ix),sum(small),
          sum(event),np.median(abs(delta[event])))
    out=[]
    def record(k,s,pred):
        err=abs(pred-actual)
        along=(pred-prev)[ix,axis]*np.sign(delta)
        out.append(dict(method=k,seed=s,n=len(ix),n_both_changes_lt_0p8=int(small.sum()),
                  n_any_change_ge_5=int(event.sum()),mae1=err[:,0].mean(),mae2=err[:,1].mean(),
                  median_logged_large_move=np.median(abs(delta[event])),
                  median_predicted_along_large_move=np.median(along[event]),
                  sign_match_large_move=(along[event]>0).mean(),
                  mae_dominant_valve_when_large=err[ix,axis][event].mean(),
                  r2_absolute_fa1=1-np.sum(err[:,0]**2)/np.sum((actual[:,0]-actual[:,0].mean())**2),
                  r2_absolute_fa2=1-np.sum(err[:,1]**2)/np.sum((actual[:,1]-actual[:,1].mean())**2)))
    record("copy_previous_command",-1,prev)
    record("copy_last_measured_flow",-1,obs[:,-7:-5])
    for k in ("BC","IQL"):
        for s in range(3):
            policy=NumpyOfflinePolicy.load_npz(HERE.parent/"actors"/f"{k}_{s}_8000.npz")
            pred=np.vstack([policy.act_batch(v) for v in np.array_split(obs,22)])
            record(k,s,pred*[77.5,52.5]+[97.5,52.5])
    with (HERE/"action_errors.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,list(out[0]));w.writeheader();w.writerows(out)
    for k in dict.fromkeys(r["method"] for r in out):
        print(k, {c:round(np.mean([r[c] for r in out if r["method"]==k]),3) for c in
              ["mae1","mae2","median_predicted_along_large_move","sign_match_large_move","r2_absolute_fa1","r2_absolute_fa2"]})
if __name__=="__main__":
    main()
