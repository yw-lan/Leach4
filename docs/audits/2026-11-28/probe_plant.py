"""Read-only audit: nominal plant response, reset reproducibility, sensor dead time."""
from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from config import make_v2_config
from leach_plant import ZhuyeThreeTankPlant
from multi_rate_env import MultiRateLeachEnv


def main():
    cfg = make_v2_config("M5")
    plant = ZhuyeThreeTankPlant(cfg.plant)
    reference = plant.reset()["pH3_true"]
    inp = plant.nominal_inputs()
    inp.fa1_m3h += 7.5
    inp.fa2_m3h += 2.5
    responses = np.array([plant.step_one_minute(inp)["pH3_true"] - reference for _ in range(200)])

    reused = MultiRateLeachEnv(cfg)
    reused.reset(seed=202)
    w_reuse = reused.reset(seed=137)[0]["window"]
    fresh = MultiRateLeachEnv(cfg)
    w_fresh = fresh.reset(seed=137)[0]["window"]
    reset_delta = float(np.max(np.abs(w_fresh[:, 0] - w_reuse[:, 0])))

    # Counterfactual with the same seed, different current setpoints. Reuse neither env.
    low, high = MultiRateLeachEnv(cfg), MultiRateLeachEnv(cfg)
    lo_o, lo_i = low.reset(seed=137)
    hi_o, hi_i = high.reset(seed=137)
    assert np.array_equal(lo_o["window"], hi_o["window"])
    assert lo_i["fa_cmd0"] == hi_i["fa_cmd0"]
    lo_result, hi_result = low.step(90.), high.step(200.)
    def measured(result):
        return np.array([o["history"][-1, 0] for o in result[-1]["obs_1min_seq"]])
    print(json.dumps({
        "nominal_pH3": reference,
        "step_delta_pH3_by_minute": {t: float(responses[t-1]) for t in (5, 20, 60, 100, 200)},
        "minute_reaching_63pct_of_200min_response": int(np.flatnonzero(abs(responses) >= .632 * abs(responses[-1]))[0] + 1),
        "reused_vs_fresh_handover_max_abs_pH3_meas": reset_delta,
        "paired_first_step_pH3_meas_max_abs_diff": float(np.max(abs(measured(lo_result)-measured(hi_result)))),
        "paired_first_step_true_pH3_max_abs_diff": max(abs(x["pH3_true"]-y["pH3_true"]) for x,y in zip(low.get_diagnostics(), high.get_diagnostics())),
        "paired_first_step_rewards_at_90_and_200": [lo_result[1], hi_result[1]],
    }, indent=2))


if __name__ == "__main__":
    main()
