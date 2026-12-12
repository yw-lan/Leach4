"""Recreate seed-0 IQL gradients in memory, verify them against saved artifacts, never replace policies."""
from review_common import OUT, ROOT, dump_json, np, read_pair
import json


def main():
    import torch
    from bc_features import get_v22_nominal_ff_coeffs
    from multi_rate_env import action_to_fa2d_cmd
    from offline_rl_trainers import DeltaReplayBuffer, IQLDeltaTrainer
    from offline_rl_policy_np import DELTA_RL_MAX_M3H, DeltaRLNumpyPolicy
    from run_v25_stage1_fastcheck import _compute_dual_region_critic_gradients
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stage = ROOT / "results" / "stage1_fastcheck"
    ds, dg = read_pair(1)
    meta = json.loads((stage / "train_meta_rho10_raw160.json").read_text(encoding="utf-8"))
    assert meta["seed"] == 0 and meta["steps"] == 40000
    gm, ks, km = get_v22_nominal_ff_coeffs()
    buf = DeltaReplayBuffer(ds["observations"], ds["next_observations"], ds["actions"],
                            ds["rewards"], ds["terminals"], feature_mode="raw160_delta",
                            gamma_m=gm, k_sup=ks, k_mix=km, delta_max_m3h=DELTA_RL_MAX_M3H, device=device)
    trainer = IQLDeltaTrainer(seeds=[0], buffer=buf, max_steps=40000)
    gen = torch.Generator(device=device).manual_seed(202625)
    total = action_to_fa2d_cmd(ds["actions"]).sum(axis=1)
    checks = []
    for step in range(1, 40001):
        trainer.update_cosine_lr(step)
        trainer.train_step(buf.sample(256, [gen]), compute_metrics=False)
        if step in meta["checkpoints"]:
            pol = trainer.export_numpy_policy(seed_idx=0)
            ref = DeltaRLNumpyPolicy.load_npz(stage / "checkpoints" / "rho10_raw160" / f"IQL_s0_step{step}.npz")
            assert set(pol.weights) == set(ref.weights)
            dw = max(float(np.max(np.abs(pol.weights[k].astype(float) - ref.weights[k]))) for k in pol.weights)
            sample = ds["observations"][::43]
            da = float(np.max(np.abs(pol.act_fa_cmd_batch(sample) - ref.act_fa_cmd_batch(sample))))
            logs = _compute_dual_region_critic_gradients(trainer, buf, dg, total)
            matches = (logs == meta["grad_logs"]["IQL"][str(step)])
            checks.append(dict(step=step, max_parameter_error=dw, max_command_error=da, identical_zone_report=matches))
            print(checks[-1], flush=True)
            dump_json("critic_replication.json", checks)
    grads_all = []
    for i in range(0, len(total), 2048):
        s = buf.obs[i:i+2048].unsqueeze(0)
        a = buf.actions[i:i+2048].detach().clone().unsqueeze(0).requires_grad_(True)
        sa = torch.cat((s, a), dim=-1)
        q = 0.5 * (trainer.q1(sa) + trainer.q2(sa))
        g = torch.autograd.grad(q.sum(), a)[0][0] / DELTA_RL_MAX_M3H
        grads_all.append(g.detach().cpu().numpy())
    grad = np.vstack(grads_all)
    assert grad.shape == (43200, 2) and np.isfinite(grad).all()
    np.save(OUT / "critic_gradient.npy", grad, allow_pickle=False)


if __name__ == "__main__":
    main()
