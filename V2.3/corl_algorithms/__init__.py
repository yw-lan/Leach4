"""Offline RL & linear data-driven baseline algorithms + pure-NumPy inference."""
from __future__ import annotations

from typing import Sequence

from offline_interface import StateNormalizer

ALGO_ORDER: tuple[str, ...] = ("BC", "BCQ", "TD3_BC", "CQL", "IQL")
V2_ALGO_ORDER: tuple[str, ...] = ("LINEAR_BC", "BC", "BCQ", "LINEAR_TD3_BC", "TD3_BC", "CQL", "IQL")


def build_trainer(
    algo: str,
    *,
    obs_dim: int = 140,
    act_dim: int = 1,
    seeds: Sequence[int] = (0,),
    normalizer: StateNormalizer,
    device: str = "cuda",
    gamma: float = 0.97,
    tau: float = 0.005,
    max_steps: int = 80_000,
):
    key = algo.upper().replace("+", "_").replace("-", "_")
    if key == "BC":
        from corl_algorithms.bc import BCTrainer

        return BCTrainer(obs_dim, act_dim, seeds=seeds, normalizer=normalizer, device=device, max_steps=max_steps)
    if key == "LINEAR_BC":
        from corl_algorithms.linear_bc import LinearBCTrainer

        return LinearBCTrainer(obs_dim, act_dim, seeds=seeds, normalizer=normalizer, device=device, max_steps=max_steps)
    if key == "TD3_BC":
        from corl_algorithms.td3_bc import TD3BCTrainer

        return TD3BCTrainer(
            obs_dim, act_dim, seeds=seeds, normalizer=normalizer, device=device, gamma=gamma, tau=tau, max_steps=max_steps
        )
    if key == "LINEAR_TD3_BC":
        from corl_algorithms.linear_td3_bc import LinearTD3BCTrainer

        return LinearTD3BCTrainer(
            obs_dim, act_dim, seeds=seeds, normalizer=normalizer, device=device, gamma=gamma, tau=tau, max_steps=max_steps
        )
    if key == "CQL":
        from corl_algorithms.cql import CQLTrainer

        return CQLTrainer(
            obs_dim,
            act_dim,
            seeds=seeds,
            normalizer=normalizer,
            device=device,
            gamma=gamma,
            tau=tau,
            cql_lagrange=True,
            algo_name_override="CQL",
            max_steps=max_steps,
        )
    if key == "CQL_FIXED":
        from corl_algorithms.cql import CQLTrainer

        return CQLTrainer(
            obs_dim,
            act_dim,
            seeds=seeds,
            normalizer=normalizer,
            device=device,
            gamma=gamma,
            tau=tau,
            cql_lagrange=False,
            cql_alpha=1.0,
            algo_name_override="CQL_FIXED",
            max_steps=max_steps,
        )
    if key == "CQL_MILD":
        from corl_algorithms.cql import CQLTrainer

        return CQLTrainer(
            obs_dim,
            act_dim,
            seeds=seeds,
            normalizer=normalizer,
            device=device,
            gamma=gamma,
            tau=tau,
            cql_lagrange=False,
            cql_alpha=0.25,
            algo_name_override="CQL_MILD",
            max_steps=max_steps,
        )
    if key == "OFFLINE_SAC":
        from corl_algorithms.cql import CQLTrainer

        return CQLTrainer(
            obs_dim,
            act_dim,
            seeds=seeds,
            normalizer=normalizer,
            device=device,
            gamma=gamma,
            tau=tau,
            cql_lagrange=False,
            cql_alpha=0.0,
            algo_name_override="OFFLINE_SAC",
            max_steps=max_steps,
        )
    if key == "IQL":
        from corl_algorithms.iql import IQLTrainer

        return IQLTrainer(
            obs_dim, act_dim, seeds=seeds, normalizer=normalizer, device=device, gamma=gamma, tau=tau, max_steps=max_steps
        )
    if key == "BCQ":
        from corl_algorithms.bcq import BCQTrainer

        return BCQTrainer(
            obs_dim, act_dim, seeds=seeds, normalizer=normalizer, device=device, gamma=gamma, tau=tau, max_steps=max_steps
        )
    raise ValueError(
        f"Unknown algorithm '{algo}', expected one of {V2_ALGO_ORDER + ('CQL_FIXED', 'CQL_MILD', 'OFFLINE_SAC')}."
    )
