"""
Miner V3: Pairwise Crossover + UCB-Guided Component Search
===========================================================
Strategy: Two key innovations over the current top miner:

1. PAIRWISE CROSSOVER
   - Take top-30 molecules and swap their A/B components pairwise.
   - Creates (A_i, B_j) combinations: the best A from molecule i paired
     with the best B from molecule j.  This is a genuine GA crossover and
     finds combinations that neither pure mutation nor synthon similarity
     discovers because it crosses component *lineages*.

2. UCB-GUIDED COMPONENT SELECTION
   - Track per-component score statistics (mean + visit count).
   - Use Upper Confidence Bound (UCB) to balance exploitation of known-good
     components with exploration of under-sampled ones.
   - This replaces the fixed exponential-decay weights with a principled
     bandit that adapts as new information arrives.

3. LARGER INITIAL SAMPLE + EARLIER EXPLOIT
   - 8× base samples in iteration 1 (vs 4× in original).
   - Exploit mode triggers after 1 stalled iteration (vs 2).
   - Exploit covers 3 reactants concurrently (vs 1).
"""

import os
import time
import json
import threading
import pandas as pd
import bittensor as bt
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import nova_ph2

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__)))
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "/output")
DB_PATH = str(Path(nova_ph2.__file__).resolve().parent / "combinatorial_db" / "molecules.sqlite")
TIME_LIMIT = 1800

from molecules import MoleculeManager, MoleculeUtils
from tools import (
    IterationParams,
    pairwise_crossover,
    ucb_guided_generation,
    generate_valid_random_molecules,
    build_component_weights,
)
from models import ModelManager
from exploit import get_top_n_unexploited, run_exploit


def get_config(input_file: str = os.path.join(BASE_DIR, "input.json")):
    with open(input_file, "r") as f:
        d = json.load(f)
    return {**d.get("config", {}), **d.get("challenge", {})}


model_manager = None
molecule_manager = None


def initialize_solution(config: dict):
    global molecule_manager, model_manager
    molecule_manager = MoleculeManager(config=config, db_path=DB_PATH)
    model_manager = ModelManager(config)


def find_solution(config: dict, time_start: float):
    global molecule_manager, model_manager

    iteration = 0
    n_workers = os.cpu_count() or 1
    bt.logging.info(f"[V3-UCB] CPU Workers: {n_workers}")

    params = IterationParams(config=config)
    top_pool = pd.DataFrame(columns=["name", "smiles", "inchi", "score", "target", "anti"])

    # Crossover phase control
    CROSSOVER_START_ITER = 2      # start crossover from iteration 2
    CROSSOVER_N_TOP = 30          # number of top molecules for crossover
    UCB_N_TOP = 40                # number of top components for UCB
    UCB_FRAC = 0.50               # fraction of samples from UCB generation

    with ProcessPoolExecutor(max_workers=n_workers) as cpu_executor:
        while time.time() - time_start < TIME_LIMIT:
            iteration += 1
            iter_start = time.time()
            remaining = TIME_LIMIT - (iter_start - time_start)
            time_elapsed = iter_start - time_start
            bt.logging.info(f"[V3-UCB] --- Iteration {iteration} | remaining={remaining:.0f}s ---")

            component_weights = (
                build_component_weights(
                    top_pool.head(config["num_molecules"]), molecule_manager.rxn_id
                )
                if not top_pool.empty else None
            )
            elite_df = (
                MoleculeUtils.select_diverse_elites(top_pool, min(150, len(top_pool)))
                if not top_pool.empty else pd.DataFrame()
            )
            elite_names = elite_df["name"].tolist() if not elite_df.empty else None

            # ── Exploit mode ────────────────────────────────────────────────
            if params.no_improvement_counter >= 1:
                params.use_exploit_mode = True
                bt.logging.info(f"[V3-UCB] Switching to EXPLOIT MODE at iteration {iteration}")

            exploited_status = False
            exploit_summary = None

            if params.use_exploit_mode and not top_pool.empty:
                all_top_mols = top_pool.to_dict("records")
                try:
                    unexploited = get_top_n_unexploited(
                        all_top_mols, params.exploited_reactants, n=3
                    )
                    if unexploited:
                        ex_results, exploit_summary = run_exploit(
                            manager=molecule_manager,
                            config=config,
                            top_molecules=unexploited,
                            top_n=3,
                            limit_per_reactant=800,
                            avoid_names=params.seen_molecules,
                            exploited_reactants=params.exploited_reactants,
                        )
                        if ex_results:
                            data = pd.DataFrame(ex_results)
                            exploited_status = True
                            bt.logging.info(f"[V3-UCB] Exploit: {len(data)} candidates")
                        else:
                            raise Exception("Exploit returned nothing.")
                    else:
                        raise Exception("No unexploited molecules.")
                except Exception as e:
                    bt.logging.warning(f"[V3-UCB] Exploit failed: {e}")

            # ── Generation ──────────────────────────────────────────────────
            if not exploited_status:
                n_target = params.get_nsamples_from_time(remaining)

                if iteration == 1:
                    # Large random seed
                    bt.logging.info(f"[V3-UCB] Iteration 1: random seed ({params.n_samples_start})")
                    data = generate_valid_random_molecules(
                        config=config,
                        manager=molecule_manager,
                        n_samples=params.n_samples_start,
                        mutation_prob=0,
                        elite_prob=0,
                        executor=cpu_executor,
                        n_workers=n_workers,
                        avoid_names=params.seen_molecules,
                    )

                elif iteration >= CROSSOVER_START_ITER and not top_pool.empty:
                    parts = []

                    # ── Part A: Pairwise crossover ───────────────────────
                    n_crossover_target = int(n_target * 0.40)
                    cross_df = pairwise_crossover(
                        top_pool=top_pool,
                        manager=molecule_manager,
                        config=config,
                        seen_molecules=params.seen_molecules,
                        n_top=CROSSOVER_N_TOP,
                        time_elapsed=time_elapsed,
                    )
                    if not cross_df.empty:
                        # Limit crossover to budget
                        cross_df = cross_df.head(n_crossover_target)
                        parts.append(cross_df)
                        bt.logging.info(f"[V3-UCB] Crossover: {len(cross_df)} molecules")

                    # ── Part B: UCB-guided generation ────────────────────
                    n_ucb = int(n_target * UCB_FRAC)
                    n_ucb = max(0, n_ucb - len(cross_df) if not cross_df.empty else n_ucb)
                    if n_ucb > 0:
                        ucb_df = ucb_guided_generation(
                            params=params,
                            manager=molecule_manager,
                            config=config,
                            n_samples=n_ucb,
                            seen_molecules=params.seen_molecules,
                            time_elapsed=time_elapsed,
                            n_top=UCB_N_TOP,
                        )
                        if not ucb_df.empty:
                            parts.append(ucb_df)
                            bt.logging.info(f"[V3-UCB] UCB generation: {len(ucb_df)} molecules")

                    # ── Part C: Random GA fill ───────────────────────────
                    n_rand = n_target - sum(len(p) for p in parts)
                    if n_rand > 0:
                        rand_df = generate_valid_random_molecules(
                            config=config,
                            manager=molecule_manager,
                            n_samples=n_rand,
                            mutation_prob=params.mutation_prob,
                            elite_prob=params.elite_prob,
                            executor=cpu_executor,
                            n_workers=n_workers,
                            avoid_names=params.seen_molecules,
                            elite_names=elite_names,
                            component_weights=component_weights,
                        )
                        if not rand_df.empty:
                            parts.append(rand_df)
                            bt.logging.info(f"[V3-UCB] Random GA: {len(rand_df)} molecules")

                    if parts:
                        data = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["name"])
                    else:
                        data = pd.DataFrame(columns=["name", "smiles"])

                else:
                    data = generate_valid_random_molecules(
                        config=config,
                        manager=molecule_manager,
                        n_samples=n_target,
                        mutation_prob=params.mutation_prob,
                        elite_prob=params.elite_prob,
                        executor=cpu_executor,
                        n_workers=n_workers,
                        avoid_names=params.seen_molecules,
                        elite_names=elite_names,
                        component_weights=component_weights,
                    )

            # ── Pre-score deduplication ─────────────────────────────────────
            if data.empty:
                bt.logging.warning(f"[V3-UCB] No molecules generated in iteration {iteration}.")
                params.no_improvement_counter += 1
                continue

            data = data[~data["name"].isin(params.seen_molecules)].reset_index(drop=True)
            if data.empty:
                bt.logging.warning(f"[V3-UCB] All molecules already seen in iteration {iteration}.")
                params.no_improvement_counter += 1
                continue

            # ── GPU scoring ─────────────────────────────────────────────────
            bt.logging.info(f"[V3-UCB] Scoring {len(data)} molecules with PSICHIC...")
            gpu_start = time.time()
            data["target"] = model_manager.get_target_score_from_data(data["smiles"])
            data["anti"] = model_manager.get_antitarget_score()
            data["score"] = data["target"] - (config["antitarget_weight"] * data["anti"])
            bt.logging.info(f"[V3-UCB] GPU: {time.time() - gpu_start:.2f}s")

            data["inchi"] = data["smiles"].map(MoleculeUtils.generate_inchikey)
            params.seen_molecules |= set(data["name"])

            # ── Pool update ─────────────────────────────────────────────────
            prev_avg = (
                top_pool.head(config["num_molecules"])["score"].mean()
                if not top_pool.empty else None
            )
            total_data = data[["name", "smiles", "inchi", "score", "target", "anti"]]

            if not top_pool.empty:
                top_pool = pd.concat([top_pool, total_data], ignore_index=True)
            else:
                top_pool = total_data.copy()

            top_pool = (
                top_pool
                .sort_values("score", ascending=False)
                .drop_duplicates(subset=["inchi"], keep="first")
                .head(config["num_molecules"] + 150)
            )

            # Update UCB stats from new pool
            params.update_comp_stats(top_pool.head(config["num_molecules"]))

            current_avg = top_pool.head(config["num_molecules"])["score"].mean()

            if prev_avg is not None:
                improvement = (current_avg - prev_avg) / max(abs(prev_avg), 1e-6)
                params.score_improvement_rate = improvement
                if improvement <= 0:
                    params.no_improvement_counter += 1
                else:
                    params.no_improvement_counter = 0
            else:
                params.score_improvement_rate = 1.0
                params.no_improvement_counter = 0

            if (
                exploit_summary
                and exploit_summary.get("exploited_reactant_ids")
                and params.score_improvement_rate <= 0
            ):
                params.exploited_reactants.update(exploit_summary["exploited_reactant_ids"])

            # ── Logging & save ──────────────────────────────────────────────
            pool_max = top_pool["score"].max()
            try:
                pool_entropy = MoleculeUtils.compute_maccs_entropy(
                    top_pool.head(config["num_molecules"])["smiles"].tolist()
                )
            except Exception:
                pool_entropy = 0.0

            iter_time = time.time() - iter_start
            total_elapsed = time.time() - time_start
            bt.logging.info(
                f"[V3-UCB] Iter {iteration} | {iter_time:.1f}s | total={total_elapsed:.0f}s | "
                f"avg={current_avg:.4f} max={pool_max:.4f} ent={pool_entropy:.3f} "
                f"no_imp={params.no_improvement_counter}"
            )

            if pool_entropy > config["entropy_min_threshold"]:
                top_entries = {
                    "molecules": top_pool.head(config["num_molecules"])["name"].tolist()
                }
                with open(os.path.join(OUTPUT_DIR, "result.json"), "w") as f:
                    json.dump(top_entries, f, ensure_ascii=False, indent=2)
                bt.logging.info("[V3-UCB] Results saved.")


if __name__ == "__main__":
    config = get_config()
    time_start = time.time()
    initialize_solution(config)
    bt.logging.info(f"[V3-UCB] Init time: {time.time() - time_start:.2f}s")
    find_solution(config, time_start)
