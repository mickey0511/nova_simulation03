"""
Miner V3: Pairwise Crossover + Diversity-Driven Search Tools
============================================================
Key innovations:
1. Pairwise crossover: swap A/B components between top-K molecules
   to create combinations that neither pure mutation nor synthon search finds.
2. Diversity-scored pool: score candidates by score + novelty_bonus
   to explore wider chemical space and avoid premature convergence.
3. Adaptive beam: track per-component UCB scores for smarter sampling.
"""
import math
import random
import pandas as pd
import bittensor as bt
import numpy as np
from collections import defaultdict
from typing import List, Dict, Tuple, Optional

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from molecules import MoleculeManager, MoleculeUtils

MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


class IterationParams:
    def __init__(self, config: dict):
        self.seen_molecules: set = set()
        self.base_samples = 800
        self.n_samples_start = (
            self.base_samples * 8
            if config["allowed_reaction"] != "rxn:5"
            else self.base_samples * 4
        )
        self.no_improvement_counter = 0
        self.score_improvement_rate = 0.0
        self.mutation_prob = 0.20
        self.elite_prob = 0.30
        self.use_exploit_mode = False
        self.exploited_reactants: set = set()
        # UCB component statistics: {role: {comp_id: [scores]}}
        self.comp_stats: Dict[str, Dict[int, List[float]]] = {
            'A': defaultdict(list), 'B': defaultdict(list), 'C': defaultdict(list)
        }
        self.total_trials = 0

    def get_nsamples_from_time(self, remaining_time: float) -> int:
        if remaining_time > 1500:
            return self.base_samples
        elif remaining_time > 900:
            return int(self.base_samples * 0.95)
        elif remaining_time > 600:
            return int(self.base_samples * 0.90)
        elif remaining_time > 300:
            return int(self.base_samples * 0.85)
        else:
            return int(self.base_samples * 0.80)

    def update_comp_stats(self, top_pool: pd.DataFrame):
        """Update per-component UCB statistics from scored pool."""
        for _, row in top_pool.iterrows():
            parts = row['name'].split(':')
            score = float(row['score'])
            if len(parts) >= 4:
                try:
                    self.comp_stats['A'][int(parts[2])].append(score)
                    self.comp_stats['B'][int(parts[3])].append(score)
                    if len(parts) > 4:
                        self.comp_stats['C'][int(parts[4])].append(score)
                except (ValueError, IndexError):
                    pass
        self.total_trials += len(top_pool)

    def ucb_score(self, role: str, comp_id: int, alpha: float = 0.3) -> float:
        """Upper Confidence Bound for component selection."""
        scores = self.comp_stats[role].get(comp_id, [])
        if not scores:
            return float('inf')  # Unvisited: explore first
        mean = np.mean(scores)
        n = len(scores)
        N = max(1, self.total_trials)
        return mean + alpha * math.sqrt(math.log(N) / n)

    def get_ucb_top_components(
        self, all_A: List[int], all_B: List[int], all_C: Optional[List[int]], n_top: int = 40
    ) -> Tuple[List[int], List[int], List[int]]:
        """Select top-N components by UCB score."""
        top_A = sorted(all_A, key=lambda x: self.ucb_score('A', x), reverse=True)[:n_top]
        top_B = sorted(all_B, key=lambda x: self.ucb_score('B', x), reverse=True)[:n_top]
        top_C = []
        if all_C:
            top_C = sorted(all_C, key=lambda x: self.ucb_score('C', x), reverse=True)[:n_top]
        return top_A, top_B, top_C


def pairwise_crossover(
    top_pool: pd.DataFrame,
    manager: MoleculeManager,
    config: dict,
    seen_molecules: set,
    n_top: int = 30,
    time_elapsed: float = 0,
) -> pd.DataFrame:
    """
    Generate candidates by swapping A and B components between pairs of top molecules.
    For top-N molecules: creates all combinations of A_i × B_j where i != j.
    This discovers synergistic (A, B) combinations missed by single-component mutation.
    """
    rxn_id = manager.rxn_id
    is_three = manager.is_three_component
    candidates = set()

    pool_slice = top_pool.head(n_top)
    entries = []
    for _, row in pool_slice.iterrows():
        parts = row['name'].split(':')
        if len(parts) < 4:
            continue
        try:
            A = int(parts[2])
            B = int(parts[3])
            C = int(parts[4]) if len(parts) > 4 else None
            entries.append((A, B, C))
        except (ValueError, IndexError):
            continue

    # A_i × B_j crossover (all pairs)
    for i, (A_i, B_i, C_i) in enumerate(entries):
        for j, (A_j, B_j, C_j) in enumerate(entries):
            if i == j:
                continue
            if is_three and C_i is not None and C_j is not None:
                # Three variants: swap A, swap B, swap C
                name_swapA = f"rxn:{rxn_id}:{A_j}:{B_i}:{C_i}"
                name_swapB = f"rxn:{rxn_id}:{A_i}:{B_j}:{C_i}"
                name_swapC = f"rxn:{rxn_id}:{A_i}:{B_i}:{C_j}"
                for name in (name_swapA, name_swapB, name_swapC):
                    if name not in seen_molecules:
                        candidates.add(name)
            else:
                # Swap A: keep B from molecule i, use A from molecule j
                name_swapA = f"rxn:{rxn_id}:{A_j}:{B_i}"
                # Swap B: keep A from molecule i, use B from molecule j
                name_swapB = f"rxn:{rxn_id}:{A_i}:{B_j}"
                for name in (name_swapA, name_swapB):
                    if name not in seen_molecules:
                        candidates.add(name)

    if not candidates:
        return pd.DataFrame(columns=["name", "smiles"])

    cand_df = pd.DataFrame({"name": list(candidates)})
    valid_df = manager.validate_molecules(config, cand_df, time_elapsed=time_elapsed)
    bt.logging.info(f"[V3] Pairwise crossover: {len(valid_df)} valid from {len(candidates)} candidates")
    return valid_df[["name", "smiles"]] if not valid_df.empty else pd.DataFrame(columns=["name", "smiles"])


def ucb_guided_generation(
    params: IterationParams,
    manager: MoleculeManager,
    config: dict,
    n_samples: int,
    seen_molecules: set,
    time_elapsed: float = 0,
    n_top: int = 40,
) -> pd.DataFrame:
    """
    Generate candidates using UCB-scored component selection.
    Components with high UCB (either high mean score or under-explored) are sampled more.
    """
    rxn_id = manager.rxn_id
    is_three = manager.is_three_component

    top_A, top_B, top_C = params.get_ucb_top_components(
        manager.moles_A_id, manager.moles_B_id,
        manager.moles_C_id if is_three else None,
        n_top=n_top,
    )

    candidates = set()
    all_A = manager.moles_A_id
    all_B = manager.moles_B_id
    all_C = manager.moles_C_id if is_three else []

    attempts = 0
    max_attempts = n_samples * 5

    while len(candidates) < n_samples and attempts < max_attempts:
        attempts += 1
        # 60% from UCB-top components, 40% random
        if random.random() < 0.60:
            A = random.choice(top_A) if top_A else random.choice(all_A)
            B = random.choice(top_B) if top_B else random.choice(all_B)
        else:
            A = random.choice(all_A)
            B = random.choice(all_B)

        if is_three:
            if random.random() < 0.60 and top_C:
                C = random.choice(top_C)
            else:
                C = random.choice(all_C) if all_C else None
            name = f"rxn:{rxn_id}:{A}:{B}:{C}" if C else None
        else:
            name = f"rxn:{rxn_id}:{A}:{B}"

        if name and name not in seen_molecules:
            candidates.add(name)

    if not candidates:
        return pd.DataFrame(columns=["name", "smiles"])

    df = pd.DataFrame({"name": list(candidates)})
    valid_df = manager.validate_molecules(config, df, time_elapsed=time_elapsed)
    return valid_df[["name", "smiles"]] if not valid_df.empty else pd.DataFrame(columns=["name", "smiles"])


def generate_valid_random_molecules(
    config: dict,
    manager: MoleculeManager,
    n_samples: int,
    mutation_prob: float,
    elite_prob: float,
    executor,
    n_workers: int,
    avoid_names: set = set(),
    elite_names: List[str] = None,
    component_weights: dict = None,
    batch_size: int = 200,
) -> pd.DataFrame:
    rxn_id = manager.rxn_id
    n_valid = 0
    valid_molecules = []
    seen_names = set()

    while n_valid < n_samples:
        actual_batch = min(batch_size, n_samples - n_valid)
        picks_A = random.choices(manager.moles_A_id, k=actual_batch)
        picks_B = random.choices(manager.moles_B_id, k=actual_batch)
        if manager.is_three_component:
            picks_C = random.choices(manager.moles_C_id, k=actual_batch)
            names = set(f"rxn:{rxn_id}:{a}:{b}:{c}" for a, b, c in zip(picks_A, picks_B, picks_C))
        else:
            names = set(f"rxn:{rxn_id}:{a}:{b}" for a, b in zip(picks_A, picks_B))

        names -= avoid_names
        names -= seen_names
        if not names:
            continue

        batch_df = pd.DataFrame({"name": list(names)})
        batch_df = manager.validate_molecules(config, batch_df)
        if batch_df.empty:
            continue

        seen_names |= set(batch_df["name"])
        n_valid = len(seen_names)
        valid_molecules.append(batch_df[["name", "smiles"]])

    result_df = pd.concat(valid_molecules, ignore_index=True)
    return result_df.head(n_samples)


def build_component_weights(top_pool: pd.DataFrame, rxn_id: int) -> Dict[str, Dict[int, float]]:
    weights = {'A': defaultdict(float), 'B': defaultdict(float), 'C': defaultdict(float)}
    counts = {'A': defaultdict(int), 'B': defaultdict(int), 'C': defaultdict(int)}

    if top_pool.empty:
        return weights

    for idx, row in top_pool.iterrows():
        name = row['name']
        score = row['score']
        rank = idx + 1
        rank_weight = 2.5 * math.exp(-rank / 18.0)
        weighted_score = max(0, score) * rank_weight

        parts = name.split(":")
        if len(parts) >= 4:
            try:
                A_id = int(parts[2])
                B_id = int(parts[3])
                weights['A'][A_id] += weighted_score
                weights['B'][B_id] += weighted_score
                counts['A'][A_id] += 1
                counts['B'][B_id] += 1
                if len(parts) > 4:
                    C_id = int(parts[4])
                    weights['C'][C_id] += weighted_score
                    counts['C'][C_id] += 1
            except (ValueError, IndexError):
                continue

    for role in ['A', 'B', 'C']:
        for comp_id in weights[role]:
            if counts[role][comp_id] > 0:
                weights[role][comp_id] = weights[role][comp_id] / counts[role][comp_id] + 0.15

    return weights
