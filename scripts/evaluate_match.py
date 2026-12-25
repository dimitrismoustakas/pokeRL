"""Compare two battle policies on reciprocal Regulation F matchups."""

import argparse
from collections import defaultdict
from contextlib import closing
from itertools import batched
import json
from pathlib import Path

import numpy as np
from pikapro import rl
import torch

from pokerl.data import GameData
from pokerl.env.actions import ACTIONS_PER_SLOT, NUM_TERA_CHOICES
from pokerl.env.vector_inputs import (
    HOLD,
    VectorActionCodec,
    configure_player_inputs,
    forced_passes,
    model_inputs,
    player_env,
    remember_actions,
)
from pokerl.model.agent import load_policy
from pokerl.eval.metrics import outcome_summary
from pokerl.eval.schedule import balanced_distinct_team_pairs
from pokerl.team_pool import load_team_pool


def _reciprocal_batches(schedule, seed):
    """Keep the original seeds for every 32 matchups, in both seat orders."""
    rng = np.random.default_rng(seed)
    for pairs in batched(schedule, 32):
        battle_seed, forward, reverse = map(int, rng.integers(2**31, size=3))
        teams = [(a.packed_team, b.packed_team) for a, b in pairs]
        # Pikapro derives individual battle seeds from the batch seed and lane.
        with closing(player_env(teams, threads=1)) as env:
            env.reset(seed=battle_seed)
            seeds = [env.battle(i).seed for i in range(len(pairs))]
        for seat, policy_seed in enumerate((forward, reverse)):
            yield pairs, seat, seeds, policy_seed


def _preview(policies, batches, obs, codec, commands):
    streams = []
    start = 0
    for pairs, seat, _, policy_seed in batches:
        stop = start + len(pairs)
        torch.manual_seed(policy_seed)
        for side in range(2):
            rows = slice(2 * start + side, 2 * stop, 2)
            inputs = {k: torch.from_numpy(v[rows].copy()) for k, v in obs.items()}
            picks = (
                policies[seat ^ side]
                .team_preview(
                    inputs,
                    include_value=False,
                    include_policy_stats=False,
                    include_opponent_preview=False,
                )["picks"]
                .numpy()
            )
            commands[start:stop, side, 0] = codec.preview[tuple(picks.T)]
        streams.append((stop, torch.Generator().set_state(torch.get_rng_state())))
        start = stop
    return streams


def _battle_draws(live, ready, streams):
    """Draw for both seats in their original order before regrouping by policy."""
    widths = (ACTIONS_PER_SLOT, ACTIONS_PER_SLOT, NUM_TERA_CHOICES)
    draws = tuple(torch.empty(len(live), 2, width) for width in widths)
    start = 0
    for end, generator in streams:
        stop = live.searchsorted(end)
        if start == stop:
            continue
        for side in range(2):
            rows = np.flatnonzero(ready[start:stop, side]) + start
            if len(rows):
                for values in draws:
                    values[rows, side] = torch.empty(
                        len(rows), values.shape[-1]
                    ).exponential_(generator=generator)
        start = stop
    return draws


def _battle_commands(
    policies, seats, live, needs, block, previous, hidden, streams, codec, commands
):
    obs = model_inputs(block, previous[live].reshape(-1, 2, 5))
    automatic = needs & np.column_stack([forced_passes(block, s) for s in (0, 1)])
    row, side = np.nonzero(automatic)
    commands[live[row], side, 0] = codec.both_pass
    ready = needs & ~automatic
    draws = _battle_draws(live, ready, streams)

    for index, policy in enumerate(policies):
        # The opponent occupies the opposite seat from the candidate in each lane.
        side = seats[live] ^ index
        local = np.flatnonzero(ready[np.arange(len(live)), side])
        if not len(local):
            continue
        lanes = live[local]
        side = side[local]
        rows = 2 * local + side
        inputs = {key: torch.from_numpy(values[rows]) for key, values in obs.items()}
        masks = {
            key: torch.from_numpy(block[key][local, side])
            for key in ("joint", "can_tera")
        }
        state = hidden[index]
        out = policy(
            inputs,
            tuple(h[:, lanes] for h in state) if state is not None else None,
            action_masks=masks,
            include_value=False,
            include_policy_stats=False,
            sampling_exponentials=tuple(values[local, side] for values in draws),
        )
        if state is not None:
            for h, updated in zip(state, out["hidden"], strict=True):
                h[:, lanes] = updated
        actions = out["actions"].numpy()
        previous[lanes, side] = remember_actions(
            actions, obs["own_request_moves"][rows], obs["own_species"][rows]
        )
        commands[lanes, side, 0] = codec.battle_choices(
            actions, block["teams"][local, side, 0, :, 12]
        )


@torch.inference_mode()
def _play_batches(policies, data, batches):
    pairs = [pair for group, _, _, _ in batches for pair in group]
    seats = np.array([seat for group, seat, _, _ in batches for _ in group])
    n = len(pairs)
    games = [None] * n
    with closing(
        player_env([(a.packed_team, b.packed_team) for a, b in pairs], threads=2)
    ) as env:
        configure_player_inputs(env, data)
        seeds = (seed for _, _, group, _ in batches for seed in group)
        for lane, seed in enumerate(seeds):
            env._env.set_battle_seed(lane, seed)
        env.reset(seed=0)
        codec = VectorActionCodec(env.space)
        previous = np.zeros((n, 2, 2, 5), dtype=np.int64)
        hidden = [policy.initial_hidden(n) for policy in policies]
        commands = np.full((n, 2, 2), -1, dtype=np.int64)
        obs = model_inputs(env._env.v6_player_inputs(), previous.reshape(-1, 2, 5))
        streams = _preview(policies, batches, obs, codec, commands)
        active = np.ones(n, dtype=bool)
        while True:
            state = env.step(commands)
            errors = env.take_errors()
            if (
                errors
                or state.truncated[active].any()
                or (state.status[active] == rl.STATUS["rejected"]).any()
            ):
                raise RuntimeError(f"Pikapro interrupted a match: {errors!r}")
            for lane in np.flatnonzero(active & state.terminated):
                battle = env.battle(int(lane))
                games[lane] = {
                    "teams": [team.file for team in pairs[lane]],
                    "candidate_seat": int(seats[lane]),
                    "seed": battle.seed,
                    "turns": battle.turn,
                    "reward": int(state.reward[lane, seats[lane]]),
                }
                active[lane] = False
            live = np.flatnonzero(active)
            if not len(live):
                return games
            block = env._env.v6_player_inputs(live.tolist())
            commands.fill(HOLD)
            commands[live] = -1
            _battle_commands(
                policies,
                seats,
                live,
                state.needs_action[live],
                block,
                previous,
                hidden,
                streams,
                codec,
                commands,
            )


def compare(candidate, opponent, manifest, pairs, seed):
    if pairs < 1:
        raise ValueError("At least one reciprocal matchup is required.")
    data = GameData()
    policies = [
        load_policy(path, data, torch.device("cpu")) for path in (candidate, opponent)
    ]
    pool = load_team_pool(manifest, usage="evaluation")
    schedule = balanced_distinct_team_pairs(pool.entries, games=pairs, seed=seed)
    games = []
    for group in batched(_reciprocal_batches(schedule, seed), 8):
        games.extend(_play_batches(policies, data, group))
    # Resample entire unordered roster pairs, preserving seats and repeats.
    scores = defaultdict(list)
    for game in games:
        scores[tuple(sorted(game["teams"]))].append((game["reward"] + 1) / 2)
    totals = np.array([(sum(group), len(group)) for group in scores.values()])
    rng = np.random.default_rng(541)
    sample = totals[rng.integers(len(totals), size=(10000, len(totals)))].sum(axis=1)
    summary = outcome_summary(game["reward"] for game in games)
    return {
        "candidate": str(candidate),
        "opponent": str(opponent),
        "team_pool_manifest": str(manifest),
        "pairs": pairs,
        "seed": seed,
        **summary,
        "roster_pair_bootstrap_95": np.quantile(
            sample[:, 0] / sample[:, 1], [0.025, 0.975]
        ).tolist(),
        "games_detail": games,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("opponent", type=Path)
    parser.add_argument(
        "--pairs", type=int, default=210, help="Team matchups, two games per matchup."
    )
    parser.add_argument("--seed", type=int, default=771)
    parser.add_argument(
        "--team-pool-manifest",
        type=Path,
        default=Path("data/team_pools/gen9vgc2026regf_heldout/manifest.json"),
    )
    parser.add_argument("--summary-path", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result = compare(
        args.candidate, args.opponent, args.team_pool_manifest, args.pairs, args.seed
    )
    if args.summary_path:
        args.summary_path.parent.mkdir(parents=True, exist_ok=True)
        args.summary_path.write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
    print(
        json.dumps({k: v for k, v in result.items() if k != "games_detail"}, indent=2)
    )


if __name__ == "__main__":
    main()
