from __future__ import annotations
import math
import time
from statistics import NormalDist
from typing import TYPE_CHECKING
import numpy as np
try:
    from . import constants as _constants
except ImportError:
    _constants = None
if TYPE_CHECKING:
    try:
        from .challenge import State
        from .policy_view import PolicyView
    except ImportError:
        from competition.energy_arbitrage.python.challenge import State
        from competition.energy_arbitrage.python.policy_view import PolicyView
DELTA_T = getattr(_constants, 'DELTA_T', 0.25)
KAPPA_TX = getattr(_constants, 'KAPPA_TX', 0.25)
KAPPA_DEG = getattr(_constants, 'KAPPA_DEG', 1.0)
BETA_DEG = getattr(_constants, 'BETA_DEG', 2.0)
GAMMA_PRICE = getattr(_constants, 'GAMMA_PRICE', 20.0)
TAU_CONG = getattr(_constants, 'TAU_CONG', 0.9)
EPS_FLOW = getattr(_constants, 'EPS_FLOW', 1e-06)
EPS_SOC = getattr(_constants, 'EPS_SOC', 1e-09)
LAMBDA_MIN = getattr(_constants, 'LAMBDA_MIN', -200.0)
LAMBDA_MAX = getattr(_constants, 'LAMBDA_MAX', 5000.0)
NORMAL_DIST = NormalDist()
SCENARIO_MARKET_PARAMS = {(20, 30, 10, 96): (0.1, 0.01, 4.0), (40, 60, 20, 96): (0.15, 0.02, 3.5), (80, 120, 40, 192): (0.2, 0.03, 3.0), (100, 200, 60, 192): (0.25, 0.04, 2.7), (150, 300, 100, 192): (0.3, 0.05, 2.5)}
NORMAL_XI_LEVELS = [NORMAL_DIST.inv_cdf(0.15), 0.0, NORMAL_DIST.inv_cdf(0.85)]
NORMAL_XI_WEIGHTS = [0.25, 0.5, 0.25]
RICH_NORMAL_XI_LEVELS = [NORMAL_DIST.inv_cdf(0.05), NORMAL_DIST.inv_cdf(0.2), 0.0, NORMAL_DIST.inv_cdf(0.8), NORMAL_DIST.inv_cdf(0.95)]
RICH_NORMAL_XI_WEIGHTS = [0.08, 0.22, 0.4, 0.22, 0.08]
ZETA_LEVELS = [0.0, math.sqrt(2.0 / math.pi)]
ZETA_WEIGHTS = [0.5, 0.5]
RICH_ZETA_LEVELS = [0.0, NORMAL_DIST.inv_cdf(0.75), NORMAL_DIST.inv_cdf(0.9375)]
RICH_ZETA_WEIGHTS = [0.5, 0.3, 0.2]
JUMP_CDFS = [0.35, 0.75, 0.95]
JUMP_WEIGHTS = [0.5, 0.35, 0.15]
RICH_JUMP_CDFS = [0.25, 0.5, 0.75, 0.92, 0.985]
RICH_JUMP_WEIGHTS = [0.08, 0.2, 0.32, 0.25, 0.15]
FAST_NORMAL_XI_LEVELS = [NORMAL_DIST.inv_cdf(0.25), NORMAL_DIST.inv_cdf(0.75)]
FAST_NORMAL_XI_WEIGHTS = [0.5, 0.5]
FAST_ZETA_LEVELS = [math.sqrt(2.0 / math.pi)]
FAST_ZETA_WEIGHTS = [1.0]
FAST_JUMP_CDFS = [0.6, 0.92]
FAST_JUMP_WEIGHTS = [0.7, 0.3]
MAX_FLOW_ADJUST_ITERS = 192
MIN_SCORE_DENSITY = 1e-09
EPS = 1e-12
_CACHE_CHALLENGE = None
_CACHE_DATA = None
_OBS_LAST_TIMESTEP = -1
_OBS_RESIDUAL_SUM: dict = {}
_OBS_COUNT: dict = {}

def _reset_observation_state():
    global _OBS_LAST_TIMESTEP
    _OBS_LAST_TIMESTEP = -1
    _OBS_RESIDUAL_SUM.clear()
    _OBS_COUNT.clear()

def _update_observations(challenge, state):
    global _OBS_LAST_TIMESTEP
    if state.time_step <= _OBS_LAST_TIMESTEP:
        return
    if state.time_step == 0:
        _reset_observation_state()
    da = challenge.market.day_ahead_prices[state.time_step]
    for (node, rt_price) in enumerate(state.rt_prices):
        da_price = da[node]
        if abs(da_price) > 1e-06:
            residual = (rt_price - da_price) / da_price
            _OBS_RESIDUAL_SUM[node] = _OBS_RESIDUAL_SUM.get(node, 0.0) + residual
            _OBS_COUNT[node] = _OBS_COUNT.get(node, 0) + 1
    _OBS_LAST_TIMESTEP = state.time_step

def _infer_market_params(challenge: 'PolicyView') -> tuple[float, float, float]:
    key = (challenge.network.num_nodes, challenge.network.num_lines, challenge.num_batteries, challenge.num_steps)
    if key in SCENARIO_MARKET_PARAMS:
        return SCENARIO_MARKET_PARAMS[key]
    nodes = challenge.network.num_nodes
    if nodes <= 20:
        return (0.1, 0.01, 4.0)
    if nodes <= 40:
        return (0.15, 0.02, 3.5)
    if nodes <= 80:
        return (0.2, 0.03, 3.0)
    if nodes <= 100:
        return (0.25, 0.04, 2.7)
    return (0.3, 0.05, 2.5)

def _grid_levels(challenge: 'PolicyView') -> int:
    if challenge.num_batteries <= 10:
        return 37
    if challenge.num_batteries <= 20:
        return 35
    if challenge.num_batteries >= 100:
        return 15
    if challenge.num_batteries >= 60:
        return 17
    if challenge.num_batteries >= 40:
        return 25
    return 31

def _solver_profile(challenge: 'PolicyView') -> dict:
    batteries = challenge.num_batteries
    if batteries <= 10:
        return {'normal_xi_levels': RICH_NORMAL_XI_LEVELS, 'normal_xi_weights': RICH_NORMAL_XI_WEIGHTS, 'zeta_levels': RICH_ZETA_LEVELS, 'zeta_weights': RICH_ZETA_WEIGHTS, 'jump_cdfs': RICH_JUMP_CDFS, 'jump_weights': RICH_JUMP_WEIGHTS, 'collapse_distribution': False, 'dual_iters': 28, 'dual_base_steps': (0.045, 0.08, 0.125), 'dual_base_step': 0.08, 'local_search_passes': 3, 'pair_search_passes': 15, 'refill_passes': 3, 'option_limit': 20, 'pair_battery_limit': 10, 'pair_option_limit': 13, 'pair_active_threshold': 0.7, 'primal_avg': True, 'step_time_budget': 21.0}
    if batteries <= 20:
        return {'normal_xi_levels': RICH_NORMAL_XI_LEVELS, 'normal_xi_weights': RICH_NORMAL_XI_WEIGHTS, 'zeta_levels': RICH_ZETA_LEVELS, 'zeta_weights': RICH_ZETA_WEIGHTS, 'jump_cdfs': RICH_JUMP_CDFS, 'jump_weights': RICH_JUMP_WEIGHTS, 'collapse_distribution': False, 'dual_iters': 50, 'dual_base_step': 0.082, 'dual_base_steps': (0.03, 0.082, 0.15), 'local_search_passes': 3, 'pair_search_passes': 15, 'refill_passes': 3, 'option_limit': 22, 'pair_battery_limit': 20, 'pair_option_limit': 13, 'continuation_scale': 0.96, 'pair_active_threshold': 0.9, 'pair_tight_threshold': 0.96, 'primal_avg': True, 'step_time_budget': 20.0}
    if batteries >= 100:
        return {'normal_xi_levels': FAST_NORMAL_XI_LEVELS, 'normal_xi_weights': FAST_NORMAL_XI_WEIGHTS, 'zeta_levels': FAST_ZETA_LEVELS, 'zeta_weights': FAST_ZETA_WEIGHTS, 'jump_cdfs': FAST_JUMP_CDFS, 'jump_weights': FAST_JUMP_WEIGHTS, 'collapse_distribution': True, 'dual_iters': 8, 'dual_base_step': 0.05, 'local_search_passes': 1, 'pair_search_passes': 1, 'refill_passes': 1, 'option_limit': 8, 'pair_battery_limit': 18, 'pair_option_limit': 4, 'pair_active_threshold': 0.92, 'continuation_scale': 0.7, 'step_time_budget': 10.0}
    if batteries >= 60:
        return {'normal_xi_levels': NORMAL_XI_LEVELS, 'normal_xi_weights': NORMAL_XI_WEIGHTS, 'zeta_levels': FAST_ZETA_LEVELS, 'zeta_weights': FAST_ZETA_WEIGHTS, 'jump_cdfs': FAST_JUMP_CDFS, 'jump_weights': FAST_JUMP_WEIGHTS, 'collapse_distribution': True, 'dual_iters': 16, 'dual_base_step': 0.01, 'dual_base_steps': (0.01, 0.04), 'local_search_passes': 2, 'pair_search_passes': 0, 'refill_passes': 1, 'option_limit': 8, 'pair_battery_limit': 0, 'pair_option_limit': 0, 'continuation_scale': 0.902, 'step_time_budget': 11.0}
    if batteries >= 40:
        return {'normal_xi_levels': RICH_NORMAL_XI_LEVELS, 'normal_xi_weights': RICH_NORMAL_XI_WEIGHTS, 'zeta_levels': ZETA_LEVELS, 'zeta_weights': ZETA_WEIGHTS, 'jump_cdfs': FAST_JUMP_CDFS, 'jump_weights': FAST_JUMP_WEIGHTS, 'collapse_distribution': False, 'dual_iters': 17, 'dual_base_step': 0.01, 'dual_base_steps': (0.005, 0.01, 0.04), 'local_search_passes': 3, 'pair_search_passes': 3, 'refill_passes': 3, 'option_limit': 16, 'pair_battery_limit': 30, 'pair_option_limit': 6, 'pair_active_threshold': 0.9, 'pair_tight_threshold': 0.97, 'continuation_scale': 0.95, 'step_time_budget': 18.0}
    return {'normal_xi_levels': NORMAL_XI_LEVELS, 'normal_xi_weights': NORMAL_XI_WEIGHTS, 'zeta_levels': ZETA_LEVELS, 'zeta_weights': ZETA_WEIGHTS, 'jump_cdfs': JUMP_CDFS, 'jump_weights': JUMP_WEIGHTS, 'collapse_distribution': False, 'dual_iters': 8, 'dual_base_step': 0.08, 'local_search_passes': 2, 'pair_search_passes': 2, 'refill_passes': 2, 'option_limit': 7, 'pair_battery_limit': 14, 'pair_option_limit': 3, 'step_time_budget': 22.0}

def _clip_price(price: float) -> float:
    return max(LAMBDA_MIN, min(price, LAMBDA_MAX))

def _interp(values: list[float], lo: float, step: float, x: float) -> float:
    if x <= lo:
        return values[0]
    hi = lo + step * (len(values) - 1)
    if x >= hi:
        return values[-1]
    pos = (x - lo) / step
    left = int(pos)
    if left >= len(values) - 1:
        return values[-1]
    frac = pos - left
    return values[left] * (1.0 - frac) + values[left + 1] * frac

def _action_to_reach_soc(battery, soc: float, target_soc: float) -> float:
    if target_soc > soc:
        return -(target_soc - soc) / (battery.efficiency_charge * DELTA_T)
    if target_soc < soc:
        return (soc - target_soc) * battery.efficiency_discharge / DELTA_T
    return 0.0

def _apply_action_to_soc(battery, soc: float, action: float) -> float:
    if action >= 0.0:
        return soc - action * DELTA_T / battery.efficiency_discharge
    return soc - action * battery.efficiency_charge * DELTA_T

def _step_profit(price: float, capacity_mwh: float, action: float) -> float:
    abs_u = abs(action)
    throughput = abs_u * DELTA_T / capacity_mwh
    if BETA_DEG == 2.0:
        deg_cost = KAPPA_DEG * throughput * throughput
    else:
        deg_cost = KAPPA_DEG * throughput ** BETA_DEG
    return action * price * DELTA_T - KAPPA_TX * abs_u * DELTA_T - deg_cost

def _action_profit_terms(capacity_mwh: float, action: float) -> tuple[float, float]:
    abs_u = abs(action)
    throughput = abs_u * DELTA_T / capacity_mwh
    if BETA_DEG == 2.0:
        deg_cost = KAPPA_DEG * throughput * throughput
    else:
        deg_cost = KAPPA_DEG * throughput ** BETA_DEG
    return (action * DELTA_T, KAPPA_TX * abs_u * DELTA_T + deg_cost)

def _action_value(battery, soc: float, price: float, action: float, grid_lo: float, grid_step: float, next_values: list[float], continuation_scale: float=1.0) -> float:
    next_soc = _apply_action_to_soc(battery, soc, action)
    n = _OBS_COUNT.get(battery.node, 0)
    if n >= 3:
        mean_residual = _OBS_RESIDUAL_SUM[battery.node] / n
        mean_residual = max(-0.25, min(0.25, mean_residual))
        eff_scale = continuation_scale * (1.0 + mean_residual * 0.4)
    else:
        eff_scale = continuation_scale
    continuation = eff_scale * _interp(next_values, grid_lo, grid_step, next_soc)
    return _step_profit(price, battery.capacity_mwh, action) + continuation

def _compute_node_congestion_probabilities(challenge: 'PolicyView', base_flows: list[list[float]]) -> list[list[float]]:
    num_steps = challenge.num_steps
    num_nodes = challenge.network.num_nodes
    node_probs = [[0.0] * num_nodes for _ in range(num_steps)]
    for t in range(1, num_steps):
        flows = base_flows[t - 1]
        probs_t = node_probs[t]
        for node in range(num_nodes):
            stay_clear = 1.0
            for line in challenge.network.node_incident_lines[node]:
                limit = challenge.network.flow_limits[line]
                if limit <= EPS:
                    continue
                ratio = abs(flows[line]) / (TAU_CONG * limit)
                p_line = ratio ** 10.0
                if p_line >= 1.0:
                    stay_clear = 0.0
                    break
                stay_clear *= max(0.0, 1.0 - p_line)
            probs_t[node] = 1.0 - stay_clear
    return node_probs

def _build_price_distribution(da_price: float, sigma: float, jump_probability: float, tail_index: float, congestion_probability: float, profile: dict) -> list[tuple[float, float]]:
    distribution: list[tuple[float, float]] = []
    no_jump_probability = max(0.0, 1.0 - jump_probability)
    clear_probability = max(0.0, 1.0 - congestion_probability)
    for (xi, xi_weight) in zip(profile['normal_xi_levels'], profile['normal_xi_weights']):
        base_price = _clip_price(da_price * (1.0 + sigma * xi))
        weight = no_jump_probability * clear_probability * xi_weight
        if weight > EPS:
            distribution.append((base_price, weight))
        if congestion_probability > EPS:
            for (zeta, zeta_weight) in zip(profile['zeta_levels'], profile['zeta_weights']):
                weight = no_jump_probability * congestion_probability * xi_weight * zeta_weight
                if weight > EPS:
                    distribution.append((_clip_price(base_price + GAMMA_PRICE * zeta), weight))
    if jump_probability > EPS:
        for (jump_cdf, jump_weight) in zip(profile['jump_cdfs'], profile['jump_weights']):
            jump_add = da_price * (1.0 - jump_cdf) ** (-1.0 / tail_index)
            jump_base = _clip_price(da_price + jump_add)
            weight = jump_probability * clear_probability * jump_weight
            if weight > EPS:
                distribution.append((jump_base, weight))
            if congestion_probability > EPS:
                for (zeta, zeta_weight) in zip(profile['zeta_levels'], profile['zeta_weights']):
                    weight = jump_probability * congestion_probability * jump_weight * zeta_weight
                    if weight > EPS:
                        distribution.append((_clip_price(jump_base + GAMMA_PRICE * zeta), weight))
    total_weight = sum((weight for (_, weight) in distribution))
    if total_weight <= EPS:
        return [(da_price, 1.0)]
    return [(price, weight / total_weight) for (price, weight) in distribution]

def _build_price_distributions(challenge: 'PolicyView', profile: dict, base_flows: list[list[float]]) -> dict[int, list[list[tuple[float, float]]]]:
    (sigma, jump_probability, tail_index) = _infer_market_params(challenge)
    if challenge.num_batteries == 20:
        sigma *= 2.0
    elif challenge.num_batteries > 10:
        sigma *= 1.5
    congestion_probabilities = _compute_node_congestion_probabilities(challenge, base_flows)
    unique_battery_nodes = sorted({battery.node for battery in challenge.batteries})
    distributions: dict[int, list[list[tuple[float, float]]]] = {node: [[] for _ in range(challenge.num_steps)] for node in unique_battery_nodes}
    for node in unique_battery_nodes:
        node_distributions = distributions[node]
        for t in range(challenge.num_steps):
            da_price = challenge.market.day_ahead_prices[t][node]
            distribution = _build_price_distribution(da_price, sigma, jump_probability, tail_index, congestion_probabilities[t][node], profile)
            if profile['collapse_distribution']:
                mean_price = sum((price * weight for (price, weight) in distribution))
                node_distributions[t] = [(mean_price, 1.0)]
            else:
                node_distributions[t] = distribution
    return distributions

def _build_transitions(battery, grid_levels: int) -> tuple[list[float], float, list[list[tuple[int, float]]]]:
    lo = battery.soc_min_mwh
    hi = battery.soc_max_mwh
    if grid_levels <= 1 or hi - lo <= EPS:
        return ([lo], 1.0, [[(0, 0.0)]])
    step = (hi - lo) / (grid_levels - 1)
    grid = [lo + step * i for i in range(grid_levels)]
    transitions: list[list[tuple[int, float]]] = []
    for soc in grid:
        (min_action, max_action) = battery.compute_action_bounds(soc)
        reachable_lo = _apply_action_to_soc(battery, soc, max_action)
        reachable_hi = _apply_action_to_soc(battery, soc, min_action)
        left_idx = max(0, int(math.floor((reachable_lo - lo) / step)) - 1)
        right_idx = min(grid_levels - 1, int(math.ceil((reachable_hi - lo) / step)) + 1)
        seen: dict[int, float] = {}
        for idx in range(left_idx, right_idx + 1):
            action = _action_to_reach_soc(battery, soc, grid[idx])
            if action < min_action - EPS_SOC or action > max_action + EPS_SOC:
                continue
            seen[idx] = max(min_action, min(action, max_action))
        stay_idx = int(round((soc - lo) / step))
        seen[stay_idx] = 0.0
        transitions.append(sorted(seen.items()))
    return (grid, step, transitions)

def _prepare_battery_plan(challenge: 'PolicyView', battery_index: int, price_distributions: dict[int, list[list[tuple[float, float]]]], grid_levels: int, price_shift_t=None) -> dict:
    battery = challenge.batteries[battery_index]
    (grid, step, transitions) = _build_transitions(battery, grid_levels)
    K = len(grid)
    T = challenge.num_steps
    node_distributions = price_distributions[battery.node]
    cap = battery.capacity_mwh
    A_max = max((len(tr) for tr in transitions)) if transitions else 1
    next_idx_arr = np.zeros((K, A_max), dtype=np.int32)
    rev_coeff_arr = np.zeros((K, A_max), dtype=float)
    fixed_cost_arr = np.zeros((K, A_max), dtype=float)
    valid_mask = np.zeros((K, A_max), dtype=bool)
    for (k, btrans) in enumerate(transitions):
        for (a, (ni, action)) in enumerate(btrans):
            (r, fc) = _action_profit_terms(cap, action)
            next_idx_arr[k, a] = ni
            rev_coeff_arr[k, a] = r
            fixed_cost_arr[k, a] = fc
            valid_mask[k, a] = True
    values_arr = np.zeros((T + 1, K), dtype=float)
    NEG_INF = -1e+30
    for t in range(T - 1, -1, -1):
        next_v_at = values_arr[t + 1][next_idx_arr]
        dist = node_distributions[t]
        if not dist:
            continue
        prices = np.fromiter((p for (p, _) in dist), dtype=float, count=len(dist))
        weights = np.fromiter((w for (_, w) in dist), dtype=float, count=len(dist))
        if price_shift_t is not None:
            prices = prices + float(price_shift_t[t])
        score = rev_coeff_arr[None, :, :] * prices[:, None, None] - fixed_cost_arr[None, :, :] + next_v_at[None, :, :]
        score = np.where(valid_mask[None, :, :], score, NEG_INF)
        best = score.max(axis=2)
        values_arr[t] = (best * weights[:, None]).sum(axis=0)
    return {'grid_lo': grid[0], 'grid_step': step, 'grid': grid, 'values': values_arr.tolist()}

def _simulate_plan_action(battery, plan, init_soc, T, mean_prices_node):
    actions = np.zeros(T)
    soc = init_soc
    grid_lo = plan['grid_lo']
    grid_step = plan['grid_step']
    cap = battery.capacity_mwh
    for t in range(T):
        nv = plan['values'][t + 1]
        (min_a, max_a) = battery.compute_action_bounds(soc)
        best_q = -1e+100
        best_a = 0.0
        p = float(mean_prices_node[t])
        for a in (min_a, 0.5 * min_a, 0.0, 0.5 * max_a, max_a):
            (r, fc) = _action_profit_terms(cap, a)
            new_soc = _apply_action_to_soc(battery, soc, a)
            v = _interp(nv, grid_lo, grid_step, new_soc)
            q = r * p - fc + v
            if q > best_q:
                best_q = q
                best_a = a
        actions[t] = best_a
        soc = _apply_action_to_soc(battery, soc, best_a)
    return actions

def _prepare(challenge: 'PolicyView') -> dict:
    profile = _solver_profile(challenge)
    ptdf_array = np.asarray(challenge.network.ptdf, dtype=float)
    base_flows_array = [ptdf_array.dot(np.asarray(injections, dtype=float)) for injections in challenge.exogenous_injections]
    base_flows = [flows.tolist() for flows in base_flows_array]
    price_distributions = _build_price_distributions(challenge, profile, base_flows)
    grid_levels = _grid_levels(challenge)
    battery_sensitivities = [[challenge.network.ptdf[line][battery.node] for line in range(challenge.network.num_lines)] for battery in challenge.batteries]
    battery_sensitivities_array = np.asarray(battery_sensitivities, dtype=float)
    flow_limits_array = np.asarray(challenge.network.flow_limits, dtype=float)
    T = challenge.num_steps
    B = challenge.num_batteries
    L = challenge.network.num_lines
    exog_T = np.asarray(base_flows_array, dtype=float)
    mp = np.zeros((T, challenge.network.num_nodes))
    for n in price_distributions:
        for t in range(T):
            d = price_distributions[n][t]
            if d:
                mp[t, n] = sum((p * w for (p, w) in d))
    plans = [_prepare_battery_plan(challenge, i, price_distributions, grid_levels) for i in range(B)]
    lp = np.zeros((T, L))
    ln = np.zeros((T, L))
    for it in range(5):
        ea = np.zeros((T, B))
        ps = -(lp - ln) @ battery_sensitivities_array.T
        for (b, bat) in enumerate(challenge.batteries):
            ea[:, b] = _simulate_plan_action(bat, plans[b], bat.soc_initial_mwh, T, mp[:, bat.node] + ps[:, b])
        af = exog_T + ea @ battery_sensitivities_array
        st = (0.13 if B >= 40 else 0.1) * 0.6 ** it
        lp = np.maximum(0.0, lp + st * np.maximum(af - flow_limits_array[None, :], 0.0))
        ln = np.maximum(0.0, ln + st * np.maximum(-af - flow_limits_array[None, :], 0.0))
        ps = -(lp - ln) @ battery_sensitivities_array.T
        plans = [_prepare_battery_plan(challenge, b, price_distributions, grid_levels, ps[:, b]) for b in range(B)]
    return {'profile': profile, 'base_flows': base_flows, 'base_flows_array': base_flows_array, 'price_distributions': price_distributions, 'plans': plans, 'battery_sensitivities': battery_sensitivities, 'battery_sensitivities_array': battery_sensitivities_array, 'flow_limits_array': flow_limits_array}

def _get_prepared(challenge: 'PolicyView') -> dict:
    global _CACHE_CHALLENGE, _CACHE_DATA
    if challenge is not _CACHE_CHALLENGE:
        _CACHE_CHALLENGE = challenge
        _CACHE_DATA = _prepare(challenge)
    return _CACHE_DATA

def _candidate_actions(battery, soc: float, bounds: tuple[float, float], plan: dict) -> list[float]:
    (min_action, max_action) = bounds
    if max_action - min_action <= EPS:
        return [0.0]
    lo = plan['grid_lo']
    step = plan['grid_step']
    grid = plan['grid']
    reachable_lo = _apply_action_to_soc(battery, soc, max_action)
    reachable_hi = _apply_action_to_soc(battery, soc, min_action)
    left_idx = max(0, int(math.floor((reachable_lo - lo) / step)) - 1)
    right_idx = min(len(grid) - 1, int(math.ceil((reachable_hi - lo) / step)) + 1)
    seen: dict[int, float] = {}
    for idx in range(left_idx, right_idx + 1):
        action = _action_to_reach_soc(battery, soc, grid[idx])
        if action < min_action - EPS_SOC or action > max_action + EPS_SOC:
            continue
        seen[int(round(action * 10000.0))] = max(min_action, min(action, max_action))
    for action in (min_action, 0.5 * min_action, 0.0, 0.5 * max_action, max_action):
        seen[int(round(action * 10000.0))] = max(min_action, min(action, max_action))
    return list(seen.values())

def _select_diverse_options(scored_options: list[tuple[float, float]], option_limit: int) -> list[tuple[float, float]]:
    positive = []
    negative = []
    zeroish = []
    for (score, action) in scored_options:
        if action > 1e-08:
            positive.append((score, action))
        elif action < -1e-08:
            negative.append((score, action))
        else:
            zeroish.append((score, action))
    positive.sort(reverse=True)
    negative.sort(reverse=True)
    zeroish.sort(reverse=True)
    scored_options.sort(reverse=True)
    selected: list[tuple[float, float]] = []
    seen = set()

    def add_options(options: list[tuple[float, float]], count: int) -> None:
        for (score, action) in options:
            key = int(round(action * 10000.0))
            if key in seen:
                continue
            seen.add(key)
            selected.append((score, action))
            if len(selected) >= option_limit or count <= 1:
                count -= 1
                if count <= 0 or len(selected) >= option_limit:
                    break
            else:
                count -= 1
    add_options(scored_options, 2)
    add_options(positive, 2)
    add_options(negative, 2)
    add_options(zeroish or [(0.0, 0.0)], 1)
    if len(selected) < option_limit:
        add_options(scored_options, option_limit - len(selected))
    selected.sort(reverse=True)
    return selected[:option_limit]

def _most_violated_line_array(flow_limits, flows) -> tuple[int, float, float] | None:
    violations = np.abs(flows) - flow_limits
    mask = violations > EPS_FLOW * flow_limits
    if not bool(np.any(mask)):
        return None
    candidate_lines = np.nonzero(mask)[0]
    line = int(candidate_lines[int(np.argmax(violations[mask]))])
    return (line, float(flows[line]), float(violations[line]))

def _trim_line_violation_array(line: int, signed_flow: float, excess: float, action, score_density, flows, battery_sensitivities) -> bool:
    direction = 1.0 if signed_flow > 0.0 else -1.0
    action_signs = np.where(action > 0.0, 1.0, -1.0)
    relief = direction * battery_sensitivities[:, line] * action_signs
    mask = (np.abs(action) > EPS) & (relief > EPS)
    if not bool(np.any(mask)):
        return False
    candidate_indices = np.nonzero(mask)[0]
    costs = score_density[candidate_indices] / relief[candidate_indices]
    ordered_indices = candidate_indices[np.lexsort((candidate_indices, costs))]
    remaining = excess
    for idx_value in ordered_indices:
        idx = int(idx_value)
        current_action = float(action[idx])
        reducible = abs(current_action)
        delta = min(reducible, remaining / float(relief[idx]))
        if current_action > 0.0:
            new_action = current_action - delta
        else:
            new_action = current_action + delta
        applied_delta = new_action - current_action
        if abs(applied_delta) > EPS:
            flows += battery_sensitivities[idx] * applied_delta
            action[idx] = 0.0 if abs(new_action) <= EPS else new_action
        remaining -= delta * float(relief[idx])
        if remaining <= 1e-09:
            return True
    return remaining <= 1e-09

def _project_to_feasible(challenge: 'PolicyView', desired: list[float], score_density: list[float], base_flows: list[float], battery_sensitivities: list[list[float]], base_flows_array=None, battery_sensitivities_array=None, flow_limits_array=None) -> tuple[list[float], list[float]]:
    action = np.asarray(desired, dtype=float).copy()
    score_density_array = np.asarray(score_density, dtype=float)
    zero_flows = base_flows_array
    flows = zero_flows + action.dot(battery_sensitivities_array)
    for _ in range(MAX_FLOW_ADJUST_ITERS):
        violation = _most_violated_line_array(flow_limits_array, flows)
        if violation is None:
            return (action.tolist(), flows.tolist())
        (line, flow, excess) = violation
        if not _trim_line_violation_array(line, flow, excess, action, score_density_array, flows, battery_sensitivities_array):
            break
    if _most_violated_line_array(flow_limits_array, zero_flows) is not None:
        raise ValueError('Grid is infeasible even with zero battery actions')
    delta_flows = flows - zero_flows
    low_alpha = 0.0
    high_alpha = 1.0
    low_flows = zero_flows
    for _ in range(32):
        mid_alpha = 0.5 * (low_alpha + high_alpha)
        mid_flows = zero_flows + mid_alpha * delta_flows
        if _most_violated_line_array(flow_limits_array, mid_flows) is None:
            low_alpha = mid_alpha
            low_flows = mid_flows
        else:
            high_alpha = mid_alpha
    return ((low_alpha * action).tolist(), low_flows.tolist())

def _dual_select_actions(challenge: 'PolicyView', option_sets: list[list[tuple[float, float]]], base_flows: list[float], battery_sensitivities: list[list[float]], profile: dict, deadline: float | None=None, base_flows_array=None, battery_sensitivities_array=None, flow_limits_array=None, opt_scores_arr=None, opt_actions_arr=None) -> list[float]:
    num_lines = challenge.network.num_lines
    num_batteries = challenge.num_batteries
    zero_flows = base_flows_array
    dual_up = np.zeros(num_lines, dtype=float)
    dual_down = np.zeros(num_lines, dtype=float)
    violation_tolerance = EPS_FLOW * flow_limits_array
    best_feasible_action = None
    best_feasible_score = -1e+100
    best_infeasible_action = [0.0] * num_batteries
    best_infeasible_metric = float('inf')
    best_infeasible_score = -1e+100
    u_running_sum = np.zeros(num_batteries, dtype=float)
    iters_used = 0
    warmup = max(1, profile['dual_iters'] // 4)
    use_vec = opt_scores_arr is not None and opt_actions_arr is not None
    arange_b = np.arange(num_batteries) if use_vec else None
    consecutive_feasible = 0
    for dual_iter in range(profile['dual_iters']):
        if deadline is not None and time.monotonic() >= deadline:
            break
        battery_penalty = battery_sensitivities_array.dot(dual_up - dual_down)
        if use_vec:
            penalized_arr = opt_scores_arr - battery_penalty[:, None] * opt_actions_arr
            best_idx = penalized_arr.argmax(axis=1)
            action_array = opt_actions_arr[arange_b, best_idx]
            raw_score = float(opt_scores_arr[arange_b, best_idx].sum())
        else:
            action = [0.0] * num_batteries
            raw_score = 0.0
            for idx in range(num_batteries):
                penalty = float(battery_penalty[idx])
                best_penalized = -1e+100
                best_action = 0.0
                best_score = -1e+100
                for (score, candidate_action) in option_sets[idx]:
                    penalized = score - penalty * candidate_action
                    if penalized > best_penalized:
                        best_penalized = penalized
                        best_action = candidate_action
                        best_score = score
                action[idx] = best_action
                raw_score += best_score
            action_array = np.asarray(action, dtype=float)
        if dual_iter >= warmup:
            u_running_sum += action_array
            iters_used += 1
        flows = zero_flows + action_array.dot(battery_sensitivities_array)
        over = np.maximum(flows - flow_limits_array, 0.0)
        under = np.maximum(-flows - flow_limits_array, 0.0)
        step_size = profile['dual_base_step'] / math.sqrt(dual_iter + 1.0)
        dual_up = np.maximum(0.0, dual_up + step_size * over)
        dual_down = np.maximum(0.0, dual_down + step_size * under)
        total_violation = float(np.sum(over + under))
        feasible = not bool(np.any((over > violation_tolerance) | (under > violation_tolerance)))
        if feasible:
            if raw_score > best_feasible_score:
                best_feasible_score = raw_score
                best_feasible_action = action_array.tolist()
            consecutive_feasible += 1
            if consecutive_feasible >= 5 and dual_iter >= warmup:
                break
        else:
            consecutive_feasible = 0
            if total_violation < best_infeasible_metric - 1e-09 or (abs(total_violation - best_infeasible_metric) <= 1e-09 and raw_score > best_infeasible_score):
                best_infeasible_metric = total_violation
                best_infeasible_score = raw_score
                best_infeasible_action = action_array.tolist()
    avg_action = (u_running_sum / iters_used).tolist() if iters_used > 0 else None
    if not profile.get('primal_avg', True):
        avg_action = None
    if best_feasible_action is not None:
        return (best_feasible_action, avg_action)
    return (best_infeasible_action, avg_action)

def _greedy_refill(challenge: 'PolicyView', state: 'State', action: list[float], flows: list[float], option_sets: list[list[tuple[float, float]]], current_scores: list[float], plans: list[dict], battery_sensitivities: list[list[float]], profile: dict, continuation_scale: float, deadline: float | None=None) -> list[float]:
    action = list(action)
    flows = list(flows)
    num_lines = challenge.network.num_lines
    flow_limits = challenge.network.flow_limits
    for _ in range(profile['refill_passes']):
        if deadline is not None and time.monotonic() >= deadline:
            break
        opportunities = []
        for (idx, battery) in enumerate(challenge.batteries):
            base_action = action[idx]
            base_score = current_scores[idx]
            for (target_score, target_action) in option_sets[idx]:
                delta = target_action - base_action
                gain = target_score - base_score
                if abs(delta) <= 1e-08 or gain <= 1e-09:
                    continue
                opportunities.append((gain / abs(delta), gain, idx, target_action))
        if not opportunities:
            break
        opportunities.sort(reverse=True)
        improved = False
        for (_, _, idx, target_action) in opportunities:
            if deadline is not None and time.monotonic() >= deadline:
                break
            battery = challenge.batteries[idx]
            plan = plans[idx]
            next_values = plan['values'][state.time_step + 1]
            grid_lo = plan['grid_lo']
            grid_step = plan['grid_step']
            price = state.rt_prices[battery.node]
            base_action = action[idx]
            delta = target_action - base_action
            if abs(delta) <= 1e-08:
                continue
            sensitivity = battery_sensitivities[idx]
            alpha = 1.0
            for line in range(num_lines):
                d_flow = sensitivity[line] * delta
                if d_flow > EPS:
                    alpha = min(alpha, (flow_limits[line] - flows[line]) / d_flow)
                elif d_flow < -EPS:
                    alpha = min(alpha, (-flow_limits[line] - flows[line]) / d_flow)
                if alpha <= 0.0:
                    break
            alpha = max(0.0, min(1.0, alpha))
            if alpha <= 1e-09:
                continue
            candidate_action = target_action if alpha >= 1.0 - 1e-09 else base_action + alpha * delta
            candidate_score = _action_value(battery, state.socs[idx], price, candidate_action, grid_lo, grid_step, next_values, continuation_scale)
            if candidate_score <= current_scores[idx] + 1e-09:
                continue
            applied_delta = candidate_action - base_action
            for line in range(num_lines):
                flows[line] += sensitivity[line] * applied_delta
            action[idx] = candidate_action
            current_scores[idx] = candidate_score
            improved = True
        if not improved:
            break
    return action

def _single_battery_local_search(challenge: 'PolicyView', state: 'State', action: list[float], flows: list[float], option_sets: list[list[tuple[float, float]]], current_scores: list[float], battery_sensitivities: list[list[float]], profile: dict, deadline: float | None=None) -> tuple[list[float], list[float]]:
    action = list(action)
    flows = list(flows)
    for _ in range(profile['local_search_passes']):
        if deadline is not None and time.monotonic() >= deadline:
            break
        improved = False
        for idx in range(challenge.num_batteries):
            if deadline is not None and time.monotonic() >= deadline:
                return (action, flows)
            base_action = action[idx]
            base_score = current_scores[idx]
            sensitivity = battery_sensitivities[idx]
            best_gain = 0.0
            best_action = base_action
            for (score, candidate_action) in option_sets[idx]:
                delta = candidate_action - base_action
                if abs(delta) <= 1e-08 or score <= base_score + 1e-09:
                    continue
                feasible = True
                for (line, flow) in enumerate(flows):
                    new_flow = flow + sensitivity[line] * delta
                    if abs(new_flow) > challenge.network.flow_limits[line] * (1.0 + EPS_FLOW):
                        feasible = False
                        break
                if feasible and score - base_score > best_gain:
                    best_gain = score - base_score
                    best_action = candidate_action
            if best_gain > 1e-09:
                delta = best_action - base_action
                for line in range(challenge.network.num_lines):
                    flows[line] += sensitivity[line] * delta
                action[idx] = best_action
                current_scores[idx] += best_gain
                improved = True
        if not improved:
            break
    return (action, flows)

def _pair_local_search(challenge: 'PolicyView', state: 'State', action: list[float], flows: list[float], option_sets: list[list[tuple[float, float]]], current_scores: list[float], battery_sensitivities: list[list[float]], profile: dict, deadline: float | None=None) -> tuple[list[float], list[float]]:
    if profile['pair_search_passes'] <= 0 or profile['pair_battery_limit'] <= 1 or profile['pair_option_limit'] <= 0:
        return (list(action), list(flows))
    action = list(action)
    flows = list(flows)
    threshold = profile.get('pair_tight_threshold')
    if threshold is not None:
        tight = 0.0
        for (flow, limit) in zip(flows, challenge.network.flow_limits):
            ratio = abs(flow) / limit
            if ratio > tight:
                tight = ratio
        if tight < threshold:
            return (action, flows)
    num_batteries = challenge.num_batteries
    num_lines = challenge.network.num_lines
    flow_limits = challenge.network.flow_limits
    flow_margins = [limit * (1.0 + EPS_FLOW) for limit in flow_limits]
    pair_battery_limit = profile['pair_battery_limit']
    pair_option_limit = profile['pair_option_limit']
    use_all_batteries = pair_battery_limit >= num_batteries
    for _ in range(profile['pair_search_passes']):
        if deadline is not None and time.monotonic() >= deadline:
            break
        active_threshold = profile.get('pair_active_threshold', 0.0)
        active_lines = [line for (line, flow) in enumerate(flows) if abs(flow) > flow_limits[line] * active_threshold]
        active_line_set = set(active_lines)
        inactive_lines = [line for line in range(num_lines) if line not in active_line_set]
        move_sets = []
        ranked = [] if not use_all_batteries else None
        for idx in range(num_batteries):
            if deadline is not None and time.monotonic() >= deadline:
                return (action, flows)
            best_gain = 0.0
            moves = []
            base_action = action[idx]
            base_score = current_scores[idx]
            for (score, candidate_action) in option_sets[idx][:pair_option_limit]:
                delta = candidate_action - base_action
                if abs(delta) <= 1e-08:
                    continue
                gain = score - current_scores[idx]
                moves.append((gain, candidate_action, score, delta))
                if gain > best_gain:
                    best_gain = gain
            move_sets.append(moves)
            if ranked is not None and best_gain > 1e-09:
                ranked.append((best_gain, idx))
        if use_all_batteries:
            candidate_indices = range(num_batteries)
        else:
            if len(ranked) < 2:
                break
            ranked.sort(reverse=True)
            candidate_indices = [idx for (_, idx) in ranked[:pair_battery_limit]]
        if len(candidate_indices) < 2:
            break
        best_gain = 0.0
        best_move = None
        for left_pos in range(len(candidate_indices)):
            if deadline is not None and time.monotonic() >= deadline:
                return (action, flows)
            i = candidate_indices[left_pos]
            sens_i = battery_sensitivities[i]
            base_action_i = action[i]
            moves_i = move_sets[i]
            if not moves_i:
                continue
            for right_pos in range(left_pos + 1, len(candidate_indices)):
                j = candidate_indices[right_pos]
                sens_j = battery_sensitivities[j]
                base_action_j = action[j]
                moves_j = move_sets[j]
                if not moves_j:
                    continue
                for (gain_i, candidate_i, score_i, delta_i) in moves_i:
                    for (gain_j, candidate_j, score_j, delta_j) in moves_j:
                        total_gain = gain_i + gain_j
                        if total_gain <= best_gain + 1e-09:
                            continue
                        feasible = True
                        for line in active_lines:
                            flow = flows[line]
                            new_flow = flow + sens_i[line] * delta_i + sens_j[line] * delta_j
                            if abs(new_flow) > flow_margins[line]:
                                feasible = False
                                break
                        if feasible:
                            for line in inactive_lines:
                                flow = flows[line]
                                new_flow = flow + sens_i[line] * delta_i + sens_j[line] * delta_j
                                if abs(new_flow) > flow_margins[line]:
                                    feasible = False
                                    break
                        if feasible:
                            best_gain = total_gain
                            best_move = (i, candidate_i, score_i, j, candidate_j, score_j)
        if best_move is None:
            break
        (i, candidate_i, score_i, j, candidate_j, score_j) = best_move
        delta_i = candidate_i - action[i]
        delta_j = candidate_j - action[j]
        sens_i = battery_sensitivities[i]
        sens_j = battery_sensitivities[j]
        for line in range(num_lines):
            flows[line] += sens_i[line] * delta_i + sens_j[line] * delta_j
        action[i] = candidate_i
        action[j] = candidate_j
        current_scores[i] = score_i
        current_scores[j] = score_j
    return (action, flows)

def _refine_candidate(challenge: 'PolicyView', state: 'State', desired: list[float], score_density: list[float], option_sets: list[list[tuple[float, float]]], plans: list[dict], base_flows: list[float], battery_sensitivities: list[list[float]], profile: dict, deadline: float | None=None, base_flows_array=None, battery_sensitivities_array=None, flow_limits_array=None) -> tuple[list[float], float]:
    continuation_scale = profile.get('continuation_scale', 1.0)
    (projected, flows) = _project_to_feasible(challenge, desired, score_density, base_flows, battery_sensitivities, base_flows_array, battery_sensitivities_array, flow_limits_array)
    current_scores = [0.0] * challenge.num_batteries
    for (idx, battery) in enumerate(challenge.batteries):
        plan = plans[idx]
        current_scores[idx] = _action_value(battery, state.socs[idx], state.rt_prices[battery.node], projected[idx], plan['grid_lo'], plan['grid_step'], plan['values'][state.time_step + 1], continuation_scale)
    (projected, flows) = _single_battery_local_search(challenge, state, projected, flows, option_sets, current_scores, battery_sensitivities, profile, deadline)
    (projected, flows) = _pair_local_search(challenge, state, projected, flows, option_sets, current_scores, battery_sensitivities, profile, deadline)
    projected = _greedy_refill(challenge, state, projected, flows, option_sets, current_scores, plans, battery_sensitivities, profile, continuation_scale, deadline)
    return (projected, sum(current_scores))

def policy(challenge: 'PolicyView', state: 'State') -> list[float]:
    step_start = time.monotonic()
    _update_observations(challenge, state)
    prepared = _get_prepared(challenge)
    profile = prepared['profile']
    continuation_scale = profile.get('continuation_scale', 1.0)
    deadline = step_start + profile['step_time_budget']
    base_flows = prepared['base_flows'][state.time_step]
    base_flows_array = prepared['base_flows_array'][state.time_step]
    plans = prepared['plans']
    battery_sensitivities = prepared['battery_sensitivities']
    battery_sensitivities_array = prepared['battery_sensitivities_array']
    flow_limits_array = prepared['flow_limits_array']
    score_density = [MIN_SCORE_DENSITY] * challenge.num_batteries
    independent_desired = [0.0] * challenge.num_batteries
    option_sets: list[list[tuple[float, float]]] = []
    for (idx, battery) in enumerate(challenge.batteries):
        plan = plans[idx]
        next_values = plan['values'][state.time_step + 1]
        grid_lo = plan['grid_lo']
        grid_step = plan['grid_step']
        soc = state.socs[idx]
        bounds = state.action_bounds[idx]
        price = state.rt_prices[battery.node]
        scored_options = []
        for action in _candidate_actions(battery, soc, bounds, plan):
            score = _action_value(battery, soc, price, action, grid_lo, grid_step, next_values, continuation_scale)
            scored_options.append((score, action))
        trimmed_options = _select_diverse_options(scored_options, profile['option_limit'])
        (best_score, best_action) = trimmed_options[0]
        independent_desired[idx] = best_action
        option_sets.append(trimmed_options)
        fallback_score = best_score
        fallback_action = best_action
        for (score, action) in trimmed_options[1:]:
            if abs(action - best_action) > 1e-08:
                fallback_score = score
                fallback_action = action
                break
        delta_action = abs(best_action - fallback_action)
        if delta_action > 1e-08 and best_score > fallback_score + 1e-09:
            score_density[idx] = max((best_score - fallback_score) / delta_action, MIN_SCORE_DENSITY)
    opt_limit = profile['option_limit']
    num_batt = challenge.num_batteries
    opt_scores_arr = np.full((num_batt, opt_limit), -1e100, dtype=float)
    opt_actions_arr = np.zeros((num_batt, opt_limit), dtype=float)
    for b, opts in enumerate(option_sets):
        for o, (s, a) in enumerate(opts):
            opt_scores_arr[b, o] = s
            opt_actions_arr[b, o] = a
    (best_action, best_score) = _refine_candidate(challenge, state, independent_desired, score_density, option_sets, plans, base_flows, battery_sensitivities, profile, deadline=deadline, base_flows_array=base_flows_array, battery_sensitivities_array=battery_sensitivities_array, flow_limits_array=flow_limits_array)
    if profile['dual_iters'] > 0 and time.monotonic() < deadline:
        independent_flows = base_flows_array + np.asarray(independent_desired, dtype=float).dot(battery_sensitivities_array)
        if _most_violated_line_array(flow_limits_array, independent_flows) is not None:
            seen_dual_actions = set()
            for dual_base_step in profile.get('dual_base_steps', (profile['dual_base_step'],)):
                if time.monotonic() >= deadline:
                    break
                dual_profile = profile
                if dual_base_step != profile['dual_base_step']:
                    dual_profile = dict(profile)
                    dual_profile['dual_base_step'] = dual_base_step
                (dual_desired, dual_avg) = _dual_select_actions(challenge, option_sets, base_flows, battery_sensitivities, dual_profile, deadline=deadline, base_flows_array=base_flows_array, battery_sensitivities_array=battery_sensitivities_array, flow_limits_array=flow_limits_array, opt_scores_arr=opt_scores_arr, opt_actions_arr=opt_actions_arr)
                dual_candidates = [dual_desired]
                if dual_avg is not None:
                    dual_candidates.append(dual_avg)
                for dual_candidate in dual_candidates:
                    dual_key = tuple((int(round(value * 10000.0)) for value in dual_candidate))
                    if dual_key in seen_dual_actions or not any((abs(a - b) > 1e-08 for (a, b) in zip(independent_desired, dual_candidate))):
                        continue
                    seen_dual_actions.add(dual_key)
                    (dual_action, dual_score) = _refine_candidate(challenge, state, dual_candidate, score_density, option_sets, plans, base_flows, battery_sensitivities, profile, deadline=deadline, base_flows_array=base_flows_array, battery_sensitivities_array=battery_sensitivities_array, flow_limits_array=flow_limits_array)
                    if dual_score > best_score:
                        best_action = dual_action
                        best_score = dual_score
    for (idx, bounds) in enumerate(state.action_bounds):
        (min_action, max_action) = bounds
        action = max(min_action, min(best_action[idx], max_action))
        best_action[idx] = 0.0 if abs(action) < 1e-08 else action
    return best_action
