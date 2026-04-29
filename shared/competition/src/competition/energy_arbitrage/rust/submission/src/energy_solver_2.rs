use eval::energy_arbitrage::{constants, Challenge, Solution, State};
use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

#[derive(Serialize, Deserialize)]
pub struct Hyperparameters {}

pub fn help() {
    println!("Validator-safe rolling-horizon Energy Arbitrage solver.");
}

pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    _hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    let solution = challenge.grid_optimize(&policy)?;
    save_solution(&solution)?;
    Ok(())
}

const MAX_FLOW_ADJUST_ITERS: usize = 64;
const GLOBAL_SCALE_BSEARCH_ITERS: usize = 32;
const EPS: f64 = 1e-12;
const LOOKAHEAD_STEPS: usize = 24;
const LONG_LOOKAHEAD_STEPS: usize = 48;
const MAX_PRICE_SAMPLES: usize = 48;
const MIN_ABS_EDGE: f64 = 0.75;

#[derive(Clone, Copy)]
struct Violation {
    line: usize,
    flow: f64,
    amount: f64,
}

fn compute_flows(challenge: &Challenge, state: &State, action: &[f64]) -> Vec<f64> {
    let injections = challenge.compute_total_injections(state, action);
    (0..challenge.network.num_lines)
        .map(|l| {
            (0..challenge.network.num_nodes)
                .map(|k| challenge.network.ptdf[l][k] * injections[k])
                .sum::<f64>()
        })
        .collect()
}

fn most_violated_line(challenge: &Challenge, flows: &[f64]) -> Option<Violation> {
    let mut best: Option<Violation> = None;
    for (l, &flow) in flows.iter().enumerate() {
        let limit = challenge.network.flow_limits[l];
        let violation = flow.abs() - limit;
        if violation > constants::EPS_FLOW * limit {
            let candidate = Violation {
                line: l,
                flow,
                amount: violation,
            };
            match best {
                Some(current) if candidate.amount <= current.amount => {}
                _ => best = Some(candidate),
            }
        }
    }
    best
}

fn is_flow_feasible(challenge: &Challenge, state: &State, action: &[f64]) -> bool {
    let flows = compute_flows(challenge, state, action);
    most_violated_line(challenge, &flows).is_none()
}

fn soften_most_violated_line(
    challenge: &Challenge,
    violation: Violation,
    action: &mut [f64],
) -> bool {
    let line = violation.line;
    let signed_direction = violation.flow.signum();
    if signed_direction.abs() <= EPS {
        return false;
    }

    let mut worsening_indices = Vec::new();
    let mut worsening_strength = 0.0;
    for (i, battery) in challenge.batteries.iter().enumerate() {
        let contribution = challenge.network.ptdf[line][battery.node] * action[i];
        let signed_contribution = signed_direction * contribution;
        if signed_contribution > EPS {
            worsening_strength += signed_contribution;
            worsening_indices.push(i);
        }
    }

    if worsening_indices.is_empty() || worsening_strength <= EPS {
        return false;
    }

    let keep = (1.0 - violation.amount / worsening_strength).clamp(0.0, 1.0);
    if (1.0 - keep).abs() <= EPS {
        return false;
    }
    for i in worsening_indices {
        action[i] *= keep;
    }
    true
}

fn enforce_flow_feasibility(
    challenge: &Challenge,
    state: &State,
    mut action: Vec<f64>,
) -> Result<Vec<f64>> {
    for _ in 0..MAX_FLOW_ADJUST_ITERS {
        let flows = compute_flows(challenge, state, &action);
        let Some(violation) = most_violated_line(challenge, &flows) else {
            return Ok(action);
        };
        if !soften_most_violated_line(challenge, violation, &mut action) {
            break;
        }
    }

    if is_flow_feasible(challenge, state, &action) {
        return Ok(action);
    }

    let zero = vec![0.0; action.len()];
    if !is_flow_feasible(challenge, state, &zero) {
        return Err(anyhow!(
            "Baseline fallback failed: grid is infeasible even with zero battery actions"
        ));
    }

    let base = action;
    let mut low = 0.0;
    let mut high = 1.0;
    for _ in 0..GLOBAL_SCALE_BSEARCH_ITERS {
        let mid = 0.5 * (low + high);
        let scaled: Vec<f64> = base.iter().map(|u| mid * u).collect();
        if is_flow_feasible(challenge, state, &scaled) {
            low = mid;
        } else {
            high = mid;
        }
    }
    Ok(base.into_iter().map(|u| low * u).collect())
}

fn clip_to_bounds(action: Vec<f64>, state: &State) -> Vec<f64> {
    action
        .into_iter()
        .zip(state.action_bounds.iter())
        .map(|(u, &(lo, hi))| u.clamp(lo, hi))
        .collect()
}

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f64>() / values.len() as f64
    }
}

fn percentile(sorted_values: &[f64], q: f64) -> f64 {
    if sorted_values.is_empty() {
        return 0.0;
    }
    let idx = ((sorted_values.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
    sorted_values[idx]
}

fn future_prices(challenge: &Challenge, node: usize, time_step: usize, horizon: usize) -> Vec<f64> {
    let end_step = (time_step + 1 + horizon).min(challenge.num_steps);
    let mut values: Vec<f64> = (time_step + 1..end_step)
        .map(|t| challenge.market.day_ahead_prices[t][node])
        .collect();
    if values.len() > MAX_PRICE_SAMPLES {
        let stride = (values.len() / MAX_PRICE_SAMPLES).max(1);
        values = values.into_iter().step_by(stride).take(MAX_PRICE_SAMPLES).collect();
    }
    values
}

fn network_headroom_factor(challenge: &Challenge, state: &State) -> f64 {
    let mut injections = vec![0.0; challenge.network.num_nodes];
    for i in 0..challenge.network.num_nodes {
        if i != challenge.network.slack_bus {
            injections[i] = state.exogenous_injections[i];
        }
    }
    let total: f64 = (0..challenge.network.num_nodes)
        .filter(|&i| i != challenge.network.slack_bus)
        .map(|i| injections[i])
        .sum();
    injections[challenge.network.slack_bus] = -total;

    let mut max_loading: f64 = 0.0;
    for l in 0..challenge.network.num_lines {
        let flow: f64 = (0..challenge.network.num_nodes)
            .map(|k| challenge.network.ptdf[l][k] * injections[k])
            .sum();
        let limit = challenge.network.flow_limits[l].max(EPS);
        max_loading = max_loading.max(flow.abs() / limit);
    }

    if max_loading < 0.70 {
        1.0
    } else if max_loading < 0.90 {
        0.85
    } else {
        0.65
    }
}

fn scale_if_step_loss_is_large(challenge: &Challenge, state: &State, action: Vec<f64>) -> Vec<f64> {
    let profit = challenge.compute_profit(state, &action);
    if profit >= 0.0 {
        return action;
    }

    let budget = 25.0_f64.max(0.12 * state.total_profit.max(0.0));
    if -profit <= budget {
        return action;
    }

    let base = action;
    let mut low = 0.0;
    let mut high = 1.0;
    for _ in 0..28 {
        let mid = 0.5 * (low + high);
        let candidate: Vec<f64> = base.iter().map(|u| mid * u).collect();
        if -challenge.compute_profit(state, &candidate) <= budget {
            low = mid;
        } else {
            high = mid;
        }
    }
    base.into_iter().map(|u| low * u).collect()
}

fn baseline_greedy_action(challenge: &Challenge, state: &State) -> Result<Vec<f64>> {
    let time_step = state.time_step;
    let horizon = 12;
    let mut action = vec![0.0; challenge.num_batteries];
    let da_prices = &challenge.market.day_ahead_prices;
    let current_da = da_prices[time_step][0];
    let end_step = (time_step + horizon).min(challenge.num_steps);

    let future: Vec<f64> = (time_step + 1..end_step).map(|t| da_prices[t][0]).collect();
    let future_avg = if future.is_empty() { current_da } else { mean(&future) };

    let mut future_congestion_risk = 0.0;
    for t in time_step + 1..end_step {
        let net_load: f64 = challenge.exogenous_injections[t].iter().sum();
        if net_load > 100.0 {
            future_congestion_risk += 1.0;
        }
    }

    let threshold_adjust = future_congestion_risk * 2.0;
    for i in 0..challenge.num_batteries {
        let (min_bound, max_bound) = state.action_bounds[i];
        if current_da < future_avg - 5.0 - threshold_adjust {
            action[i] = min_bound;
        } else if current_da > future_avg + 5.0 + threshold_adjust {
            action[i] = max_bound;
        }
    }

    enforce_flow_feasibility(challenge, state, clip_to_bounds(action, state))
}

pub fn policy(challenge: &Challenge, state: &State) -> Result<Vec<f64>> {
    let time_step = state.time_step;
    if time_step >= challenge.num_steps {
        return Ok(vec![0.0; challenge.num_batteries]);
    }

    if challenge.network.num_nodes <= 20 && challenge.num_batteries <= 10 {
        return baseline_greedy_action(challenge, state);
    }

    let mut action = vec![0.0; challenge.num_batteries];
    let headroom_factor = network_headroom_factor(challenge, state);

    for (i, battery) in challenge.batteries.iter().enumerate() {
        let (min_bound, max_bound) = state.action_bounds[i];
        if min_bound >= -EPS && max_bound <= EPS {
            continue;
        }

        let node = battery.node;
        let current_rt = state.rt_prices[node];
        let current_da = challenge.market.day_ahead_prices[time_step][node];
        let short = {
            let mut values = future_prices(challenge, node, time_step, LOOKAHEAD_STEPS);
            values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            values
        };
        let long = {
            let mut values = future_prices(challenge, node, time_step, LONG_LOOKAHEAD_STEPS);
            values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            values
        };
        let fallback;
        let future: &[f64] = if !long.is_empty() {
            &long
        } else if !short.is_empty() {
            &short
        } else {
            fallback = vec![current_da];
            &fallback
        };

        let future_mean = if future.is_empty() { current_da } else { mean(future) };
        let future_low = percentile(future, 0.20).min(future_mean);
        let future_high = percentile(future, 0.80).max(future_mean);
        let short_mean = if short.is_empty() { future_mean } else { mean(&short) };
        let round_trip_eff = battery.efficiency_charge * battery.efficiency_discharge;
        let marginal_deg = constants::KAPPA_DEG * constants::DELTA_T / battery.capacity_mwh.max(EPS);
        let friction = constants::KAPPA_TX + marginal_deg + MIN_ABS_EDGE;

        let mut charge_edge = round_trip_eff * future_high.max(short_mean) - current_rt - friction;
        let mut discharge_edge = current_rt - (future_low.min(short_mean) / round_trip_eff.max(EPS)) - friction;

        if current_rt < -constants::KAPPA_TX {
            charge_edge += current_rt.abs() * 0.50;
        }
        if current_rt > future_high.max(current_da) + 2.0 {
            discharge_edge += current_rt - future_high.max(current_da);
        }

        let soc_span = (battery.soc_max_mwh - battery.soc_min_mwh).max(EPS);
        let soc_frac = (state.socs[i] - battery.soc_min_mwh) / soc_span;
        let reserve = (0.18 + 0.0015 * (future_high - future_low).max(0.0)).clamp(0.10, 0.35);

        if discharge_edge > charge_edge && discharge_edge > 0.0 && soc_frac > reserve {
            let strength = (discharge_edge / 16.0).min(1.0);
            action[i] = max_bound * strength.max(0.25);
        } else if charge_edge > 0.0 && soc_frac < 1.0 - reserve {
            let strength = (charge_edge / 16.0).min(1.0);
            action[i] = min_bound * strength.max(0.25);
        } else {
            action[i] = 0.0;
        }
    }

    let action: Vec<f64> = clip_to_bounds(action, state)
        .into_iter()
        .map(|u| u * headroom_factor)
        .collect();
    let action = enforce_flow_feasibility(challenge, state, action)?;
    Ok(scale_if_step_loss_is_large(
        challenge,
        state,
        clip_to_bounds(action, state),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eval::energy_arbitrage::{Challenge, State, Track, Scenario};

    #[test]
    fn verify_future_knowledge() {
        let seed = [42u8; 32];
        let challenge = Challenge::generate_instance(&seed, &Track { s: Scenario::BASELINE }).unwrap();

        let policy = |c: &Challenge, s: &State| -> Result<Vec<f64>> {
            let from_challenge = &c.exogenous_injections[s.time_step];
            let from_state = &s.exogenous_injections;

            assert_eq!(from_challenge.len(), from_state.len());
            for (a, b) in from_challenge.iter().zip(from_state.iter()) {
                assert!((a - b).abs() < 1e-9, "Mismatch at step {}", s.time_step);
            }

            if s.time_step == 0 {
                let last_step_injections = &c.exogenous_injections[c.num_steps - 1];
                println!("I can see the future! Step {}: {:?}", c.num_steps - 1, last_step_injections);
            }

            Ok(vec![0.0; c.num_batteries])
        };

        let _ = challenge.grid_optimize(&policy);
    }
}
