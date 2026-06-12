"""Bid-level safety guards shared by CPU and GPU bidding paths."""

from typing import Any, Dict, Tuple


def estimate_market_cpa_proxy_from_state(state: Any) -> float:
    """Estimate cost/value pressure from trajectory state history."""
    if state is None:
        return 0.0
    try:
        recent_cost = float(state[8]) if len(state) > 8 else 0.0
        recent_value = float(state[9]) if len(state) > 9 else 0.0
        avg_cost = float(state[4]) if len(state) > 4 else 0.0
        avg_value = float(state[5]) if len(state) > 5 else 0.0
    except (TypeError, ValueError, IndexError):
        return 0.0

    cost = recent_cost if recent_cost > 0.0 else avg_cost
    value = recent_value if recent_value > 1e-10 else avg_value
    if cost <= 0.0 or value <= 1e-10:
        return 0.0
    return cost / (value + 1e-10)


def build_cpa_bid_guard_config(config: Any) -> Dict[str, float]:
    """Extract CPA bid-guard settings from a training config object."""
    return {
        "enabled": bool(getattr(config, "enable_cpa_aware_bid_guard", True)),
        "hard_ratio": float(getattr(config, "cpa_guard_hard_ratio", 1.0)),
        "soft_ratio": float(getattr(config, "cpa_guard_soft_ratio", 1.05)),
        "safe_ratio": float(getattr(config, "cpa_guard_safe_ratio", 1.20)),
        "mild_beta_cap": float(getattr(config, "cpa_guard_mild_beta_cap", 0.10)),
        "min_lambda_scale": float(getattr(config, "cpa_guard_min_lambda_scale", 0.50)),
        "min_value": float(getattr(config, "cpa_guard_min_value", 1e-6)),
        "spendout_boost_enabled": bool(getattr(config, "enable_advertiser_spendout_boost", False)),
        "spendout_boost_safe_ratio": float(getattr(config, "spendout_boost_safe_ratio", 1.20)),
        "spendout_boost_mild_ratio": float(getattr(config, "spendout_boost_mild_ratio", 1.10)),
        "spendout_boost_min_gap": float(getattr(config, "spendout_boost_min_gap", 0.20)),
        "spendout_boost_high_gap": float(getattr(config, "spendout_boost_high_gap", 0.35)),
        "spendout_boost_late_timeleft": float(getattr(config, "spendout_boost_late_timeleft", 0.25)),
        "spendout_boost_late_gap": float(getattr(config, "spendout_boost_late_gap", 0.10)),
        "spendout_boost_safe_beta": float(getattr(config, "spendout_boost_safe_beta", 0.30)),
        "spendout_boost_high_safe_beta": float(getattr(config, "spendout_boost_high_safe_beta", 0.40)),
        "spendout_boost_late_safe_beta": float(getattr(config, "spendout_boost_late_safe_beta", 0.50)),
        "spendout_boost_mild_beta": float(getattr(config, "spendout_boost_mild_beta", 0.10)),
        "spendout_boost_max_beta": float(getattr(config, "spendout_boost_max_beta", 0.55)),
        "spendout_boost_use_candidate_multiplier": bool(
            getattr(config, "spendout_boost_use_candidate_multiplier", False)
        ),
        "spendout_boost_safe_multiplier": float(getattr(config, "spendout_boost_safe_multiplier", 1.50)),
        "spendout_boost_high_multiplier": float(getattr(config, "spendout_boost_high_multiplier", 2.00)),
        "spendout_boost_extreme_gap": float(getattr(config, "spendout_boost_extreme_gap", 0.45)),
        "spendout_boost_extreme_multiplier": float(getattr(config, "spendout_boost_extreme_multiplier", 3.00)),
        "spendout_boost_late_multiplier": float(getattr(config, "spendout_boost_late_multiplier", 2.50)),
        "spendout_boost_mild_multiplier": float(getattr(config, "spendout_boost_mild_multiplier", 1.20)),
        "spendout_boost_max_multiplier": float(getattr(config, "spendout_boost_max_multiplier", 3.00)),
        "spendout_boost_min_history_value_for_multiplier": float(
            getattr(config, "spendout_boost_min_history_value_for_multiplier", 0.0)
        ),
        "spendout_boost_cpa_reserve_ratio": float(getattr(config, "spendout_boost_cpa_reserve_ratio", 1.0)),
        "spendout_boost_safety_slope": float(getattr(config, "spendout_boost_safety_slope", 0.0)),
        "spendout_boost_min_value_advantage": float(
            getattr(config, "spendout_boost_min_value_advantage", 0.0)
        ),
        "spendout_boost_max_value_advantage": float(
            getattr(config, "spendout_boost_max_value_advantage", 0.0)
        ),
    }


def apply_cpa_aware_bid_guard(
    candidate_lambda: float,
    base_lambda: float,
    historical_cost: float,
    historical_value: float,
    cpa_constraint: float,
    guard_config: Dict[str, float],
) -> Tuple[float, Dict[str, float]]:
    """
    Cap positive beta at advertiser level when value-based CPA has little safety margin.

    The guard only changes bids when the group-level beta raises lambda above the GAVE
    baseline. Conservative or negative beta decisions are returned unchanged.
    """
    if not guard_config.get("enabled", True):
        return candidate_lambda, {"applied": 0.0}

    base_lambda = float(base_lambda or 0.0)
    candidate_lambda = float(candidate_lambda or 0.0)
    if base_lambda <= 0.0 or candidate_lambda <= 0.0:
        return candidate_lambda, {"applied": 0.0}

    candidate_beta = candidate_lambda / base_lambda - 1.0
    if candidate_beta <= 0.0:
        return candidate_lambda, {"applied": 0.0}

    historical_cost = float(historical_cost or 0.0)
    historical_value = float(historical_value or 0.0)
    cpa_constraint = float(cpa_constraint or 0.0)
    min_value = float(guard_config.get("min_value", 1e-6))
    if historical_cost <= 0.0 or historical_value <= min_value or cpa_constraint <= 0.0:
        return candidate_lambda, {"applied": 0.0}

    actual_cpa = historical_cost / (historical_value + 1e-10)
    if actual_cpa <= 0.0:
        return candidate_lambda, {"applied": 0.0}

    safety_ratio = cpa_constraint / actual_cpa
    hard_ratio = float(guard_config.get("hard_ratio", 1.0))
    soft_ratio = float(guard_config.get("soft_ratio", 1.05))
    safe_ratio = float(guard_config.get("safe_ratio", 1.20))
    mild_beta_cap = max(0.0, float(guard_config.get("mild_beta_cap", 0.10)))
    min_lambda_scale = max(0.0, float(guard_config.get("min_lambda_scale", 0.50)))

    guarded_lambda = candidate_lambda
    if safety_ratio < hard_ratio:
        guarded_lambda = base_lambda * max(min_lambda_scale, safety_ratio ** 2)
    elif safety_ratio < soft_ratio:
        guarded_lambda = base_lambda
    elif safety_ratio < safe_ratio:
        guarded_lambda = base_lambda * (1.0 + min(candidate_beta, mild_beta_cap))

    guarded_lambda = max(0.0, min(candidate_lambda, guarded_lambda))
    return guarded_lambda, {
        "applied": 1.0 if guarded_lambda < candidate_lambda else 0.0,
        "actual_cpa": actual_cpa,
        "safety_ratio": safety_ratio,
        "candidate_beta": candidate_beta,
        "guarded_beta": guarded_lambda / base_lambda - 1.0 if base_lambda > 0.0 else 0.0,
    }


def apply_advertiser_spendout_bid_boost(
    candidate_lambda: float,
    base_lambda: float,
    timeleft: float,
    budget_left_ratio: float,
    historical_cost: float,
    historical_value: float,
    cpa_constraint: float,
    guard_config: Dict[str, float],
    market_cpa_proxy: float = None,
    value_advantage: float = None,
) -> Tuple[float, Dict[str, float]]:
    """
    Raise lambda for a single safe, under-spending advertiser before CPA guarding.

    This is intentionally advertiser-level: high-budget under-spenders should not
    force the whole group into a more aggressive beta when other advertisers are
    already CPA-tight or on pace.
    """
    if not guard_config.get("spendout_boost_enabled", False):
        return candidate_lambda, {"applied": 0.0}

    base_lambda = float(base_lambda or 0.0)
    candidate_lambda = float(candidate_lambda or 0.0)
    if base_lambda <= 0.0 or candidate_lambda <= 0.0:
        return candidate_lambda, {"applied": 0.0}

    try:
        timeleft = float(timeleft)
        budget_left_ratio = float(budget_left_ratio)
    except (TypeError, ValueError):
        return candidate_lambda, {"applied": 0.0}

    pacing_gap = budget_left_ratio - timeleft
    min_gap = float(guard_config.get("spendout_boost_min_gap", 0.20))
    if pacing_gap < min_gap:
        return candidate_lambda, {"applied": 0.0}

    try:
        value_advantage_value = float(value_advantage)
    except (TypeError, ValueError):
        value_advantage_value = 0.0
    min_value_advantage = float(guard_config.get("spendout_boost_min_value_advantage", 0.0))
    if min_value_advantage > 0.0 and value_advantage_value < min_value_advantage:
        return candidate_lambda, {
            "applied": 0.0,
            "blocked_by_value_advantage": 1.0,
            "value_advantage": value_advantage_value,
            "min_value_advantage": min_value_advantage,
            "pacing_gap": pacing_gap,
        }
    max_value_advantage = float(guard_config.get("spendout_boost_max_value_advantage", 0.0))
    if max_value_advantage > 0.0 and value_advantage_value > max_value_advantage:
        return candidate_lambda, {
            "applied": 0.0,
            "blocked_by_value_advantage": 1.0,
            "value_advantage": value_advantage_value,
            "max_value_advantage": max_value_advantage,
            "pacing_gap": pacing_gap,
        }

    historical_cost = float(historical_cost or 0.0)
    historical_value = float(historical_value or 0.0)
    cpa_constraint = float(cpa_constraint or 0.0)
    min_value = float(guard_config.get("min_value", 1e-6))
    if cpa_constraint <= 0.0:
        return candidate_lambda, {"applied": 0.0}

    if historical_cost > 0.0 and historical_value > min_value:
        actual_cpa = historical_cost / (historical_value + 1e-10)
    else:
        try:
            actual_cpa = float(market_cpa_proxy)
        except (TypeError, ValueError):
            actual_cpa = 0.0

    if actual_cpa <= 0.0:
        return candidate_lambda, {"applied": 0.0}

    safety_ratio = cpa_constraint / actual_cpa
    mild_ratio = float(guard_config.get("spendout_boost_mild_ratio", 1.10))
    safe_ratio = float(guard_config.get("spendout_boost_safe_ratio", 1.20))
    if safety_ratio < mild_ratio:
        return candidate_lambda, {"applied": 0.0}

    candidate_beta = candidate_lambda / base_lambda - 1.0

    if guard_config.get("spendout_boost_use_candidate_multiplier", False):
        min_history_value = float(guard_config.get("spendout_boost_min_history_value_for_multiplier", 0.0))
        if historical_value < min_history_value:
            return candidate_lambda, {"applied": 0.0}

        target_multiplier = 1.0
        max_multiplier = max(1.0, float(guard_config.get("spendout_boost_max_multiplier", 3.00)))

        high_gap = float(guard_config.get("spendout_boost_high_gap", 0.35))
        extreme_gap = float(guard_config.get("spendout_boost_extreme_gap", 0.45))
        late_timeleft = float(guard_config.get("spendout_boost_late_timeleft", 0.25))
        late_gap = float(guard_config.get("spendout_boost_late_gap", 0.10))

        if safety_ratio >= safe_ratio:
            if timeleft <= late_timeleft and pacing_gap >= late_gap:
                target_multiplier = max(target_multiplier, float(guard_config.get("spendout_boost_late_multiplier", 2.50)))
            if pacing_gap >= extreme_gap:
                target_multiplier = max(target_multiplier, float(guard_config.get("spendout_boost_extreme_multiplier", 3.00)))
            elif pacing_gap >= high_gap:
                target_multiplier = max(target_multiplier, float(guard_config.get("spendout_boost_high_multiplier", 2.00)))
            else:
                target_multiplier = max(target_multiplier, float(guard_config.get("spendout_boost_safe_multiplier", 1.50)))
        else:
            target_multiplier = max(target_multiplier, float(guard_config.get("spendout_boost_mild_multiplier", 1.20)))

        cpa_reserve_ratio = max(1.0, float(guard_config.get("spendout_boost_cpa_reserve_ratio", 1.0)))
        if cpa_reserve_ratio > 1.0:
            max_multiplier = min(max_multiplier, max(1.0, safety_ratio / cpa_reserve_ratio))

        safety_slope = max(0.0, float(guard_config.get("spendout_boost_safety_slope", 0.0)))
        if safety_slope > 0.0:
            slope_cap = 1.0 + safety_slope * max(0.0, safety_ratio - safe_ratio)
            max_multiplier = min(max_multiplier, max(1.0, slope_cap))

        target_multiplier = min(max_multiplier, max(1.0, target_multiplier))
        boosted_lambda = candidate_lambda * target_multiplier

        return boosted_lambda, {
            "applied": 1.0 if boosted_lambda > candidate_lambda else 0.0,
            "actual_cpa": actual_cpa,
            "safety_ratio": safety_ratio,
            "pacing_gap": pacing_gap,
            "candidate_beta": candidate_beta,
            "boosted_beta": boosted_lambda / base_lambda - 1.0,
            "boost_multiplier": target_multiplier,
            "value_advantage": value_advantage_value,
        }

    target_beta = max(0.0, candidate_beta)

    high_gap = float(guard_config.get("spendout_boost_high_gap", 0.35))
    late_timeleft = float(guard_config.get("spendout_boost_late_timeleft", 0.25))
    late_gap = float(guard_config.get("spendout_boost_late_gap", 0.10))
    if safety_ratio >= safe_ratio:
        if timeleft <= late_timeleft and pacing_gap >= late_gap:
            target_beta = max(target_beta, float(guard_config.get("spendout_boost_late_safe_beta", 0.50)))
        elif pacing_gap >= high_gap:
            target_beta = max(target_beta, float(guard_config.get("spendout_boost_high_safe_beta", 0.40)))
        else:
            target_beta = max(target_beta, float(guard_config.get("spendout_boost_safe_beta", 0.30)))
    else:
        target_beta = max(target_beta, float(guard_config.get("spendout_boost_mild_beta", 0.10)))

    max_beta = max(0.0, float(guard_config.get("spendout_boost_max_beta", 0.55)))
    target_beta = min(target_beta, max_beta)
    boosted_lambda = max(candidate_lambda, base_lambda * (1.0 + target_beta))

    return boosted_lambda, {
        "applied": 1.0 if boosted_lambda > candidate_lambda else 0.0,
        "actual_cpa": actual_cpa,
        "safety_ratio": safety_ratio,
        "pacing_gap": pacing_gap,
        "candidate_beta": candidate_beta,
        "boosted_beta": boosted_lambda / base_lambda - 1.0,
        "value_advantage": value_advantage_value,
    }
