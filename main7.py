from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import math
import random
from pathlib import Path
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class PlantConfig:
    max_power_mw: float = 100.0
    max_flow_m3s: float = 120.0
    water_value_eur_per_m3: float = 0.010
    start_cost_eur: float = 500.0
    stop_cost_eur: float = 100.0
    # Very large penalty used to strongly discourage any deviation between
    # market-cleared production and physical production. Imbalance is still
    # allowed as a last resort when the independently cleared market schedule
    # is physically incompatible with minimum up/down constraints.
    imbalance_cost_eur_per_mwh: float = 1000.0
    min_up_mtus: int = 2
    min_down_mtus: int = 2
    delta_t_hours: float = 1.0


@dataclass(frozen=True)
class OperatingPoint:
    power_mw: float
    efficiency: float


@dataclass
class BidSegment:
    power_mw: float
    threshold_eur_per_mwh: float


@dataclass
class Scenario:
    name: str
    prices_eur_per_mwh: List[float]
    probability: float


@dataclass
class RunConfig:
    """
    All user-adjustable inputs for one TIP-C experiment.

    Change only this object in main() to test different runs.
    """
    name: str

    # Forecast / horizon
    forecast_prices_eur_per_mwh: List[float]

    # Plant operating points: (power MW, efficiency)
    operating_points: List[Tuple[float, float]]

    # Plant and economic parameters
    max_power_mw: float
    max_flow_m3s: float
    water_value_eur_per_m3: float
    start_cost_eur: float
    stop_cost_eur: float
    imbalance_cost_eur_per_mwh: float
    min_up_mtus: int
    min_down_mtus: int
    delta_t_hours: float

    # Scenario generation
    n_random_scenarios: int = 200
    random_seed: int = 42
    scenario_random_weight: float = 0.90
    scenario_stress_weight: float = 0.10
    scenario_autocorrelation: float = 0.75
    scenario_sigma_eur_per_mwh: float = 12.0

    # Stage-3 search
    max_coordinate_passes: int = 10

    # Local multi-MTU refinement after coordinate optimization
    local_block_refinement_enabled: bool = True
    local_block_size: int = 2
    local_block_max_passes: int = 2
    local_block_candidates_per_mtu: int = 8

    # Tail-risk reporting
    tail_risk_probability: float = 0.05

    # Confidence reporting
    confidence_quantity_weight: float = 0.60
    confidence_threshold_weight: float = 0.40
    confidence_threshold_scale_eur_per_mwh: float = 5.0

    # Local threshold neighborhood search
    threshold_neighborhood_enabled: bool = True
    threshold_neighborhood_initial_step_eur_per_mwh: float = 2.0
    threshold_neighborhood_levels: int = 3
    threshold_neighborhood_points_each_side: int = 2

    # Bootstrap confidence intervals
    bootstrap_enabled: bool = True
    bootstrap_samples: int = 100
    bootstrap_confidence_level: float = 0.95
    bootstrap_seed: int = 20260723

    # Interaction attribution / heatmap
    interaction_attribution_enabled: bool = True
    interaction_max_distance: int = 3

    # Scenario clustering
    scenario_clustering_enabled: bool = True
    scenario_cluster_count: int = 5
    scenario_cluster_iterations: int = 30

    # Pareto analysis
    pareto_enabled: bool = True
    pareto_start_penalties_eur: List[float] | None = None

    # Automatic warning system
    warning_confidence_threshold: float = 0.55
    warning_threshold_std_eur_per_mwh: float = 8.0
    warning_large_threshold_shift_eur_per_mwh: float = 20.0
    warning_large_quantity_shift_mw: float = 40.0
    warning_negative_attribution_eur: float = -1.0

    # Post-processing
    minimum_expected_value_improvement_eur: float = 1.0

    # Independent out-of-sample validation
    validation_random_scenarios: int = 200
    validation_seed: int = 4242

    # Robustness / stability analysis
    robustness_enabled: bool = True
    robustness_seeds: List[int] | None = None
    robustness_random_scenarios: int = 100

    # Output
    output_directory: str = "/mnt/data/tip_c_runs"
    make_graphs: bool = True
    print_scenario_examples: int = 3


class HydroModel:
    def __init__(self, config: PlantConfig, operating_points: Sequence[OperatingPoint]):
        self.config = config
        self.points = sorted(operating_points, key=lambda x: x.power_mw)
        self.power_levels = [p.power_mw for p in self.points]
        self.eff = {p.power_mw: p.efficiency for p in self.points}
        self.full_load_efficiency = self.points[-1].efficiency

    def flow_m3s(self, power_mw: float) -> float:
        if power_mw <= 0:
            return 0.0
        load = power_mw / self.config.max_power_mw
        return self.config.max_flow_m3s * load * self.full_load_efficiency / self.eff[power_mw]

    def water_cost_eur(self, power_mw: float) -> float:
        volume = self.flow_m3s(power_mw) * self.config.delta_t_hours * 3600.0
        return volume * self.config.water_value_eur_per_m3

    def water_value_eur_per_mwh(self, power_mw: float) -> float:
        energy = power_mw * self.config.delta_t_hours
        return 0.0 if energy <= 0 else self.water_cost_eur(power_mw) / energy

    def transition_cost(self, previous_power: float, current_power: float) -> float:
        was_on = previous_power > 0
        is_on = current_power > 0
        if not was_on and is_on:
            return self.config.start_cost_eur
        if was_on and not is_on:
            return self.config.stop_cost_eur
        return 0.0

    def evaluate_fixed_schedule(self, schedule: Sequence[float], prices: Sequence[float]) -> float:
        """Stage-2 evaluation of a fixed trajectory. Min up/down is not enforced here."""
        value = 0.0
        previous = 0.0
        for p, lam in zip(schedule, prices):
            value += lam * p * self.config.delta_t_hours
            value -= self.water_cost_eur(p)
            value -= self.transition_cost(previous, p)
            previous = p
        return value


def optimize_physical_schedule(
    model: HydroModel,
    prices: Sequence[float],
    market_schedule: Sequence[float] | None = None,
) -> Tuple[List[float], float, float, float, float]:
    """
    Dynamic-programming commitment model.

    If market_schedule is None, maximize deterministic operating value.
    Otherwise market revenue is fixed and the DP minimizes physical costs plus imbalance.
    """
    cfg = model.config
    T = len(prices)
    initial_state = (False, cfg.min_down_mtus)  # (is_on, capped duration)
    dp: Dict[Tuple[bool, int], float] = {initial_state: 0.0}
    backs = []

    for t in range(T):
        new_dp = {}
        back = {}
        for (was_on, duration), old_value in dp.items():
            for p in model.power_levels:
                is_on = p > 0
                if was_on and not is_on and duration < cfg.min_up_mtus:
                    continue
                if not was_on and is_on and duration < cfg.min_down_mtus:
                    continue

                if is_on == was_on:
                    cap = cfg.min_up_mtus if is_on else cfg.min_down_mtus
                    new_duration = min(duration + 1, cap)
                else:
                    new_duration = 1

                state = (is_on, new_duration)
                transition = 0.0
                if not was_on and is_on:
                    transition = cfg.start_cost_eur
                elif was_on and not is_on:
                    transition = cfg.stop_cost_eur

                water = model.water_cost_eur(p)
                if market_schedule is None:
                    increment = prices[t] * p * cfg.delta_t_hours - water - transition
                else:
                    imbalance = cfg.imbalance_cost_eur_per_mwh * abs(p - market_schedule[t]) * cfg.delta_t_hours
                    increment = -(water + transition + imbalance)

                candidate = old_value + increment
                if state not in new_dp or candidate > new_dp[state]:
                    new_dp[state] = candidate
                    back[state] = ((was_on, duration), p)

        if not new_dp:
            raise RuntimeError(f"No feasible states at MTU {t+1}")
        dp = new_dp
        backs.append(back)

    state = max(dp, key=dp.get)
    schedule = [0.0] * T
    for t in reversed(range(T)):
        prev_state, p = backs[t][state]
        schedule[t] = p
        state = prev_state

    water_total = 0.0
    transition_total = 0.0
    imbalance_total = 0.0
    previous = 0.0
    for t, p in enumerate(schedule):
        water_total += model.water_cost_eur(p)
        transition_total += model.transition_cost(previous, p)
        if market_schedule is not None:
            imbalance_total += cfg.imbalance_cost_eur_per_mwh * abs(p - market_schedule[t]) * cfg.delta_t_hours
        previous = p

    if market_schedule is None:
        return schedule, water_total, transition_total, 0.0, max(dp.values())

    market_revenue = sum(lam * p * cfg.delta_t_hours for lam, p in zip(prices, market_schedule))
    strategy_value = market_revenue - water_total - transition_total - imbalance_total
    return schedule, water_total, transition_total, imbalance_total, strategy_value


def stage_1_reference_plan(model: HydroModel, forecast_prices: Sequence[float]):
    print("\n" + "=" * 80)
    print("STAGE 1 - DETERMINISTIC REFERENCE PLAN")
    print("=" * 80)
    schedule, water, transitions, _, objective = optimize_physical_schedule(model, forecast_prices)
    print("Forecast prices:     ", [round(x, 2) for x in forecast_prices])
    print("Reference production:", schedule)
    print(f"Water cost:           {water:,.2f} EUR")
    print(f"Start/stop cost:      {transitions:,.2f} EUR")
    print(f"Objective value:      {objective:,.2f} EUR")
    return schedule, objective


def intersection_x(m1: float, b1: float, m2: float, b2: float) -> float:
    return (b1 - b2) / (m2 - m1)


def upper_envelope(lines: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Return [(slope, activation_price), ...] for max(m*x+b)."""
    lines = sorted(lines)
    unique = []
    for m, b in lines:
        if unique and abs(m - unique[-1][0]) < 1e-12:
            if b > unique[-1][1]:
                unique[-1] = (m, b)
        else:
            unique.append((m, b))

    hull: List[Tuple[float, float]] = []
    starts: List[float] = []
    for m, b in unique:
        while hull:
            x = intersection_x(hull[-1][0], hull[-1][1], m, b)
            if len(hull) == 1 or x > starts[-1]:
                break
            hull.pop()
            starts.pop()
        if not hull:
            hull.append((m, b))
            starts.append(-math.inf)
        else:
            x = intersection_x(hull[-1][0], hull[-1][1], m, b)
            hull.append((m, b))
            starts.append(x)
    return [(hull[i][0], starts[i]) for i in range(len(hull))]


def construct_tip_curve_for_mtu(model, forecast_prices, reference_schedule, t):
    lam_f = forecast_prices[t]
    dt = model.config.delta_t_hours
    lines = []

    print(f"\nMTU {t+1} - reference P={reference_schedule[t]:.1f} MW, price={lam_f:.2f} EUR/MWh")
    print("  Perturbation results:")
    for p in model.power_levels:
        perturbed = list(reference_schedule)
        perturbed[t] = p
        Lambda = model.evaluate_fixed_schedule(perturbed, forecast_prices)
        m = p * dt
        b = Lambda - m * lam_f
        lines.append((m, b))
        print(f"    P={p:6.1f} MW | "
      f"Water value={model.water_value_eur_per_mwh(p):7.2f} EUR/MWh | "
      f"Lambda={Lambda:10.2f} EUR | "
      f"J(lambda)={b:10.2f}+{m:6.2f}*lambda")

    hull = upper_envelope(lines)
    curve = [BidSegment(m / dt, start) for m, start in hull]
    print("  Upper-envelope bid curve:")
    for i, seg in enumerate(curve):
        if i == 0:
            print(f"    {seg.power_mw:6.1f} MW at lowest prices")
        else:
            print(f"    {seg.power_mw:6.1f} MW from {seg.threshold_eur_per_mwh:8.3f} EUR/MWh")

    dominated = [p for p in model.power_levels if all(abs(p - s.power_mw) > 1e-9 for s in curve)]
    if dominated:
        print("  Dominated levels removed:", dominated)
    return curve


def stage_2_tip(model, forecast_prices, reference_schedule):
    print("\n" + "=" * 80)
    print("STAGE 2 - TEMPORALLY INDEPENDENT PERTURBATION")
    print("=" * 80)
    return [construct_tip_curve_for_mtu(model, forecast_prices, reference_schedule, t) for t in range(len(forecast_prices))]


def clear_curve(curve: Sequence[BidSegment], price: float) -> float:
    p = curve[0].power_mw
    for seg in curve[1:]:
        if price >= seg.threshold_eur_per_mwh:
            p = seg.power_mw
        else:
            break
    return p


def clear_curves(curves, prices):
    return [clear_curve(c, lam) for c, lam in zip(curves, prices)]



def first_positive_segment(curve):
    for seg in curve:
        if seg.power_mw > 0:
            return seg
    return None


def first_positive_threshold(curve):
    seg = first_positive_segment(curve)
    return None if seg is None else seg.threshold_eur_per_mwh


def first_positive_power(curve):
    seg = first_positive_segment(curve)
    return None if seg is None else seg.power_mw


def next_base_threshold_above_power(curve, power_mw):
    for seg in curve:
        if seg.power_mw > power_mw:
            return seg.threshold_eur_per_mwh
    return None


def apply_commitment_bid_points(base_curves, commitment_points):
    """
    Apply an optimized OFF->ON bid point (quantity + threshold) to each MTU.

    The compensated curve is:
        OFF / lowest-price segment
        -> optimized commitment quantity at optimized threshold
        -> original deterministic TIP segments with higher production

    This permits a new commitment quantity, such as 40 MW, even when the
    deterministic upper envelope originally jumped directly from 0 to 100 MW.
    """
    out = []

    for t, curve in enumerate(base_curves):
        commit_power, commit_threshold = commitment_points[t]

        new_curve = [
            BidSegment(
                curve[0].power_mw,
                curve[0].threshold_eur_per_mwh,
            ),
            BidSegment(
                float(commit_power),
                float(commit_threshold),
            ),
        ]

        # Keep only deterministic production points above the new commitment
        # quantity. Their original TIP thresholds remain unchanged.
        for seg in curve[1:]:
            if (
                seg.power_mw > commit_power + 1e-9
                and seg.threshold_eur_per_mwh > commit_threshold + 1e-9
            ):
                new_curve.append(
                    BidSegment(seg.power_mw, seg.threshold_eur_per_mwh)
                )

        out.append(new_curve)

    return out


def apply_commitment_thresholds(base_curves, thresholds):
    """Backward-compatible threshold-only helper."""
    points = []
    for curve, threshold in zip(base_curves, thresholds):
        power = first_positive_power(curve)
        if power is None:
            raise RuntimeError("Curve has no positive segment.")
        points.append((power, threshold))

    return apply_commitment_bid_points(base_curves, points)

def generate_price_scenarios(
    forecast_prices,
    n_random=200,
    seed=42,
    random_weight=0.90,
    stress_weight=0.10,
    rho=0.75,
    sigma=12.0,
):
    """
    Generate stochastic electricity-price scenarios.

    Default:
        200 correlated random scenarios
        13 explicit stress scenarios
        213 scenarios in total

    Probability weighting:
        Random scenarios: 90%
        Stress scenarios: 10%
    """
    rng = random.Random(seed)
    T = len(forecast_prices)
    scenarios = []

    # Persistent AR(1)-type forecast errors.

    for s in range(n_random):
        errors = [rng.gauss(0.0, sigma)]

        for _ in range(1, T):
            innovation_std = sigma * math.sqrt(1.0 - rho * rho)
            errors.append(
                rho * errors[-1] + rng.gauss(0.0, innovation_std)
            )

        prices = [
            forecast_prices[t] + errors[t]
            for t in range(T)
        ]

        scenarios.append(
            Scenario(
                f"Random_{s+1}",
                prices,
                random_weight / n_random,
            )
        )

    stress = []

    # Broad level shifts.
    stress.append(("Low_All_Day", [p - 25 for p in forecast_prices]))
    stress.append(("Very_Low_All_Day", [p - 45 for p in forecast_prices]))
    stress.append(("High_All_Day", [p + 30 for p in forecast_prices]))
    stress.append(("Very_High_All_Day", [p + 55 for p in forecast_prices]))

    mid = T // 2

    # Short mid-horizon spike.
    spike = list(forecast_prices)
    spike[max(0, mid - 1)] += 70
    spike[mid] += 70
    stress.append(("Mid_Spike", spike))

    # Short mid-horizon dip.
    dip = list(forecast_prices)
    dip[max(0, mid - 1)] -= 60
    dip[mid] -= 60
    stress.append(("Mid_Dip", dip))

    # Strong alternating prices to provoke repeated commitment changes.
    alternating = [
        p + (25 if t % 2 == 0 else -25)
        for t, p in enumerate(forecast_prices)
    ]
    stress.append(("Alternating_High_Low", alternating))

    # Early price shock.
    early_spike = list(forecast_prices)
    early_spike[0] += 65
    if T > 1:
        early_spike[1] += 45
    stress.append(("Early_Spike", early_spike))

    early_dip = list(forecast_prices)
    early_dip[0] -= 55
    if T > 1:
        early_dip[1] -= 35
    stress.append(("Early_Dip", early_dip))

    # Late price shock.
    late_spike = list(forecast_prices)
    late_spike[-1] += 65
    if T > 1:
        late_spike[-2] += 45
    stress.append(("Late_Spike", late_spike))

    late_dip = list(forecast_prices)
    late_dip[-1] -= 55
    if T > 1:
        late_dip[-2] -= 35
    stress.append(("Late_Dip", late_dip))

    # Multi-MTU peak and valley.
    broad_peak = list(forecast_prices)
    broad_valley = list(forecast_prices)

    for t in range(max(0, mid - 1), min(T, mid + 2)):
        broad_peak[t] += 35
        broad_valley[t] -= 35

    stress.append(("Broad_Mid_Peak", broad_peak))
    stress.append(("Broad_Mid_Valley", broad_valley))

    stress_probability = stress_weight / len(stress)

    for name, prices in stress:
        scenarios.append(
            Scenario(
                name,
                prices,
                stress_probability,
            )
        )

    # Normalize to exactly one probability mass.
    total_probability = sum(s.probability for s in scenarios)
    for s in scenarios:
        s.probability /= total_probability

    return scenarios



def evaluate_commitment_bid_points(
    model,
    base_curves,
    commitment_points,
    scenarios,
    details=False,
):
    curves = apply_commitment_bid_points(
        base_curves,
        commitment_points,
    )

    expected = 0.0
    rows = []

    for s in scenarios:
        market = clear_curves(curves, s.prices_eur_per_mwh)

        physical, water, transitions, imbalance, value = optimize_physical_schedule(
            model,
            s.prices_eur_per_mwh,
            market,
        )

        expected += s.probability * value

        if details:
            rows.append(
                (
                    s,
                    market,
                    physical,
                    water,
                    transitions,
                    imbalance,
                    value,
                )
            )

    return (expected, rows) if details else expected


def evaluate_threshold_vector(
    model,
    base_curves,
    thresholds,
    scenarios,
    details=False,
):
    """Backward-compatible threshold-only evaluation."""
    points = []

    for curve, threshold in zip(base_curves, thresholds):
        power = first_positive_power(curve)
        if power is None:
            raise RuntimeError("Curve has no positive segment.")
        points.append((power, threshold))

    return evaluate_commitment_bid_points(
        model,
        base_curves,
        points,
        scenarios,
        details=details,
    )


def candidate_commitment_bid_points(
    model,
    t,
    base_curve,
    scenarios,
):
    """
    Candidate OFF->ON bid points.

    Quantity candidates:
        Every positive admissible plant operating point, including points that
        were dominated in the deterministic Stage-2 upper envelope.

    Threshold candidates:
        The deterministic base commitment threshold and all scenario prices at
        MTU t.

    A candidate threshold must remain below the original deterministic
    threshold of the next retained production point above the chosen
    commitment quantity.
    """
    base_power = first_positive_power(base_curve)
    base_threshold = first_positive_threshold(base_curve)

    if base_power is None or base_threshold is None:
        return []

    candidates = set()

    for power in [p for p in model.power_levels if p > 0]:
        next_higher_threshold = next_base_threshold_above_power(
            base_curve,
            power,
        )

        # Testing every scenario price for every possible commitment quantity
        # becomes expensive. Use a representative set of sorted scenario-price
        # breakpoints while still evaluating every candidate against ALL scenarios.
        all_prices = sorted(
            {
                float(s.prices_eur_per_mwh[t])
                for s in scenarios
            }
        )

        max_threshold_candidates = 31

        if len(all_prices) <= max_threshold_candidates:
            sampled_prices = all_prices
        else:
            sampled_prices = []
            for k in range(max_threshold_candidates):
                idx = round(
                    k * (len(all_prices) - 1)
                    / (max_threshold_candidates - 1)
                )
                sampled_prices.append(all_prices[idx])

        threshold_candidates = {
            float(base_threshold),
            *sampled_prices,
        }

        for threshold in threshold_candidates:
            if (
                next_higher_threshold is not None
                and threshold >= next_higher_threshold - 1e-9
            ):
                continue

            candidates.add(
                (float(power), float(threshold))
            )

    # Always retain the original deterministic first positive bid point.
    candidates.add(
        (float(base_power), float(base_threshold))
    )

    return sorted(
        candidates,
        key=lambda item: (item[0], item[1]),
    )


def optimize_commitment_bid_points(
    model,
    base_curves,
    scenarios,
    max_passes=10,
):
    """
    Reoptimize both dimensions of the OFF->ON bid point:
        1. commitment quantity [MW]
        2. commitment threshold [EUR/MWh]

    The optimization remains coordinate-wise across MTUs.
    """
    commitment_points = []

    for curve in base_curves:
        power = first_positive_power(curve)
        threshold = first_positive_threshold(curve)

        if power is None or threshold is None:
            raise RuntimeError(
                "Every curve must contain a positive segment in this demo."
            )

        commitment_points.append(
            (float(power), float(threshold))
        )

    current = evaluate_commitment_bid_points(
        model,
        base_curves,
        commitment_points,
        scenarios,
    )

    print("\n" + "=" * 80)
    print("STAGE 3 - STOCHASTIC COMMITMENT BID-POINT COMPENSATION")
    print("=" * 80)
    print(
        "Reoptimizing BOTH OFF->ON quantity and OFF->ON threshold."
    )
    print(
        f"Scenarios: {len(scenarios)}, "
        f"probability sum={sum(s.probability for s in scenarios):.3f}"
    )

    random_count = sum(
        s.name.startswith("Random_")
        for s in scenarios
    )
    stress_count = len(scenarios) - random_count
    random_probability = sum(
        s.probability
        for s in scenarios
        if s.name.startswith("Random_")
    )

    print(
        f"  Random scenarios: {random_count} "
        f"(probability mass={random_probability:.3f})"
    )
    print(
        f"  Stress scenarios: {stress_count} "
        f"(probability mass={1.0-random_probability:.3f})"
    )

    print("\nInitial OFF->ON bid points:")
    for t, (power, threshold) in enumerate(commitment_points):
        print(
            f"  MTU {t+1}: "
            f"{power:6.1f} MW at "
            f"{threshold:8.3f} EUR/MWh"
        )

    print(
        f"\nInitial expected strategy value: "
        f"{current:,.2f} EUR"
    )

    for pass_no in range(1, max_passes + 1):
        print(
            f"\n--- Coordinate optimization pass "
            f"{pass_no} ---"
        )

        improved = False

        for t in range(len(commitment_points)):
            old_power, old_threshold = commitment_points[t]
            best_point = commitment_points[t]
            best_value = current

            candidates = candidate_commitment_bid_points(
                model,
                t,
                base_curves[t],
                scenarios,
            )

            print(
                f"MTU {t+1}: testing {len(candidates)} "
                f"candidate (quantity, threshold) points"
            )

            for candidate in candidates:
                trial = list(commitment_points)
                trial[t] = candidate

                value = evaluate_commitment_bid_points(
                    model,
                    base_curves,
                    trial,
                    scenarios,
                )

                if value > best_value + 1e-6:
                    best_point = candidate
                    best_value = value

            if best_point != commitment_points[t]:
                new_power, new_threshold = best_point

                print(
                    f"  ACCEPT "
                    f"{old_power:.1f} MW @ "
                    f"{old_threshold:.3f} "
                    f"-> {new_power:.1f} MW @ "
                    f"{new_threshold:.3f} EUR/MWh"
                )

                print(
                    f"  Expected value: "
                    f"{current:,.2f} -> "
                    f"{best_value:,.2f} EUR"
                )

                commitment_points[t] = best_point
                current = best_value
                improved = True
            else:
                print("  No improvement")

        if not improved:
            print(
                "No single-MTU bid-point improvement remains. "
                "Converged."
            )
            break

    return commitment_points, current


def optimize_commitment_thresholds(
    model,
    base_curves,
    scenarios,
    max_passes=10,
):
    """
    Backward-compatible wrapper around the new bid-point optimizer.
    """
    points, value = optimize_commitment_bid_points(
        model,
        base_curves,
        scenarios,
        max_passes=max_passes,
    )

    return [threshold for _, threshold in points], value

def print_curves(title, curves):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)
    for t, curve in enumerate(curves):
        print(f"MTU {t+1}:")
        for i, seg in enumerate(curve):
            if i == 0:
                print(f"  {seg.power_mw:6.1f} MW at lowest prices")
            else:
                print(f"  {seg.power_mw:6.1f} MW from {seg.threshold_eur_per_mwh:8.3f} EUR/MWh")


def _curve_plot_range(curve):
    finite_thresholds = [seg.threshold_eur_per_mwh for seg in curve if math.isfinite(seg.threshold_eur_per_mwh)]
    if not finite_thresholds:
        return 0.0, 100.0
    xmin = min(finite_thresholds) - 15.0
    xmax = max(finite_thresholds) + 15.0
    if xmax <= xmin:
        xmax = xmin + 50.0
    return xmin, xmax


def _curve_step_xy(curve, xmin=None, xmax=None):
    if xmin is None or xmax is None:
        xmin, xmax = _curve_plot_range(curve)

    finite_segments = [seg for seg in curve if math.isfinite(seg.threshold_eur_per_mwh)]
    thresholds = [seg.threshold_eur_per_mwh for seg in finite_segments]

    x = [xmin]
    y = [curve[0].power_mw]

    for seg in curve[1:]:
        if math.isfinite(seg.threshold_eur_per_mwh):
            x.append(seg.threshold_eur_per_mwh)
            y.append(seg.power_mw)

    x.append(xmax)
    y.append(curve[-1].power_mw)

    return x, y


def plot_bid_curve_comparison(
    mtu_index,
    deterministic_curve,
    compensated_curve,
    reference_price,
    reference_power,
    output_dir,
):
    xmin_det, xmax_det = _curve_plot_range(deterministic_curve)
    xmin_cmp, xmax_cmp = _curve_plot_range(compensated_curve)
    xmin = min(xmin_det, xmin_cmp)
    xmax = max(xmax_det, xmax_cmp)

    x1, y1 = _curve_step_xy(deterministic_curve, xmin, xmax)
    x2, y2 = _curve_step_xy(compensated_curve, xmin, xmax)

    fig = plt.figure(figsize=(8, 5))
    ax = fig.add_subplot(1, 1, 1)
    ax.step(x1, y1, where="post", label="Deterministic TIP")
    ax.step(x2, y2, where="post", label="Compensated TIP-C")
    ax.axvline(reference_price, linestyle="--", label="Forecast price")
    ax.plot([reference_price], [reference_power], marker="o", linestyle="None", label="Reference point")
    ax.set_xlabel("Price [EUR/MWh]")
    ax.set_ylabel("Production [MW]")
    ax.set_title(f"MTU {mtu_index + 1} bid curve")
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(-5, max(max(y1), max(y2)) + 15)
    ax.grid(True)
    ax.legend()

    out = Path(output_dir) / f"mtu_{mtu_index + 1:02d}_bid_curve.png"
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_reference_schedule_and_prices(forecast, reference, output_dir):
    mtus = list(range(1, len(forecast) + 1))

    fig = plt.figure(figsize=(8, 5))
    ax = fig.add_subplot(1, 1, 1)
    ax.plot(mtus, forecast, marker="o")
    ax.set_xlabel("MTU")
    ax.set_ylabel("Forecast price [EUR/MWh]")
    ax.set_title("Forecast prices")
    ax.grid(True)
    out = Path(output_dir) / "forecast_prices.png"
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)

    fig = plt.figure(figsize=(8, 5))
    ax = fig.add_subplot(1, 1, 1)
    ax.step(mtus, reference, where="mid")
    ax.plot(mtus, reference, marker="o", linestyle="None")
    ax.set_xlabel("MTU")
    ax.set_ylabel("Reference production [MW]")
    ax.set_title("Deterministic reference production plan")
    ax.grid(True)
    out2 = Path(output_dir) / "reference_schedule.png"
    fig.tight_layout()
    fig.savefig(out2, dpi=160)
    plt.close(fig)
    return out, out2



def plot_commitment_bid_point_changes(
    base_points,
    optimized_points,
    output_dir,
):
    mtus = list(range(1, len(base_points) + 1))

    base_thresholds = [b for _, b in base_points]
    optimized_thresholds = [b for _, b in optimized_points]

    base_powers = [p for p, _ in base_points]
    optimized_powers = [p for p, _ in optimized_points]

    fig = plt.figure(figsize=(8, 5))
    ax = fig.add_subplot(1, 1, 1)
    ax.plot(
        mtus,
        base_thresholds,
        marker="o",
        label="Deterministic TIP",
    )
    ax.plot(
        mtus,
        optimized_thresholds,
        marker="o",
        label="Compensated TIP-C",
    )
    ax.set_xlabel("MTU")
    ax.set_ylabel("OFF->ON threshold [EUR/MWh]")
    ax.set_title("Commitment-threshold changes")
    ax.grid(True)
    ax.legend()

    out1 = Path(output_dir) / "commitment_threshold_changes.png"
    fig.tight_layout()
    fig.savefig(out1, dpi=160)
    plt.close(fig)

    fig = plt.figure(figsize=(8, 5))
    ax = fig.add_subplot(1, 1, 1)
    ax.plot(
        mtus,
        base_powers,
        marker="o",
        label="Deterministic TIP",
    )
    ax.plot(
        mtus,
        optimized_powers,
        marker="o",
        label="Compensated TIP-C",
    )
    ax.set_xlabel("MTU")
    ax.set_ylabel("OFF->ON quantity [MW]")
    ax.set_title("Commitment-quantity changes")
    ax.grid(True)
    ax.legend()

    out2 = Path(output_dir) / "commitment_quantity_changes.png"
    fig.tight_layout()
    fig.savefig(out2, dpi=160)
    plt.close(fig)

    return out1, out2


def create_all_graphs(
    forecast,
    reference,
    base_curves,
    final_curves,
    base_points,
    optimized_points,
    output_dir,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    created = []

    created.extend(
        plot_reference_schedule_and_prices(
            forecast,
            reference,
            output_dir,
        )
    )

    threshold_graph, quantity_graph = (
        plot_commitment_bid_point_changes(
            base_points,
            optimized_points,
            output_dir,
        )
    )

    created.append(threshold_graph)
    created.append(quantity_graph)

    for t in range(len(base_curves)):
        created.append(
            plot_bid_curve_comparison(
                mtu_index=t,
                deterministic_curve=base_curves[t],
                compensated_curve=final_curves[t],
                reference_price=forecast[t],
                reference_power=reference[t],
                output_dir=output_dir,
            )
        )

    print("\n" + "=" * 80)
    print("GRAPHS CREATED")
    print("=" * 80)

    for path in created:
        print(path)

    return created


def reconstruct_and_clean_final_curve(base_curve, optimized_commitment_point):
    """Rebuild a monotone final TIP-C curve after Stage 3."""
    commit_power, commit_threshold = optimized_commitment_point

    cleaned = [
        BidSegment(
            power_mw=base_curve[0].power_mw,
            threshold_eur_per_mwh=base_curve[0].threshold_eur_per_mwh,
        ),
        BidSegment(
            power_mw=float(commit_power),
            threshold_eur_per_mwh=float(commit_threshold),
        ),
    ]

    last_power = float(commit_power)
    last_threshold = float(commit_threshold)

    for seg in base_curve[1:]:
        if seg.power_mw <= last_power + 1e-9:
            continue
        if seg.threshold_eur_per_mwh <= last_threshold + 1e-9:
            continue

        cleaned.append(
            BidSegment(
                power_mw=seg.power_mw,
                threshold_eur_per_mwh=seg.threshold_eur_per_mwh,
            )
        )
        last_power = seg.power_mw
        last_threshold = seg.threshold_eur_per_mwh

    return cleaned


def reconstruct_and_clean_final_curves(base_curves, optimized_commitment_points):
    return [
        reconstruct_and_clean_final_curve(curve, point)
        for curve, point in zip(base_curves, optimized_commitment_points)
    ]


def validate_curve_monotonicity(curve):
    issues = []

    for i in range(1, len(curve)):
        if curve[i].power_mw <= curve[i - 1].power_mw + 1e-9:
            issues.append(
                f"Non-increasing power: "
                f"{curve[i - 1].power_mw} -> {curve[i].power_mw}"
            )

        prev_threshold = curve[i - 1].threshold_eur_per_mwh
        threshold = curve[i].threshold_eur_per_mwh

        if (
            math.isfinite(prev_threshold)
            and threshold <= prev_threshold + 1e-9
        ):
            issues.append(
                f"Non-increasing threshold: "
                f"{prev_threshold} -> {threshold}"
            )

    return len(issues) == 0, issues


def evaluate_curves_directly(model, curves, scenarios, details=False):
    expected = 0.0
    rows = []

    for scenario in scenarios:
        market = clear_curves(curves, scenario.prices_eur_per_mwh)

        physical, water, transitions, imbalance, value = (
            optimize_physical_schedule(
                model,
                scenario.prices_eur_per_mwh,
                market,
            )
        )

        expected += scenario.probability * value

        if details:
            rows.append(
                (
                    scenario,
                    market,
                    physical,
                    water,
                    transitions,
                    imbalance,
                    value,
                )
            )

    return (expected, rows) if details else expected


def expected_imbalance_mwh(details, delta_t_hours):
    return sum(
        row[0].probability
        * sum(
            abs(p_phys - p_market) * delta_t_hours
            for p_phys, p_market in zip(row[2], row[1])
        )
        for row in details
    )


def run_out_of_sample_validation(run, model, base_curves, final_curves):
    scenarios = generate_price_scenarios(
        forecast_prices=run.forecast_prices_eur_per_mwh,
        n_random=run.validation_random_scenarios,
        seed=run.validation_seed,
        random_weight=run.scenario_random_weight,
        stress_weight=run.scenario_stress_weight,
        rho=run.scenario_autocorrelation,
        sigma=run.scenario_sigma_eur_per_mwh,
    )

    tip_value, tip_details = evaluate_curves_directly(
        model,
        base_curves,
        scenarios,
        details=True,
    )

    tipc_value, tipc_details = evaluate_curves_directly(
        model,
        final_curves,
        scenarios,
        details=True,
    )

    return {
        "n_scenarios": len(scenarios),
        "tip_value": tip_value,
        "tipc_value": tipc_value,
        "improvement": tipc_value - tip_value,
        "tip_imbalance_mwh": expected_imbalance_mwh(
            tip_details,
            run.delta_t_hours,
        ),
        "tipc_imbalance_mwh": expected_imbalance_mwh(
            tipc_details,
            run.delta_t_hours,
        ),
    }


def run_robustness_analysis(run, model, base_curves):
    """Diagnostic stability analysis across independent scenario samples."""
    if not run.robustness_enabled:
        return None

    seeds = run.robustness_seeds or [
        run.random_seed + 101,
        run.random_seed + 202,
        run.random_seed + 303,
    ]

    runs = []

    for seed in seeds:
        scenarios = generate_price_scenarios(
            forecast_prices=run.forecast_prices_eur_per_mwh,
            n_random=run.robustness_random_scenarios,
            seed=seed,
            random_weight=run.scenario_random_weight,
            stress_weight=run.scenario_stress_weight,
            rho=run.scenario_autocorrelation,
            sigma=run.scenario_sigma_eur_per_mwh,
        )

        points, value = optimize_commitment_bid_points(
            model,
            base_curves,
            scenarios,
            max_passes=run.max_coordinate_passes,
        )

        runs.append({
            "seed": seed,
            "points": points,
            "value": value,
        })

    per_mtu = []

    for t in range(len(base_curves)):
        powers = [r["points"][t][0] for r in runs]
        thresholds = [r["points"][t][1] for r in runs]

        counts = {}
        for power in powers:
            counts[power] = counts.get(power, 0) + 1

        dominant_power = max(counts, key=counts.get)
        mean_threshold = sum(thresholds) / len(thresholds)
        variance = sum(
            (x - mean_threshold) ** 2
            for x in thresholds
        ) / len(thresholds)

        per_mtu.append({
            "mtu": t + 1,
            "dominant_power_mw": dominant_power,
            "dominant_power_frequency": counts[dominant_power] / len(powers),
            "mean_threshold_eur_per_mwh": mean_threshold,
            "std_threshold_eur_per_mwh": math.sqrt(variance),
        })

    return {
        "runs": runs,
        "per_mtu": per_mtu,
    }



def _downsample_candidates(candidates, maximum_count):
    """Keep a representative deterministic subset of sorted candidates."""
    candidates = list(candidates)

    if maximum_count <= 0 or len(candidates) <= maximum_count:
        return candidates

    selected = []
    for k in range(maximum_count):
        index = round(
            k * (len(candidates) - 1)
            / (maximum_count - 1)
        )
        selected.append(candidates[index])

    # Preserve order while removing duplicates.
    unique = []
    seen = set()
    for item in selected:
        if item not in seen:
            seen.add(item)
            unique.append(item)

    return unique


def refine_commitment_points_locally(
    run,
    model,
    base_curves,
    scenarios,
    initial_points,
):
    """
    Improve the coordinate-wise solution by jointly testing short adjacent
    MTU blocks.

    For block size 2, both adjacent OFF->ON bid points are changed together.
    This can capture profitable changes that are not attractive one MTU at a
    time.
    """
    if not run.local_block_refinement_enabled:
        value = evaluate_commitment_bid_points(
            model,
            base_curves,
            initial_points,
            scenarios,
        )
        return list(initial_points), value, []

    block_size = max(2, int(run.local_block_size))
    points = list(initial_points)

    current_value = evaluate_commitment_bid_points(
        model,
        base_curves,
        points,
        scenarios,
    )

    accepted_changes = []

    print("\nLOCAL MULTI-MTU REFINEMENT")
    print("-" * 80)
    print(
        f"Block size={block_size}, "
        f"maximum passes={run.local_block_max_passes}"
    )

    for pass_number in range(1, run.local_block_max_passes + 1):
        improved = False
        print(f"\nLocal block pass {pass_number}")

        for start in range(0, len(points) - block_size + 1):
            indices = list(range(start, start + block_size))
            candidate_lists = []

            for t in indices:
                candidates = candidate_commitment_bid_points(
                    model,
                    t,
                    base_curves[t],
                    scenarios,
                )

                # Include the current point even after downsampling.
                candidates = _downsample_candidates(
                    candidates,
                    run.local_block_candidates_per_mtu,
                )

                if points[t] not in candidates:
                    candidates.append(points[t])

                candidate_lists.append(candidates)

            best_combination = tuple(points[t] for t in indices)
            best_value = current_value

            # Product without importing itertools at module scope.
            combinations = [()]
            for candidates in candidate_lists:
                combinations = [
                    prefix + (candidate,)
                    for prefix in combinations
                    for candidate in candidates
                ]

            for combination in combinations:
                if combination == tuple(points[t] for t in indices):
                    continue

                trial = list(points)
                for t, candidate in zip(indices, combination):
                    trial[t] = candidate

                value = evaluate_commitment_bid_points(
                    model,
                    base_curves,
                    trial,
                    scenarios,
                )

                if value > best_value + 1e-6:
                    best_value = value
                    best_combination = combination

            old_combination = tuple(points[t] for t in indices)

            if best_combination != old_combination:
                for t, candidate in zip(indices, best_combination):
                    points[t] = candidate

                accepted_changes.append({
                    "pass": pass_number,
                    "mtus": [t + 1 for t in indices],
                    "old_points": old_combination,
                    "new_points": best_combination,
                    "value_before": current_value,
                    "value_after": best_value,
                })

                print(
                    f"  ACCEPT MTUs {[t + 1 for t in indices]}: "
                    f"{old_combination} -> {best_combination}; "
                    f"value {current_value:,.2f} -> {best_value:,.2f} EUR"
                )

                current_value = best_value
                improved = True

        if not improved:
            print("  No improving adjacent block found.")
            break

    return points, current_value, accepted_changes


def weighted_quantile(values, probabilities, quantile):
    """Probability-weighted quantile for finite scenario outcomes."""
    if not values:
        raise ValueError("values cannot be empty.")

    if len(values) != len(probabilities):
        raise ValueError("values and probabilities must have equal length.")

    quantile = min(1.0, max(0.0, quantile))
    ordered = sorted(zip(values, probabilities), key=lambda item: item[0])
    total_probability = sum(probabilities)

    if total_probability <= 0:
        raise ValueError("Total probability must be positive.")

    target = quantile * total_probability
    cumulative = 0.0

    for value, probability in ordered:
        cumulative += probability
        if cumulative >= target:
            return value

    return ordered[-1][0]


def lower_tail_cvar(values, probabilities, tail_probability):
    """
    Probability-weighted average of the lowest tail_probability fraction.

    This is a lower-tail value metric: a larger result is better.
    """
    if not 0 < tail_probability <= 1:
        raise ValueError("tail_probability must be in (0, 1].")

    ordered = sorted(zip(values, probabilities), key=lambda item: item[0])
    total_probability = sum(probabilities)
    target_mass = tail_probability * total_probability

    accumulated_mass = 0.0
    accumulated_value = 0.0

    for value, probability in ordered:
        remaining = target_mass - accumulated_mass

        if remaining <= 1e-15:
            break

        used_probability = min(probability, remaining)
        accumulated_value += value * used_probability
        accumulated_mass += used_probability

    if accumulated_mass <= 0:
        return ordered[0][0]

    return accumulated_value / accumulated_mass


def calculate_tail_risk_metrics(details, tail_probability):
    values = [row[-1] for row in details]
    probabilities = [row[0].probability for row in details]

    return {
        "worst_case_eur": min(values),
        "lower_quantile_eur": weighted_quantile(
            values,
            probabilities,
            tail_probability,
        ),
        "lower_tail_cvar_eur": lower_tail_cvar(
            values,
            probabilities,
            tail_probability,
        ),
        "tail_probability": tail_probability,
    }


def count_commitment_transitions(schedule):
    starts = 0
    stops = 0
    previous_on = False

    for power in schedule:
        is_on = power > 0

        if not previous_on and is_on:
            starts += 1
        elif previous_on and not is_on:
            stops += 1

        previous_on = is_on

    return starts, stops


def calculate_commitment_statistics(details, delta_t_hours):
    """
    Calculate probability-weighted commitment statistics for both market and
    physical trajectories.
    """
    metrics = {
        "expected_market_starts": 0.0,
        "expected_market_stops": 0.0,
        "expected_market_on_hours": 0.0,
        "expected_physical_starts": 0.0,
        "expected_physical_stops": 0.0,
        "expected_physical_on_hours": 0.0,
    }

    if not details:
        return metrics

    mtu_count = len(details[0][1])
    market_on_probability = [0.0] * mtu_count
    physical_on_probability = [0.0] * mtu_count

    for row in details:
        scenario = row[0]
        market = row[1]
        physical = row[2]
        probability = scenario.probability

        market_starts, market_stops = count_commitment_transitions(market)
        physical_starts, physical_stops = count_commitment_transitions(physical)

        metrics["expected_market_starts"] += probability * market_starts
        metrics["expected_market_stops"] += probability * market_stops
        metrics["expected_market_on_hours"] += probability * sum(
            delta_t_hours for power in market if power > 0
        )

        metrics["expected_physical_starts"] += probability * physical_starts
        metrics["expected_physical_stops"] += probability * physical_stops
        metrics["expected_physical_on_hours"] += probability * sum(
            delta_t_hours for power in physical if power > 0
        )

        for t in range(mtu_count):
            if market[t] > 0:
                market_on_probability[t] += probability
            if physical[t] > 0:
                physical_on_probability[t] += probability

    metrics["market_on_probability_by_mtu"] = market_on_probability
    metrics["physical_on_probability_by_mtu"] = physical_on_probability

    return metrics


def calculate_regret_analysis(model, details):
    """
    Compare each strategy outcome with a perfect-information physical dispatch
    solved separately for that scenario.
    """
    scenario_rows = []
    expected_regret = 0.0
    worst_regret = -math.inf

    for row in details:
        scenario = row[0]
        strategy_value = row[-1]

        (
            perfect_schedule,
            _,
            _,
            _,
            perfect_value,
        ) = optimize_physical_schedule(
            model,
            scenario.prices_eur_per_mwh,
            market_schedule=None,
        )

        regret = perfect_value - strategy_value

        scenario_rows.append({
            "scenario": scenario.name,
            "probability": scenario.probability,
            "strategy_value_eur": strategy_value,
            "perfect_information_value_eur": perfect_value,
            "regret_eur": regret,
            "perfect_schedule": perfect_schedule,
        })

        expected_regret += scenario.probability * regret
        worst_regret = max(worst_regret, regret)

    scenario_rows.sort(
        key=lambda item: item["regret_eur"],
        reverse=True,
    )

    return {
        "expected_regret_eur": expected_regret,
        "worst_regret_eur": worst_regret,
        "worst_scenarios": scenario_rows[:10],
        "all_scenarios": scenario_rows,
    }


def calculate_adjustment_attribution(
    model,
    base_curves,
    final_points,
    base_points,
    scenarios,
):
    """
    Revert one final compensated bid point at a time to its deterministic TIP
    value. The value loss estimates the contribution of that adjustment in the
    context of all other final adjustments.
    """
    final_value = evaluate_commitment_bid_points(
        model,
        base_curves,
        final_points,
        scenarios,
    )

    rows = []

    for t in range(len(final_points)):
        if final_points[t] == base_points[t]:
            contribution = 0.0
            reverted_value = final_value
        else:
            reverted = list(final_points)
            reverted[t] = base_points[t]

            reverted_value = evaluate_commitment_bid_points(
                model,
                base_curves,
                reverted,
                scenarios,
            )

            contribution = final_value - reverted_value

        rows.append({
            "mtu": t + 1,
            "base_point": base_points[t],
            "final_point": final_points[t],
            "attributed_value_eur": contribution,
            "reverted_strategy_value_eur": reverted_value,
        })

    rows.sort(
        key=lambda item: item["attributed_value_eur"],
        reverse=True,
    )

    return {
        "final_strategy_value_eur": final_value,
        "per_mtu": rows,
    }


def add_confidence_scores(run, robustness, final_points):
    """
    Convert robustness diagnostics into a 0--1 confidence score for every
    final compensated bid point.

    Quantity confidence is the frequency with which the final quantity appears.
    Threshold confidence decays exponentially with threshold standard deviation.
    """
    if robustness is None:
        return None

    confidence_rows = []

    for t, final_point in enumerate(final_points):
        final_power, final_threshold = final_point
        runs = robustness["runs"]

        quantity_frequency = sum(
            1
            for item in runs
            if abs(item["points"][t][0] - final_power) <= 1e-9
        ) / len(runs)

        thresholds_for_same_quantity = [
            item["points"][t][1]
            for item in runs
            if abs(item["points"][t][0] - final_power) <= 1e-9
        ]

        if thresholds_for_same_quantity:
            mean_threshold = (
                sum(thresholds_for_same_quantity)
                / len(thresholds_for_same_quantity)
            )
            variance = sum(
                (value - mean_threshold) ** 2
                for value in thresholds_for_same_quantity
            ) / len(thresholds_for_same_quantity)
            threshold_std = math.sqrt(variance)
        else:
            mean_threshold = math.nan
            threshold_std = math.inf

        scale = max(
            1e-9,
            run.confidence_threshold_scale_eur_per_mwh,
        )
        threshold_confidence = math.exp(-threshold_std / scale)

        score = (
            run.confidence_quantity_weight * quantity_frequency
            + run.confidence_threshold_weight * threshold_confidence
        )

        if score >= 0.80:
            label = "high"
        elif score >= 0.55:
            label = "medium"
        else:
            label = "low"

        confidence_rows.append({
            "mtu": t + 1,
            "final_power_mw": final_power,
            "final_threshold_eur_per_mwh": final_threshold,
            "quantity_frequency": quantity_frequency,
            "threshold_mean_eur_per_mwh": mean_threshold,
            "threshold_std_eur_per_mwh": threshold_std,
            "confidence_score": score,
            "confidence_label": label,
        })

    return confidence_rows



def refine_threshold_neighborhoods(
    run,
    model,
    base_curves,
    scenarios,
    initial_points,
):
    """
    Refine commitment thresholds around the current optimized values while
    keeping the optimized commitment quantities fixed.
    """
    if not run.threshold_neighborhood_enabled:
        value = evaluate_commitment_bid_points(
            model,
            base_curves,
            initial_points,
            scenarios,
        )
        return list(initial_points), value, []

    points = list(initial_points)
    current_value = evaluate_commitment_bid_points(
        model,
        base_curves,
        points,
        scenarios,
    )
    changes = []

    print("\nTHRESHOLD NEIGHBORHOOD SEARCH")
    print("-" * 80)

    for level in range(run.threshold_neighborhood_levels):
        step = (
            run.threshold_neighborhood_initial_step_eur_per_mwh
            / (2 ** level)
        )

        print(f"  Level {level + 1}: step={step:.4f} EUR/MWh")

        for t in range(len(points)):
            power, threshold = points[t]
            best_threshold = threshold
            best_value = current_value

            for offset in range(
                -run.threshold_neighborhood_points_each_side,
                run.threshold_neighborhood_points_each_side + 1,
            ):
                candidate_threshold = threshold + offset * step

                if abs(candidate_threshold - threshold) <= 1e-12:
                    continue

                trial = list(points)
                trial[t] = (power, candidate_threshold)

                candidate_curves = reconstruct_and_clean_final_curves(
                    base_curves,
                    trial,
                )

                valid = all(
                    validate_curve_monotonicity(curve)[0]
                    for curve in candidate_curves
                )
                if not valid:
                    continue

                value = evaluate_curves_directly(
                    model,
                    candidate_curves,
                    scenarios,
                )

                if value > best_value + 1e-6:
                    best_value = value
                    best_threshold = candidate_threshold

            if abs(best_threshold - threshold) > 1e-12:
                old_point = points[t]
                points[t] = (power, best_threshold)
                changes.append({
                    "level": level + 1,
                    "mtu": t + 1,
                    "old_point": old_point,
                    "new_point": points[t],
                    "value_before": current_value,
                    "value_after": best_value,
                })
                current_value = best_value
                print(
                    f"    MTU {t+1}: threshold "
                    f"{threshold:.4f} -> {best_threshold:.4f}; "
                    f"value={current_value:,.2f} EUR"
                )

    return points, current_value, changes


def bootstrap_commitment_confidence_intervals(
    run,
    model,
    base_curves,
    scenarios,
    final_points,
):
    """
    Bootstrap scenario resampling for empirical confidence intervals of the
    optimized commitment quantity and threshold.
    """
    if not run.bootstrap_enabled:
        return None

    rng = random.Random(run.bootstrap_seed)
    scenario_count = len(scenarios)
    samples = []

    probabilities = [s.probability for s in scenarios]
    total_probability = sum(probabilities)
    normalized = [p / total_probability for p in probabilities]

    cumulative = []
    running = 0.0
    for p in normalized:
        running += p
        cumulative.append(running)

    def draw_index():
        u = rng.random()
        for i, c in enumerate(cumulative):
            if u <= c:
                return i
        return scenario_count - 1

    for b in range(run.bootstrap_samples):
        counts = [0] * scenario_count
        for _ in range(scenario_count):
            counts[draw_index()] += 1

        sampled_scenarios = []
        for i, count in enumerate(counts):
            if count == 0:
                continue
            original = scenarios[i]
            sampled_scenarios.append(
                Scenario(
                    name=f"Bootstrap_{b}_{original.name}",
                    prices_eur_per_mwh=list(original.prices_eur_per_mwh),
                    probability=count / scenario_count,
                )
            )

        points, _ = optimize_commitment_bid_points(
            model,
            base_curves,
            sampled_scenarios,
            max_passes=max(1, min(3, run.max_coordinate_passes)),
        )
        samples.append(points)

    alpha = 1.0 - run.bootstrap_confidence_level
    lower_q = alpha / 2.0
    upper_q = 1.0 - alpha / 2.0

    per_mtu = []
    for t in range(len(final_points)):
        powers = sorted(points[t][0] for points in samples)
        thresholds = sorted(points[t][1] for points in samples)

        def empirical_quantile(values, q):
            if len(values) == 1:
                return values[0]
            idx = q * (len(values) - 1)
            lo = int(math.floor(idx))
            hi = int(math.ceil(idx))
            if lo == hi:
                return values[lo]
            weight = idx - lo
            return values[lo] * (1 - weight) + values[hi] * weight

        per_mtu.append({
            "mtu": t + 1,
            "power_ci_low_mw": empirical_quantile(powers, lower_q),
            "power_ci_high_mw": empirical_quantile(powers, upper_q),
            "threshold_ci_low_eur_per_mwh": empirical_quantile(
                thresholds, lower_q
            ),
            "threshold_ci_high_eur_per_mwh": empirical_quantile(
                thresholds, upper_q
            ),
            "confidence_level": run.bootstrap_confidence_level,
            "final_point": final_points[t],
        })

    return {
        "samples": samples,
        "per_mtu": per_mtu,
        "confidence_level": run.bootstrap_confidence_level,
    }


def calculate_pair_interaction_attribution(
    run,
    model,
    base_curves,
    final_points,
    base_points,
    scenarios,
):
    """
    Pair interaction:
        I_ij = loss when both are reverted
               - loss when i alone is reverted
               - loss when j alone is reverted.

    Positive interaction means the two compensated adjustments reinforce each
    other.
    """
    if not run.interaction_attribution_enabled:
        return None

    final_value = evaluate_commitment_bid_points(
        model,
        base_curves,
        final_points,
        scenarios,
    )

    single_losses = {}
    for i in range(len(final_points)):
        reverted = list(final_points)
        reverted[i] = base_points[i]
        reverted_value = evaluate_commitment_bid_points(
            model,
            base_curves,
            reverted,
            scenarios,
        )
        single_losses[i] = final_value - reverted_value

    matrix = [
        [0.0 for _ in range(len(final_points))]
        for _ in range(len(final_points))
    ]
    pairs = []

    for i in range(len(final_points)):
        for j in range(i + 1, len(final_points)):
            if j - i > run.interaction_max_distance:
                continue

            reverted = list(final_points)
            reverted[i] = base_points[i]
            reverted[j] = base_points[j]

            reverted_value = evaluate_commitment_bid_points(
                model,
                base_curves,
                reverted,
                scenarios,
            )

            joint_loss = final_value - reverted_value
            interaction = (
                joint_loss
                - single_losses[i]
                - single_losses[j]
            )

            matrix[i][j] = interaction
            matrix[j][i] = interaction

            pairs.append({
                "mtu_i": i + 1,
                "mtu_j": j + 1,
                "interaction_eur": interaction,
                "joint_loss_eur": joint_loss,
                "single_loss_i_eur": single_losses[i],
                "single_loss_j_eur": single_losses[j],
            })

    pairs.sort(
        key=lambda row: abs(row["interaction_eur"]),
        reverse=True,
    )

    return {
        "matrix": matrix,
        "pairs": pairs,
        "single_losses": single_losses,
    }


def plot_temporal_interaction_heatmap(interaction, output_dir):
    if interaction is None:
        return None

    matrix = interaction["matrix"]
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(1, 1, 1)
    image = ax.imshow(matrix, aspect="auto")
    fig.colorbar(image, ax=ax, label="Interaction value [EUR]")
    ax.set_xlabel("MTU")
    ax.set_ylabel("MTU")
    ax.set_title("Temporal interaction attribution")
    ticks = list(range(len(matrix)))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([i + 1 for i in ticks])
    ax.set_yticklabels([i + 1 for i in ticks])

    path = Path(output_dir) / "temporal_interaction_heatmap.png"
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _scenario_features(scenario):
    prices = scenario.prices_eur_per_mwh
    mean_price = sum(prices) / len(prices)
    variance = sum(
        (p - mean_price) ** 2
        for p in prices
    ) / len(prices)
    std_price = math.sqrt(variance)
    minimum = min(prices)
    maximum = max(prices)
    slope = prices[-1] - prices[0]
    alternating = sum(
        abs(prices[t] - prices[t - 1])
        for t in range(1, len(prices))
    ) / max(1, len(prices) - 1)

    return [
        mean_price,
        std_price,
        minimum,
        maximum,
        slope,
        alternating,
    ]


def cluster_scenarios(run, scenarios, tip_details, tipc_details):
    """
    Small deterministic k-means implementation using price-path summary
    features. Returns cluster-level TIP/TIP-C performance diagnostics.
    """
    if not run.scenario_clustering_enabled:
        return None

    k = max(1, min(run.scenario_cluster_count, len(scenarios)))
    features = [_scenario_features(s) for s in scenarios]
    dimension = len(features[0])

    means = [
        sum(row[d] for row in features) / len(features)
        for d in range(dimension)
    ]
    stds = []
    for d in range(dimension):
        variance = sum(
            (row[d] - means[d]) ** 2
            for row in features
        ) / len(features)
        stds.append(max(1e-9, math.sqrt(variance)))

    standardized = [
        [
            (row[d] - means[d]) / stds[d]
            for d in range(dimension)
        ]
        for row in features
    ]

    # Deterministic initial centroids spread across sorted mean price.
    order = sorted(
        range(len(scenarios)),
        key=lambda i: features[i][0],
    )
    centroids = []
    for c in range(k):
        idx = round(c * (len(order) - 1) / max(1, k - 1))
        centroids.append(list(standardized[order[idx]]))

    assignments = [0] * len(scenarios)

    for _ in range(run.scenario_cluster_iterations):
        changed = False

        for i, row in enumerate(standardized):
            distances = [
                sum(
                    (row[d] - centroid[d]) ** 2
                    for d in range(dimension)
                )
                for centroid in centroids
            ]
            cluster = min(range(k), key=lambda c: distances[c])
            if assignments[i] != cluster:
                assignments[i] = cluster
                changed = True

        new_centroids = []
        for c in range(k):
            members = [
                standardized[i]
                for i in range(len(standardized))
                if assignments[i] == c
            ]
            if not members:
                new_centroids.append(list(centroids[c]))
            else:
                new_centroids.append([
                    sum(row[d] for row in members) / len(members)
                    for d in range(dimension)
                ])
        centroids = new_centroids

        if not changed:
            break

    clusters = []
    for c in range(k):
        indices = [
            i for i, assignment in enumerate(assignments)
            if assignment == c
        ]
        probability = sum(
            scenarios[i].probability
            for i in indices
        )
        if probability <= 0:
            continue

        tip_value = sum(
            scenarios[i].probability * tip_details[i][-1]
            for i in indices
        ) / probability
        tipc_value = sum(
            scenarios[i].probability * tipc_details[i][-1]
            for i in indices
        ) / probability

        centroid_features = [
            sum(
                scenarios[i].probability * features[i][d]
                for i in indices
            ) / probability
            for d in range(dimension)
        ]

        clusters.append({
            "cluster": c + 1,
            "scenario_count": len(indices),
            "probability": probability,
            "mean_price_eur_per_mwh": centroid_features[0],
            "price_std_eur_per_mwh": centroid_features[1],
            "minimum_price_eur_per_mwh": centroid_features[2],
            "maximum_price_eur_per_mwh": centroid_features[3],
            "end_minus_start_eur_per_mwh": centroid_features[4],
            "average_price_change_eur_per_mwh": centroid_features[5],
            "tip_value_eur": tip_value,
            "tipc_value_eur": tipc_value,
            "tipc_gain_eur": tipc_value - tip_value,
        })

    clusters.sort(key=lambda row: row["mean_price_eur_per_mwh"])
    return {
        "assignments": assignments,
        "clusters": clusters,
    }


def calculate_pareto_analysis(
    run,
    model,
    base_curves,
    final_points,
    scenarios,
):
    """
    Build a diagnostic expected-value / expected-start Pareto frontier by
    evaluating the final bid points under several additional per-start penalty
    values during physical redispatch.
    """
    if not run.pareto_enabled:
        return None

    penalties = run.pareto_start_penalties_eur or [
        0.0,
        100.0,
        250.0,
        500.0,
        1000.0,
        2000.0,
    ]

    curves = reconstruct_and_clean_final_curves(
        base_curves,
        final_points,
    )
    original_start_cost = model.config.start_cost_eur
    rows = []

    try:
        for extra_penalty in penalties:
            model.config.start_cost_eur = (
                original_start_cost + extra_penalty
            )

            value, details = evaluate_curves_directly(
                model,
                curves,
                scenarios,
                details=True,
            )
            stats = calculate_commitment_statistics(
                details,
                run.delta_t_hours,
            )

            rows.append({
                "additional_start_penalty_eur": extra_penalty,
                "expected_value_eur": value,
                "expected_physical_starts": (
                    stats["expected_physical_starts"]
                ),
                "expected_physical_on_hours": (
                    stats["expected_physical_on_hours"]
                ),
            })
    finally:
        model.config.start_cost_eur = original_start_cost

    frontier = []
    for row in sorted(
        rows,
        key=lambda item: item["expected_physical_starts"],
    ):
        dominated = any(
            other["expected_physical_starts"]
            <= row["expected_physical_starts"] + 1e-12
            and other["expected_value_eur"]
            >= row["expected_value_eur"] - 1e-12
            and (
                other["expected_physical_starts"]
                < row["expected_physical_starts"] - 1e-12
                or other["expected_value_eur"]
                > row["expected_value_eur"] + 1e-12
            )
            for other in rows
        )
        if not dominated:
            frontier.append(row)

    return {
        "all_points": rows,
        "frontier": frontier,
    }


def generate_automatic_warnings(
    run,
    base_points,
    final_points,
    confidence,
    attribution,
    bootstrap,
    interaction,
):
    warnings = []

    confidence_by_mtu = {
        row["mtu"]: row
        for row in (confidence or [])
    }
    attribution_by_mtu = {
        row["mtu"]: row
        for row in attribution["per_mtu"]
    } if attribution else {}

    for t, (base_point, final_point) in enumerate(
        zip(base_points, final_points),
        start=1,
    ):
        base_power, base_threshold = base_point
        final_power, final_threshold = final_point

        conf = confidence_by_mtu.get(t)
        if conf is not None:
            if conf["confidence_score"] < run.warning_confidence_threshold:
                warnings.append({
                    "mtu": t,
                    "severity": "warning",
                    "type": "low_confidence",
                    "message": (
                        f"Confidence score {conf['confidence_score']:.3f} "
                        f"is below {run.warning_confidence_threshold:.3f}."
                    ),
                })

            if (
                conf["threshold_std_eur_per_mwh"]
                > run.warning_threshold_std_eur_per_mwh
            ):
                warnings.append({
                    "mtu": t,
                    "severity": "warning",
                    "type": "unstable_threshold",
                    "message": (
                        f"Threshold standard deviation "
                        f"{conf['threshold_std_eur_per_mwh']:.2f} EUR/MWh "
                        f"is high."
                    ),
                })

        if abs(final_threshold - base_threshold) > (
            run.warning_large_threshold_shift_eur_per_mwh
        ):
            warnings.append({
                "mtu": t,
                "severity": "review",
                "type": "large_threshold_shift",
                "message": (
                    f"Threshold shifted by "
                    f"{final_threshold - base_threshold:+.2f} EUR/MWh."
                ),
            })

        if abs(final_power - base_power) > (
            run.warning_large_quantity_shift_mw
        ):
            warnings.append({
                "mtu": t,
                "severity": "review",
                "type": "large_quantity_shift",
                "message": (
                    f"Commitment quantity shifted by "
                    f"{final_power - base_power:+.1f} MW."
                ),
            })

        attr = attribution_by_mtu.get(t)
        if (
            attr is not None
            and attr["attributed_value_eur"]
            < run.warning_negative_attribution_eur
        ):
            warnings.append({
                "mtu": t,
                "severity": "warning",
                "type": "negative_attribution",
                "message": (
                    f"Adjustment attribution is "
                    f"{attr['attributed_value_eur']:.2f} EUR."
                ),
            })

    if interaction is not None:
        for pair in interaction["pairs"][:10]:
            if abs(pair["interaction_eur"]) > 100.0:
                warnings.append({
                    "mtu": f"{pair['mtu_i']}-{pair['mtu_j']}",
                    "severity": "info",
                    "type": "strong_interaction",
                    "message": (
                        f"Strong temporal interaction "
                        f"{pair['interaction_eur']:+.2f} EUR."
                    ),
                })

    return warnings


def run_tip_c_experiment(run: RunConfig):
    """
    Execute one complete TIP-C experiment using a RunConfig.

    Returns a dictionary containing the main results so several experiments can
    be run and compared programmatically.
    """
    if not run.forecast_prices_eur_per_mwh:
        raise ValueError("forecast_prices_eur_per_mwh cannot be empty.")

    if run.delta_t_hours <= 0:
        raise ValueError("delta_t_hours must be positive.")

    if run.n_random_scenarios < 1:
        raise ValueError("n_random_scenarios must be at least 1.")

    if abs(
        run.scenario_random_weight
        + run.scenario_stress_weight
        - 1.0
    ) > 1e-9:
        raise ValueError(
            "scenario_random_weight + scenario_stress_weight must equal 1."
        )

    config = PlantConfig(
        max_power_mw=run.max_power_mw,
        max_flow_m3s=run.max_flow_m3s,
        water_value_eur_per_m3=run.water_value_eur_per_m3,
        start_cost_eur=run.start_cost_eur,
        stop_cost_eur=run.stop_cost_eur,
        imbalance_cost_eur_per_mwh=run.imbalance_cost_eur_per_mwh,
        min_up_mtus=run.min_up_mtus,
        min_down_mtus=run.min_down_mtus,
        delta_t_hours=run.delta_t_hours,
    )

    points = [
        OperatingPoint(power_mw=p, efficiency=eta)
        for p, eta in run.operating_points
    ]

    model = HydroModel(config, points)
    forecast = list(run.forecast_prices_eur_per_mwh)

    print("\n" + "#" * 90)
    print(f"TIP-C RUN: {run.name}")
    print("#" * 90)

    print("\nRUN PARAMETERS")
    print(f"MTUs:                    {len(forecast)}")
    print(f"MTU duration:            {run.delta_t_hours:.3f} h")
    print(f"Forecast prices:         {[round(x, 2) for x in forecast]}")
    print(f"Operating points:        {run.operating_points}")
    print(f"Water value:             {run.water_value_eur_per_m3:.5f} EUR/m3")
    print(f"Start cost:              {run.start_cost_eur:.2f} EUR")
    print(f"Stop cost:               {run.stop_cost_eur:.2f} EUR")
    print(
        f"Imbalance penalty:       "
        f"{run.imbalance_cost_eur_per_mwh:.2f} EUR/MWh"
    )
    print(
        f"Minimum up/down:         "
        f"{run.min_up_mtus}/{run.min_down_mtus} MTUs"
    )
    print(f"Random scenarios:        {run.n_random_scenarios}")
    print(f"Scenario seed:           {run.random_seed}")
    print(
        f"Scenario AR(1):          rho={run.scenario_autocorrelation:.3f}, "
        f"sigma={run.scenario_sigma_eur_per_mwh:.2f} EUR/MWh"
    )

    print("\nPLANT ECONOMICS")
    for p in model.power_levels:
        if p > 0:
            print(
                f"  P={p:6.1f} MW | "
                f"flow={model.flow_m3s(p):7.2f} m3/s | "
                f"water value={model.water_value_eur_per_mwh(p):7.2f} EUR/MWh"
            )

    # Stage 1
    reference, reference_objective = stage_1_reference_plan(
        model,
        forecast,
    )

    # Stage 2
    base_curves = stage_2_tip(
        model,
        forecast,
        reference,
    )
    print_curves(
        "DETERMINISTIC TIP BID CURVES",
        base_curves,
    )

    # Stage 3 scenarios
    scenarios = generate_price_scenarios(
        forecast_prices=forecast,
        n_random=run.n_random_scenarios,
        seed=run.random_seed,
        random_weight=run.scenario_random_weight,
        stress_weight=run.scenario_stress_weight,
        rho=run.scenario_autocorrelation,
        sigma=run.scenario_sigma_eur_per_mwh,
    )

    base_commitment_points = [
        (
            float(first_positive_power(c)),
            float(first_positive_threshold(c)),
        )
        for c in base_curves
    ]

    optimized_commitment_points, optimized_value = (
        optimize_commitment_bid_points(
            model,
            base_curves,
            scenarios,
            max_passes=run.max_coordinate_passes,
        )
    )

    (
        optimized_commitment_points,
        optimized_value,
        local_block_changes,
    ) = refine_commitment_points_locally(
        run,
        model,
        base_curves,
        scenarios,
        optimized_commitment_points,
    )

    (
        optimized_commitment_points,
        optimized_value,
        threshold_neighborhood_changes,
    ) = refine_threshold_neighborhoods(
        run,
        model,
        base_curves,
        scenarios,
        optimized_commitment_points,
    )

    candidate_final_curves = reconstruct_and_clean_final_curves(
        base_curves,
        optimized_commitment_points,
    )

    print("\nFINAL CURVE VALIDATION")
    print("-" * 80)

    for t, curve in enumerate(candidate_final_curves):
        valid, issues = validate_curve_monotonicity(curve)

        if not valid:
            print(f"  MTU {t+1}: INVALID")
            for issue in issues:
                print(f"    - {issue}")
            raise RuntimeError(
                f"Final TIP-C bid curve for MTU {t+1} is not monotone."
            )

        print(f"  MTU {t+1}: valid monotone bid curve")

    print_curves(
        "CANDIDATE FINAL TIP-C BID CURVES",
        candidate_final_curves,
    )

    base_value, base_details = evaluate_commitment_bid_points(
        model,
        base_curves,
        base_commitment_points,
        scenarios,
        details=True,
    )

    final_value, final_details = evaluate_curves_directly(
        model,
        candidate_final_curves,
        scenarios,
        details=True,
    )

    expected_tip_imbalance = sum(
        row[0].probability
        * sum(
            abs(p_phys - p_market) * config.delta_t_hours
            for p_phys, p_market in zip(row[2], row[1])
        )
        for row in base_details
    )

    expected_tipc_imbalance = sum(
        row[0].probability
        * sum(
            abs(p_phys - p_market) * config.delta_t_hours
            for p_phys, p_market in zip(row[2], row[1])
        )
        for row in final_details
    )


    in_sample_improvement = final_value - base_value

    print("\nPOST-PROCESSING ACCEPTANCE")
    print("-" * 80)
    print(
        f"Required minimum improvement: "
        f"{run.minimum_expected_value_improvement_eur:.2f} EUR"
    )
    print(
        f"Observed in-sample improvement: "
        f"{in_sample_improvement:.2f} EUR"
    )

    if (
        in_sample_improvement
        >= run.minimum_expected_value_improvement_eur
    ):
        final_curves = candidate_final_curves
        accepted_tipc_adjustment = True
        print("TIP-C adjustment accepted.")
    else:
        final_curves = base_curves
        optimized_commitment_points = base_commitment_points
        final_value = base_value
        final_details = base_details
        expected_tipc_imbalance = expected_tip_imbalance
        accepted_tipc_adjustment = False
        print(
            "TIP-C adjustment rejected; improvement is below the configured "
            "minimum. Final curves revert to deterministic TIP."
        )

    oos_validation = run_out_of_sample_validation(
        run,
        model,
        base_curves,
        final_curves,
    )

    print("\nOUT-OF-SAMPLE VALIDATION")
    print("-" * 80)
    print(
        f"Validation scenarios:      "
        f"{oos_validation['n_scenarios']}"
    )
    print(
        f"TIP expected value:        "
        f"{oos_validation['tip_value']:,.2f} EUR"
    )
    print(
        f"TIP-C expected value:      "
        f"{oos_validation['tipc_value']:,.2f} EUR"
    )
    print(
        f"Out-of-sample improvement: "
        f"{oos_validation['improvement']:,.2f} EUR"
    )
    print(
        f"TIP imbalance:             "
        f"{oos_validation['tip_imbalance_mwh']:,.2f} MWh"
    )
    print(
        f"TIP-C imbalance:           "
        f"{oos_validation['tipc_imbalance_mwh']:,.2f} MWh"
    )

    robustness = run_robustness_analysis(
        run,
        model,
        base_curves,
    )

    if robustness is not None:
        print("\nROBUSTNESS / STABILITY ANALYSIS")
        print("-" * 80)

        for row in robustness["per_mtu"]:
            print(
                f"  MTU {row['mtu']}: "
                f"dominant quantity="
                f"{row['dominant_power_mw']:.1f} MW "
                f"(frequency={row['dominant_power_frequency']:.2f}), "
                f"threshold mean="
                f"{row['mean_threshold_eur_per_mwh']:.2f} EUR/MWh, "
                f"threshold std="
                f"{row['std_threshold_eur_per_mwh']:.2f}"
            )


    regret_tip = calculate_regret_analysis(
        model,
        base_details,
    )
    regret_tipc = calculate_regret_analysis(
        model,
        final_details,
    )

    print("\nREGRET ANALYSIS")
    print("-" * 80)
    print(
        f"Expected regret, TIP:   "
        f"{regret_tip['expected_regret_eur']:,.2f} EUR"
    )
    print(
        f"Expected regret, TIP-C: "
        f"{regret_tipc['expected_regret_eur']:,.2f} EUR"
    )
    print(
        f"Worst regret, TIP:      "
        f"{regret_tip['worst_regret_eur']:,.2f} EUR"
    )
    print(
        f"Worst regret, TIP-C:    "
        f"{regret_tipc['worst_regret_eur']:,.2f} EUR"
    )

    tail_tip = calculate_tail_risk_metrics(
        base_details,
        run.tail_risk_probability,
    )
    tail_tipc = calculate_tail_risk_metrics(
        final_details,
        run.tail_risk_probability,
    )

    print("\nTAIL-RISK METRICS")
    print("-" * 80)
    print(
        f"Lower-tail probability: "
        f"{100.0 * run.tail_risk_probability:.1f}%"
    )
    print(
        f"Worst-case value, TIP:   "
        f"{tail_tip['worst_case_eur']:,.2f} EUR"
    )
    print(
        f"Worst-case value, TIP-C: "
        f"{tail_tipc['worst_case_eur']:,.2f} EUR"
    )
    print(
        f"Lower quantile, TIP:      "
        f"{tail_tip['lower_quantile_eur']:,.2f} EUR"
    )
    print(
        f"Lower quantile, TIP-C:    "
        f"{tail_tipc['lower_quantile_eur']:,.2f} EUR"
    )
    print(
        f"Lower-tail CVaR, TIP:     "
        f"{tail_tip['lower_tail_cvar_eur']:,.2f} EUR"
    )
    print(
        f"Lower-tail CVaR, TIP-C:   "
        f"{tail_tipc['lower_tail_cvar_eur']:,.2f} EUR"
    )

    commitment_tip = calculate_commitment_statistics(
        base_details,
        run.delta_t_hours,
    )
    commitment_tipc = calculate_commitment_statistics(
        final_details,
        run.delta_t_hours,
    )

    print("\nCOMMITMENT STATISTICS")
    print("-" * 80)
    print(
        f"Expected market starts:   "
        f"TIP={commitment_tip['expected_market_starts']:.3f}, "
        f"TIP-C={commitment_tipc['expected_market_starts']:.3f}"
    )
    print(
        f"Expected market stops:    "
        f"TIP={commitment_tip['expected_market_stops']:.3f}, "
        f"TIP-C={commitment_tipc['expected_market_stops']:.3f}"
    )
    print(
        f"Expected physical starts: "
        f"TIP={commitment_tip['expected_physical_starts']:.3f}, "
        f"TIP-C={commitment_tipc['expected_physical_starts']:.3f}"
    )
    print(
        f"Expected physical stops:  "
        f"TIP={commitment_tip['expected_physical_stops']:.3f}, "
        f"TIP-C={commitment_tipc['expected_physical_stops']:.3f}"
    )
    print(
        f"Expected physical ON time:"
        f" TIP={commitment_tip['expected_physical_on_hours']:.3f} h, "
        f"TIP-C={commitment_tipc['expected_physical_on_hours']:.3f} h"
    )

    attribution = calculate_adjustment_attribution(
        model,
        base_curves,
        optimized_commitment_points,
        base_commitment_points,
        scenarios,
    )

    print("\nADJUSTMENT ATTRIBUTION")
    print("-" * 80)
    for row in attribution["per_mtu"]:
        print(
            f"  MTU {row['mtu']}: "
            f"{row['base_point']} -> {row['final_point']}, "
            f"attributed value="
            f"{row['attributed_value_eur']:,.2f} EUR"
        )

    confidence = add_confidence_scores(
        run,
        robustness,
        optimized_commitment_points,
    )

    if confidence is not None:
        print("\nCONFIDENCE FOR COMPENSATED BID POINTS")
        print("-" * 80)
        for row in confidence:
            print(
                f"  MTU {row['mtu']}: "
                f"score={row['confidence_score']:.3f} "
                f"({row['confidence_label']}), "
                f"quantity frequency="
                f"{row['quantity_frequency']:.2f}, "
                f"threshold std="
                f"{row['threshold_std_eur_per_mwh']:.2f} EUR/MWh"
            )


    bootstrap = bootstrap_commitment_confidence_intervals(
        run,
        model,
        base_curves,
        scenarios,
        optimized_commitment_points,
    )

    if bootstrap is not None:
        print("\nBOOTSTRAP CONFIDENCE INTERVALS")
        print("-" * 80)
        for row in bootstrap["per_mtu"]:
            print(
                f"  MTU {row['mtu']}: "
                f"power CI=[{row['power_ci_low_mw']:.1f}, "
                f"{row['power_ci_high_mw']:.1f}] MW, "
                f"threshold CI=["
                f"{row['threshold_ci_low_eur_per_mwh']:.2f}, "
                f"{row['threshold_ci_high_eur_per_mwh']:.2f}] EUR/MWh"
            )

    interaction = calculate_pair_interaction_attribution(
        run,
        model,
        base_curves,
        optimized_commitment_points,
        base_commitment_points,
        scenarios,
    )

    if interaction is not None:
        print("\nINTERACTION ATTRIBUTION")
        print("-" * 80)
        for row in interaction["pairs"][:10]:
            print(
                f"  MTUs {row['mtu_i']}-{row['mtu_j']}: "
                f"interaction={row['interaction_eur']:+.2f} EUR"
            )

    scenario_clusters = cluster_scenarios(
        run,
        scenarios,
        base_details,
        final_details,
    )

    if scenario_clusters is not None:
        print("\nSCENARIO CLUSTERS")
        print("-" * 80)
        for row in scenario_clusters["clusters"]:
            print(
                f"  Cluster {row['cluster']}: "
                f"n={row['scenario_count']}, "
                f"p={row['probability']:.3f}, "
                f"mean price={row['mean_price_eur_per_mwh']:.2f}, "
                f"TIP-C gain={row['tipc_gain_eur']:.2f} EUR"
            )

    pareto = calculate_pareto_analysis(
        run,
        model,
        base_curves,
        optimized_commitment_points,
        scenarios,
    )

    if pareto is not None:
        print("\nPARETO ANALYSIS: EXPECTED VALUE VS EXPECTED STARTS")
        print("-" * 80)
        for row in pareto["frontier"]:
            print(
                f"  Extra start penalty="
                f"{row['additional_start_penalty_eur']:.2f} EUR, "
                f"value={row['expected_value_eur']:,.2f} EUR, "
                f"starts={row['expected_physical_starts']:.3f}"
            )

    warnings = generate_automatic_warnings(
        run,
        base_commitment_points,
        optimized_commitment_points,
        confidence,
        attribution,
        bootstrap,
        interaction,
    )

    print("\nAUTOMATIC WARNINGS")
    print("-" * 80)
    if not warnings:
        print("  No warnings.")
    else:
        for warning in warnings:
            print(
                f"  [{warning['severity'].upper()}] "
                f"MTU {warning['mtu']} - "
                f"{warning['message']}"
            )

    print("\n" + "=" * 80)
    print("FINAL COMPARISON")
    print("=" * 80)
    print(f"Reference objective:            {reference_objective:,.2f} EUR")
    print(f"Expected strategy value, TIP:   {base_value:,.2f} EUR")
    print(f"Expected strategy value, TIP-C: {final_value:,.2f} EUR")
    print(f"Improvement:                    {final_value-base_value:,.2f} EUR")
    print(f"Expected imbalance, TIP:        {expected_tip_imbalance:,.2f} MWh")
    print(f"Expected imbalance, TIP-C:      {expected_tipc_imbalance:,.2f} MWh")

    print("\nCommitment bid-point changes:")
    for t, (base_point, final_point) in enumerate(
        zip(base_commitment_points, optimized_commitment_points)
    ):
        p0, b0 = base_point
        p1, b1 = final_point
        print(
            f"  MTU {t+1}: "
            f"{p0:6.1f} MW @ {b0:8.3f} "
            f"-> {p1:6.1f} MW @ {b1:8.3f} EUR/MWh"
        )

    n_examples = max(0, min(run.print_scenario_examples, len(base_details)))
    if n_examples:
        print(
            f"\nExample scenario details "
            f"(first {n_examples}):"
        )
        for base_row, final_row in zip(
            base_details[:n_examples],
            final_details[:n_examples],
        ):
            s = base_row[0]
            print(f"\n{s.name}, p={s.probability:.4f}")
            print(
                "  Prices:         ",
                [round(x, 1) for x in s.prices_eur_per_mwh],
            )
            print("  TIP market:     ", base_row[1])
            print("  TIP physical:   ", base_row[2])
            print("  TIP-C market:   ", final_row[1])
            print("  TIP-C physical: ", final_row[2])

    run_dir = Path(run.output_directory) / run.name.replace(" ", "_")
    run_dir.mkdir(parents=True, exist_ok=True)

    if run.make_graphs:
        create_all_graphs(
            forecast=forecast,
            reference=reference,
            base_curves=base_curves,
            final_curves=final_curves,
            base_points=base_commitment_points,
            optimized_points=optimized_commitment_points,
            output_dir=run_dir,
        )

        interaction_heatmap_path = plot_temporal_interaction_heatmap(
            interaction,
            run_dir,
        )
        if interaction_heatmap_path is not None:
            print(interaction_heatmap_path)

    return {
        "run_name": run.name,
        "forecast_prices": forecast,
        "reference_schedule": reference,
        "reference_objective": reference_objective,
        "base_curves": base_curves,
        "final_curves": final_curves,
        "accepted_tipc_adjustment": accepted_tipc_adjustment,
        "out_of_sample_validation": oos_validation,
        "robustness": robustness,
        "local_block_changes": local_block_changes,
        "regret_tip": regret_tip,
        "regret_tipc": regret_tipc,
        "tail_risk_tip": tail_tip,
        "tail_risk_tipc": tail_tipc,
        "commitment_statistics_tip": commitment_tip,
        "commitment_statistics_tipc": commitment_tipc,
        "adjustment_attribution": attribution,
        "confidence": confidence,
        "threshold_neighborhood_changes": threshold_neighborhood_changes,
        "bootstrap_confidence_intervals": bootstrap,
        "interaction_attribution": interaction,
        "scenario_clusters": scenario_clusters,
        "pareto_analysis": pareto,
        "warnings": warnings,
        "base_commitment_points": base_commitment_points,
        "optimized_commitment_points": optimized_commitment_points,
        "tip_expected_value": base_value,
        "tipc_expected_value": final_value,
        "tip_expected_imbalance_mwh": expected_tip_imbalance,
        "tipc_expected_imbalance_mwh": expected_tipc_imbalance,
        "scenarios": scenarios,
        "output_directory": str(run_dir),
    }


def compare_runs(results):
    """Print a compact summary for several completed experiments."""
    print("\n" + "#" * 90)
    print("TIP-C RUN COMPARISON")
    print("#" * 90)

    for result in results:
        print(
            f"{result['run_name']}: "
            f"TIP={result['tip_expected_value']:,.2f} EUR | "
            f"TIP-C={result['tipc_expected_value']:,.2f} EUR | "
            f"gain={result['tipc_expected_value']-result['tip_expected_value']:,.2f} EUR | "
            f"TIP-C imbalance={result['tipc_expected_imbalance_mwh']:,.2f} MWh"
        )

def main():
    # ======================================================================
    # EDIT THIS SECTION TO DEFINE A RUN
    # ======================================================================

    base_run = RunConfig(
        name="base_case",

        # Electricity-price forecast for each MTU
        # forecast_prices_eur_per_mwh=[
        #     35.0,
        #     30.0,
        #     45.0,
        #     80.0,
        #     110.0,
        #     75.0,
        #     40.0,
        #     25.0,
        # ],

        forecast_prices_eur_per_mwh=[
            50.0,
            40.0,
            50.0,
            40.0,
            50.0,
            40.0,
            50.0,
            40.0,
        ],

        # (Power MW, turbine efficiency)
        operating_points=[
            (0.0, 1.00),
            (40.0, 0.82),
            (80.0, 0.92),
            (100.0, 0.90),
        ],

        # Plant parameters
        max_power_mw=100.0,
        max_flow_m3s=120.0,

        # Economic parameters
        water_value_eur_per_m3=0.010,
        start_cost_eur=500.0,
        stop_cost_eur=100.0,

        # Large value: imbalance should be a last resort
        imbalance_cost_eur_per_mwh=1000.0,

        # Commitment constraints
        min_up_mtus=2,
        min_down_mtus=2,

        # 1.0 for hourly MTUs, 0.25 for 15-minute MTUs
        delta_t_hours=1.0,

        # Stochastic scenario settings
        n_random_scenarios=200,
        random_seed=42,
        scenario_random_weight=0.90,
        scenario_stress_weight=0.10,
        scenario_autocorrelation=0.75,
        scenario_sigma_eur_per_mwh=12.0,

        # Stage-3 coordinate search
        max_coordinate_passes=10,

        # Local adjacent-MTU refinement
        local_block_refinement_enabled=True,
        local_block_size=2,
        local_block_max_passes=2,
        local_block_candidates_per_mtu=8,

        # Tail-risk and confidence reporting
        tail_risk_probability=0.05,
        confidence_quantity_weight=0.60,
        confidence_threshold_weight=0.40,
        confidence_threshold_scale_eur_per_mwh=5.0,

        # Threshold neighborhood search
        threshold_neighborhood_enabled=True,
        threshold_neighborhood_initial_step_eur_per_mwh=2.0,
        threshold_neighborhood_levels=3,
        threshold_neighborhood_points_each_side=2,

        # Bootstrap confidence intervals
        bootstrap_enabled=True,
        bootstrap_samples=50,
        bootstrap_confidence_level=0.95,
        bootstrap_seed=20260723,

        # Interaction attribution and heatmap
        interaction_attribution_enabled=True,
        interaction_max_distance=3,

        # Scenario clustering
        scenario_clustering_enabled=True,
        scenario_cluster_count=5,
        scenario_cluster_iterations=30,

        # Pareto analysis
        pareto_enabled=True,
        pareto_start_penalties_eur=[
            0.0, 100.0, 250.0, 500.0, 1000.0, 2000.0
        ],

        # Automatic warning system
        warning_confidence_threshold=0.55,
        warning_threshold_std_eur_per_mwh=8.0,
        warning_large_threshold_shift_eur_per_mwh=20.0,
        warning_large_quantity_shift_mw=40.0,
        warning_negative_attribution_eur=-1.0,

        # Post-processing
        minimum_expected_value_improvement_eur=1.0,

        # Independent out-of-sample validation
        validation_random_scenarios=200,
        validation_seed=4242,

        # Robustness / stability analysis
        robustness_enabled=True,
        robustness_seeds=[101, 202, 303],
        robustness_random_scenarios=100,

        # Output
        output_directory="/mnt/data/tip_c_runs",
        make_graphs=True,
        print_scenario_examples=3,
    )

    # Run one experiment.
    base_result = run_tip_c_experiment(base_run)

    # ======================================================================
    # OPTIONAL: TEST ANOTHER PRICE FORECAST
    # ======================================================================
    #
    # Copy the run configuration and change only the values you want.
    #
    # high_price_run = RunConfig(
    #     **{
    #         **base_run.__dict__,
    #         "name": "high_price_case",
    #         "forecast_prices_eur_per_mwh": [
    #             50.0, 45.0, 60.0, 95.0,
    #             130.0, 90.0, 55.0, 40.0,
    #         ],
    #         "random_seed": 43,
    #     }
    # )
    #
    # high_price_result = run_tip_c_experiment(high_price_run)
    #
    # compare_runs([
    #     base_result,
    #     high_price_result,
    # ])




if __name__ == "__main__":
    main()
