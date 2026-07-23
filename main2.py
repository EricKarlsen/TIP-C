from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import math
import random


@dataclass(frozen=True)
class PlantConfig:
    max_power_mw: float = 100.0
    max_flow_m3s: float = 120.0
    water_value_eur_per_m3: float = 0.010
    start_cost_eur: float = 500.0
    stop_cost_eur: float = 100.0
    imbalance_cost_eur_per_mwh: float = 20.0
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


def first_positive_threshold(curve):
    for seg in curve:
        if seg.power_mw > 0:
            return seg.threshold_eur_per_mwh
    return None


def next_threshold_after_first_positive(curve):
    for i, seg in enumerate(curve):
        if seg.power_mw > 0:
            return curve[i+1].threshold_eur_per_mwh if i+1 < len(curve) else None
    return None


def apply_commitment_thresholds(base_curves, thresholds):
    out = []
    for t, curve in enumerate(base_curves):
        copied = [BidSegment(s.power_mw, s.threshold_eur_per_mwh) for s in curve]
        for s in copied:
            if s.power_mw > 0:
                s.threshold_eur_per_mwh = thresholds[t]
                break
        out.append(copied)
    return out


def generate_price_scenarios(forecast_prices, n_random=200, seed=42):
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

    random_weight = 0.90
    stress_weight = 0.10

    # Persistent AR(1)-type forecast errors.
    rho = 0.75
    sigma = 12.0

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


def evaluate_threshold_vector(model, base_curves, thresholds, scenarios, details=False):
    curves = apply_commitment_thresholds(base_curves, thresholds)
    expected = 0.0
    rows = []
    for s in scenarios:
        market = clear_curves(curves, s.prices_eur_per_mwh)
        physical, water, transitions, imbalance, value = optimize_physical_schedule(
            model, s.prices_eur_per_mwh, market
        )
        expected += s.probability * value
        if details:
            rows.append((s, market, physical, water, transitions, imbalance, value))
    return (expected, rows) if details else expected


def candidate_thresholds(t, curve, scenarios):
    base = first_positive_threshold(curve)
    nxt = next_threshold_after_first_positive(curve)
    values = {base}
    for s in scenarios:
        x = s.prices_eur_per_mwh[t]
        if nxt is None or x < nxt - 1e-9:
            values.add(x)
    return sorted(values)


def optimize_commitment_thresholds(model, base_curves, scenarios, max_passes=10):
    thresholds = [first_positive_threshold(c) for c in base_curves]
    if any(x is None for x in thresholds):
        raise RuntimeError("Every curve must contain a positive segment in this demo.")
    thresholds = [float(x) for x in thresholds]
    current = evaluate_threshold_vector(model, base_curves, thresholds, scenarios)

    print("\n" + "=" * 80)
    print("STAGE 3 - STOCHASTIC COMMITMENT COMPENSATION")
    print("=" * 80)
    print(f"Scenarios: {len(scenarios)}, probability sum={sum(s.probability for s in scenarios):.3f}")
    random_count = sum(s.name.startswith("Random_") for s in scenarios)
    stress_count = len(scenarios) - random_count
    random_probability = sum(
        s.probability for s in scenarios if s.name.startswith("Random_")
    )
    print(
        f"  Random scenarios: {random_count} "
        f"(probability mass={random_probability:.3f})"
    )
    print(
        f"  Stress scenarios: {stress_count} "
        f"(probability mass={1.0-random_probability:.3f})"
    )
    print("Initial OFF->ON thresholds:")
    for t, b in enumerate(thresholds):
        print(f"  MTU {t+1}: {b:8.3f} EUR/MWh")
    print(f"Initial expected strategy value: {current:,.2f} EUR")

    for pass_no in range(1, max_passes+1):
        print(f"\n--- Coordinate optimization pass {pass_no} ---")
        improved = False
        for t in range(len(thresholds)):
            best_b = thresholds[t]
            best_v = current
            cands = candidate_thresholds(t, base_curves[t], scenarios)
            print(f"MTU {t+1}: testing {len(cands)} candidate thresholds")
            for b in cands:
                trial = list(thresholds)
                trial[t] = b
                v = evaluate_threshold_vector(model, base_curves, trial, scenarios)
                if v > best_v + 1e-6:
                    best_b, best_v = b, v
            if abs(best_b - thresholds[t]) > 1e-12:
                print(f"  ACCEPT {thresholds[t]:.3f} -> {best_b:.3f}; value {current:,.2f} -> {best_v:,.2f}")
                thresholds[t] = best_b
                current = best_v
                improved = True
            else:
                print("  No improvement")
        if not improved:
            print("No single-threshold improvement remains. Converged.")
            break
    return thresholds, current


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


def main():
    config = PlantConfig()
    points = [
        OperatingPoint(0.0, 1.00),
        OperatingPoint(40.0, 0.82),
        OperatingPoint(80.0, 0.92),
        OperatingPoint(100.0, 0.90),
    ]
    forecast = [35.0, 30.0, 45.0, 80.0, 110.0, 75.0, 40.0, 25.0]
    model = HydroModel(config, points)

    print("#" * 80)
    print("TIP-C DEMONSTRATION")
    print("Temporally Independent Perturbation - Compensated")
    print("#" * 80)

    print("\nPLANT ECONOMICS")
    print(f"Water value: {config.water_value_eur_per_m3:.5f} EUR/m3")
    print(f"Start cost: {config.start_cost_eur:.2f} EUR")
    print(f"Stop cost: {config.stop_cost_eur:.2f} EUR")
    print(f"Imbalance penalty: {config.imbalance_cost_eur_per_mwh:.2f} EUR/MWh")
    for p in model.power_levels:
        if p > 0:
            print(f"  P={p:6.1f} MW | flow={model.flow_m3s(p):7.2f} m3/s | water value={model.water_value_eur_per_mwh(p):7.2f} EUR/MWh")

    reference, _ = stage_1_reference_plan(model, forecast)
    base_curves = stage_2_tip(model, forecast, reference)
    print_curves("DETERMINISTIC TIP BID CURVES", base_curves)

    scenarios = generate_price_scenarios(forecast, n_random=200, seed=42)
    base_thresholds = [float(first_positive_threshold(c)) for c in base_curves]
    optimized_thresholds, _ = optimize_commitment_thresholds(model, base_curves, scenarios)

    final_curves = apply_commitment_thresholds(base_curves, optimized_thresholds)
    print_curves("FINAL TIP-C BID CURVES", final_curves)

    base_value, base_details = evaluate_threshold_vector(model, base_curves, base_thresholds, scenarios, details=True)
    final_value, final_details = evaluate_threshold_vector(model, base_curves, optimized_thresholds, scenarios, details=True)

    print("\n" + "=" * 80)
    print("FINAL COMPARISON")
    print("=" * 80)
    print(f"Expected strategy value, TIP:   {base_value:,.2f} EUR")
    print(f"Expected strategy value, TIP-C: {final_value:,.2f} EUR")
    print(f"Improvement:                    {final_value-base_value:,.2f} EUR")
    print("\nCommitment-threshold changes:")
    for t, (b0, b1) in enumerate(zip(base_thresholds, optimized_thresholds)):
        print(f"  MTU {t+1}: {b0:8.3f} -> {b1:8.3f} EUR/MWh  (Delta={b1-b0:+8.3f})")

    print("\nExample scenario details (first 3):")
    for base_row, final_row in zip(base_details[:3], final_details[:3]):
        s = base_row[0]
        print(f"\n{s.name}, p={s.probability:.3f}")
        print("  Prices:        ", [round(x,1) for x in s.prices_eur_per_mwh])
        print("  TIP market:    ", base_row[1])
        print("  TIP physical:  ", base_row[2])
        print(f"  TIP value:      {base_row[-1]:,.2f} EUR")
        print("  TIP-C market:  ", final_row[1])
        print("  TIP-C physical:", final_row[2])
        print(f"  TIP-C value:    {final_row[-1]:,.2f} EUR")

    print("\n" + "#" * 80)
    print("TIP-C PROCESS COMPLETE")
    print("#" * 80)


if __name__ == "__main__":
    main()
