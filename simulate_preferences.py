"""Generate and evaluate reproducible multi-option parking choices."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from choice_model import FEATURES, evaluate, parse_choice_sets
from map_util import GeoLocation, compute_distance
from parking_demo import PREFERENCES

SEED = 221
TRIPS_PER_DRIVER = 12
RADIUS_METERS = 1500
SOUTH, NORTH, WEST, EAST = 37.775, 37.800, -122.429, -122.394


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def location(row, lat="lat", lon="lon"):
    return GeoLocation(float(row[lat]), float(row[lon]))


def downtown(point):
    return SOUTH <= point.latitude <= NORTH and WEST <= point.longitude <= EAST


def build_choices(drivers, inventory):
    by_id = {row["parking_id"]: row for row in inventory}
    facilities = {}
    downtown_pins = {}
    for row in inventory:
        if not row["lat"] or not row["lon"]:
            continue
        point = location(row)
        if not downtown(point):
            continue
        if (row["status"] == "managed_inventory" and row["parking_type"] in {"garage", "lot"}
                and row["hours_status"] in {"regular_daily_access", "always_open", "varies_by_day"}):
            facilities[row["parking_id"]] = (row, point)
        if row["parking_type"] == "street_meter_record":
            downtown_pins.setdefault((round(point.latitude, 5), round(point.longitude, 5)), row)

    rng = np.random.default_rng(SEED)
    nearby_pins = []
    starting_ids = {row["source_parking_id"] for row in drivers}
    starting_points = {(round(float(row["start_lat"]), 5), round(float(row["start_lon"]), 5))
                       for row in drivers}
    for key, row in downtown_pins.items():
        if row["parking_id"] in starting_ids or key in starting_points:
            continue
        point = location(row)
        neighbors = sorted(
            (compute_distance(point, pin), facility_id)
            for facility_id, (_, pin) in facilities.items()
        )
        candidates = [(meters, key) for meters, key in neighbors if meters <= RADIUS_METERS][:8]
        if len(candidates) >= 4:
            nearby_pins.append((row, candidates))
    if len(nearby_pins) < len(drivers):
        raise ValueError("Too few downtown destination pins near at least four parking candidates.")

    samples = rng.choice(len(nearby_pins), size=len(drivers), replace=False)
    profiles = [list(PREFERENCES)[i % len(PREFERENCES)] for i in range(len(drivers))]
    rng.shuffle(profiles)
    destinations, choices = [], []
    for i, (driver, preference) in enumerate(zip(drivers, profiles), 1):
        source = by_id.get(driver["source_parking_id"])
        origin = location(driver, "start_lat", "start_lon")
        if source is None or origin != location(source):
            raise ValueError(f"Origin {driver['driver_id']} does not match its inventory record.")
        row, neighbors = nearby_pins[samples[i - 1]]
        destination_id = f"T{i:03}"
        destinations.append(dict(destination_id=destination_id, lat=row["lat"], lon=row["lon"],
                                 street_address=row["address"], source_parking_id=row["parking_id"]))
        for trip in range(1, TRIPS_PER_DRIVER + 1):
            options, costs = [], []
            for index in rng.permutation(len(neighbors)):
                distance, parking_id = neighbors[index]
                facility, pin = facilities[parking_id]
                price = float(rng.choice([4, 6, 8, 10, 12, 14, 16]))
                walk = round(distance * 1.3 / 75, 2)
                drive = round(compute_distance(origin, pin) * 1.35 / 400, 2)
                options.append(dict(respondent_id=driver["driver_id"], trip_id=trip,
                                    preference=preference, destination_id=destination_id,
                                    parking_id=parking_id, parking_name=facility["name"],
                                    price=price, walk_minutes=walk, drive_minutes=drive,
                                    label_source="synthetic", chosen=0))
                walk_value = {"Save money": 0.35, "Balanced": 0.85, "Walk less": 1.45}[preference]
                costs.append(price + walk_value * walk + 0.8 * drive)
            winner = int(np.argmax(-np.array(costs) / 1.8 + rng.gumbel(size=len(costs))))
            options[winner]["chosen"] = 1
            choices.extend(options)
    return destinations, choices, len(facilities)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drivers", type=Path)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("--output", type=Path, default=Path("simulation_results"))
    args = parser.parse_args()
    drivers = read_rows(args.drivers)
    if len(drivers) != 50 or len({row["driver_id"] for row in drivers}) != 50:
        raise ValueError("Expected 50 unique driver IDs.")
    destinations, choices, facilities = build_choices(drivers, read_rows(args.inventory))
    sets = parse_choice_sets([{**row, "chosen": str(row["chosen"])} for row in choices])
    weights, model, baseline = evaluate(sets)
    args.output.mkdir(parents=True, exist_ok=True)
    write_rows(args.output / "sf_destinations_50.csv", destinations)
    write_rows(args.output / "synthetic_parking_choices.csv", choices)
    result = {
        "label_source": "synthetic", "validation": "leave one driver and their paired destination out",
        "driver_count": len(drivers), "destination_count": len(destinations),
        "facility_pool_count": facilities, "choice_set_count": len(sets),
        "candidate_rows": len(choices),
        "options_per_set": [min(len(s.values) for s in sets), max(len(s.values) for s in sets)],
        "model_correct": model, "baseline_correct": baseline,
        "model_accuracy": model / len(sets), "baseline_accuracy": baseline / len(sets),
        "utility_features": FEATURES, "utility_coefficients": {k: list(v) for k, v in weights.items()},
        "seed": SEED,
    }
    (args.output / "synthetic_evaluation.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
