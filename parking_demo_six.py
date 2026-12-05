"""Rank parking options by price and driving and walking time."""
from __future__ import annotations
import csv
import json
from math import isfinite
from threading import Lock
from time import monotonic, sleep, perf_counter
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from dataclasses import dataclass, replace
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import List

import parking_rules_all as rules
import destination_samples as ds
import random
import rush_preferences_six as rush
from map_util import CityMap, GeoLocation, compute_distance, read_map
from util import SearchProblem, State, Step, UniformCostSearch


class ShortestPathProblem(SearchProblem):
    """
    Defines a search problem that corresponds to finding the shortest path
    from `start_location` to any location with the specified `end_tag`.
    """

    def __init__(self, start_location: str, end_tag: str, city_map: CityMap):
        self.start_location = start_location
        self.end_tag = end_tag
        self.city_map = city_map

    def start_state(self) -> State:
        return State(location=self.start_location, memory=None)

    def successors(self, state: State) -> List[Step]:
        """
        Note we want to return a list of Step objects of the form:
            Step(action: str, cost: float, state: State)
        Our action space is the set of all named locations, where a named location
        string represents a transition from the current location to that new location.
        """
        return [
            Step(action=neighbor, cost=meters, state=State(location=neighbor))
            for neighbor, meters in self.city_map.distances[state.location].items()
        ]

    def is_end(self, state: State) -> bool:
        return self.end_tag in self.city_map.tags[state.location]


@dataclass(frozen=True)
class Garage:
    name: str
    location: GeoLocation
    opens: time
    closes: time
    max_minutes: int
    hourly_rate: float
    rule_row: dict | None = None
    purpose: str = "parking"

    def price(self, arrival: datetime, minutes: int) -> float | None:
        """Apply a repeating daily opening window and a prorated hourly rate."""
        if self.rule_row is not None:
            return rules.quote(self.rule_row, arrival, minutes, self.purpose)
        if minutes <= 0 or minutes > self.max_minutes:
            return None
        departure = arrival + timedelta(minutes=minutes)
        if self.opens != self.closes:  # Equal opening and closing times mean 24/7.
            opening = datetime.combine(arrival.date(), self.opens)
            if arrival < opening:
                opening -= timedelta(days=1)
            closing = datetime.combine(opening.date(), self.closes)
            if closing <= opening:
                closing += timedelta(days=1)
            if not opening <= arrival < departure <= closing:
                return None
        return round(self.hourly_rate * minutes / 60, 2)


@dataclass(frozen=True)
class Recommendation:
    garage: str
    price: float
    meters: float | None
    minutes: float | None
    score: float
    path: list[GeoLocation]
    drive: TravelLeg | None = None


@dataclass(frozen=True)
class TravelLeg:
    points: list[GeoLocation]
    meters: float
    minutes: float



def read_garages(path):
    with open(path, newline="", encoding="utf-8-sig") as source:
        rows = csv.DictReader(source)
        required = {"name", "lat", "lon", "opens", "closes", "max_minutes", "hourly_rate"}
        missing = required - set(rows.fieldnames or [])
        if missing:
            raise ValueError(f"Garage CSV is missing: {', '.join(sorted(missing))}.")
        garages = []
        for index, row in enumerate(rows, 2):
            try:
                garages.append(Garage(
                    row["name"], GeoLocation(float(row["lat"]), float(row["lon"])),
                    time.fromisoformat(row["opens"]), time.fromisoformat(row["closes"]),
                    int(row["max_minutes"]), float(row["hourly_rate"]),
                ))
            except (ValueError, TypeError) as error:
                raise ValueError(f"Garage CSV row {index} needs coordinates, hours, a stay limit, and a rate.") from error
        return garages



def nearest_node(city_map, location):
    """Match an entrance or destination to a nearby pedestrian-network node."""
    node = min(city_map.geo_locations, key=lambda label: compute_distance(
        location, city_map.geo_locations[label]
    ), default=None)
    if node is not None and compute_distance(location, city_map.geo_locations[node]) <= 25:
        return node
    return None


def recommend(city_map, garages, destination, arrival, duration,
              dollars_per_minute, weights=None):
    end = nearest_node(city_map, destination)
    if end is None:
        return []
    results = []
    for garage in garages:
        price = garage.price(arrival, duration)
        if price is None:
            continue
        start = nearest_node(city_map, garage.location)
        if start is None:
            continue
        search = UniformCostSearch()
        search.solve(ShortestPathProblem(start, f"label={end}", city_map))
        if search.path_cost is None:
            continue
        distance = search.path_cost
        results.append(make_recommendation(
            garage, price, distance,
            [city_map.geo_locations[node] for node in [start, *search.actions]],
            dollars_per_minute, weights
        ))
    return sorted(results, key=lambda result: result.score)


def make_recommendation(garage, price, distance, path, dollars_per_minute, weights):
    minutes = distance / 75
    score = price + dollars_per_minute * minutes
    if weights is not None:
        score = -(weights[0] * price + weights[1] * minutes)
    return Recommendation(garage.name, price, distance, minutes, score, path)


PREFERENCES = {"Save money": 0.25, "Balanced": 0.50, "Walk less": 1.00}
DEMO_DESTINATION = GeoLocation(37.788, -122.408)
DEMO_ORIGIN = GeoLocation(37.7793, -122.4193)
DRIVE_DOLLARS_PER_MINUTE = 0.50
ROOT = Path(__file__).resolve().parent


SF_CENTER = {"lat": 37.764, "lon": -122.445}


def decode_route_shape(encoded):
    """Convert Valhalla's polyline6 into latitude/longitude points."""
    values = iter(encoded)
    lat = lon = 0

    def next_delta():
        value = shift = 0
        while True:
            chunk = ord(next(values)) - 63
            value |= (chunk & 31) << shift
            if chunk < 32:
                return ~(value >> 1) if value & 1 else value >> 1
            shift += 5

    points = []
    while True:
        try:
            lat += next_delta()
        except StopIteration:
            break
        try:
            lon += next_delta()
        except StopIteration:
            raise ValueError("Incomplete route shape.") from None
        points.append(GeoLocation(lat / 1e6, lon / 1e6))
    return points


def fetch_valhalla(mode, start, destination):
    payload = {
        "locations": [
            {"lat": point.latitude, "lon": point.longitude}
            for point in (start, destination)
        ],
        "costing": {"foot": "pedestrian", "car": "auto"}[mode],
    }
    query = urlencode({"json": json.dumps(payload)})
    request = Request(
        f"https://valhalla1.openstreetmap.de/route?{query}",
        headers={"X-Client-Id": "cs221-parking-optimizer-demo"},
    )
    with urlopen(request, timeout=4) as response:
        trip = json.load(response)["trip"]
    points = decode_route_shape(trip["legs"][0]["shape"])
    if len(points) < 2:
        raise ValueError("The service returned an empty walking route.")
    distance = sum(compute_distance(a, b) for a, b in zip(points, points[1:]))
    return TravelLeg(points, distance, trip["summary"]["time"] / 60)


OSRM_LOCK = Lock()
osrm_next_request = 0.0
ROUTE_ERRORS = (OSError, ValueError, KeyError, IndexError, TypeError)


def fetch_osrm(mode, start, destination):
    global osrm_next_request
    coordinates = ";".join(
        f"{point.longitude:.6f},{point.latitude:.6f}" for point in (start, destination)
    )
    request = Request(
        f"https://routing.openstreetmap.de/routed-{mode}/route/v1/driving/"
        f"{coordinates}?overview=full&geometries=geojson&radiuses=100;100",
        headers={"User-Agent": "CS221-Parking-Optimizer/1.0"},
    )
    with OSRM_LOCK:
        sleep(max(0, osrm_next_request - monotonic()))
        osrm_next_request = monotonic() + 1.05
        with urlopen(request, timeout=4) as response:
            route = json.load(response)["routes"][0]
    points = [GeoLocation(lat, lon) for lon, lat in route["geometry"]["coordinates"]]
    if len(points) < 2:
        raise ValueError("The service returned an empty route.")
    return TravelLeg(points, route["distance"], route["duration"] / 60)


def fetch_route(mode, start, destination):
    if start == destination:
        return TravelLeg([start], 0, 0)
    for provider in (fetch_osrm, fetch_valhalla):
        try:
            return provider(mode, start, destination)
        except ROUTE_ERRORS:
            continue
    return None


def route_figure(garages, origin, destination, route):
    import plotly.graph_objects as go

    figure = go.Figure()

    def add_trace(points, **options):
        figure.add_trace(go.Scattermap(
            lat=[point.latitude for point in points],
            lon=[point.longitude for point in points],
            **options,
        ))

    if route is not None:
        if route.drive is not None:
            add_trace(route.drive.points, mode="lines", name="Drive to garage",
                      line={"color": "#8e44ad", "width": 5}, hoverinfo="skip")
        if route.path:
            add_trace(route.path, mode="lines", name="Walk to destination",
                      line={"color": "#0866d9", "width": 5}, hoverinfo="skip")

    for name, location, color, position in [
        *((garage.name, garage.location, "#0866d9", "bottom center") for garage in garages),
        ("Your starting point", origin, "#8e44ad", "top center"),
        ("Your destination", destination, "#a63532", "top center"),
    ]:
        add_trace([location], mode="markers+text", text=[name], textposition=position,
                  marker={"size": 12, "color": color}, hoverinfo="text", showlegend=False)

    destination_center = {"lat": destination.latitude, "lon": destination.longitude}

    trip_points = [origin, destination]
    if route is not None:
        trip_points.extend(route.path)
        if route.drive is not None:
            trip_points.extend(route.drive.points)
    lats = [point.latitude for point in trip_points]
    lons = [point.longitude for point in trip_points]
    trip_center = {"lat": (min(lats) + max(lats)) / 2, "lon": (min(lons) + max(lons)) / 2}

    def view_button(label, center, zoom):
        return {"label": label, "method": "relayout",
                "args": [{"map.center": center, "map.zoom": zoom}]}

    figure.update_layout(
        map={"style": "open-street-map", "center": SF_CENTER, "zoom": 10.5},
        updatemenus=[{
            "type": "buttons", "direction": "right", "showactive": False,
            "x": 0, "y": 1.02, "xanchor": "left", "yanchor": "bottom",
            "buttons": [
                view_button("City view", SF_CENTER, 10.5),
                view_button("Destination", destination_center, 15),
                view_button("Trip view", trip_center, 13),
            ],
        }],
        showlegend=True, legend={"orientation": "h"}, height=540, margin={"l": 0, "r": 0, "t": 45, "b": 0},
    )
    return figure


def train_preferences(source):
    """Fit on A-minus-B differences and evaluate with respondents held out."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import LeaveOneGroupOut

    reader = csv.DictReader(source)
    required = {"respondent_id", "preference", "a_price", "a_minutes",
                "b_price", "b_minutes", "choice"}
    missing = required - set(reader.fieldnames or [])
    if missing:
        raise ValueError(f"Choice CSV is missing: {', '.join(sorted(missing))}.")
    rows = list(reader)
    features, labels, groups, baseline = [], [], [], []
    for index, row in enumerate(rows, 2):
        try:
            a_price, a_walk, b_price, b_walk = (
                float(row[key]) for key in ("a_price", "a_minutes", "b_price", "b_minutes")
            )
        except (ValueError, TypeError) as error:
            raise ValueError(f"Choice CSV row {index} needs numeric prices and walking times.") from error
        if not all(isfinite(value) and value >= 0 for value in (a_price, a_walk, b_price, b_walk)):
            raise ValueError(f"Choice CSV row {index} needs finite, nonnegative prices and walking times.")
        difference = [a_price - b_price, a_walk - b_walk]
        preference = row["preference"]
        choice = (row["choice"] or "").strip().upper()
        respondent = (row["respondent_id"] or "").strip()
        if choice not in {"A", "B"} or not respondent or preference not in PREFERENCES:
            raise ValueError("Each response needs a respondent ID, a valid preference, and choice A or B.")
        # Interactions give each declared preference its own price/walk coefficients.
        features.append([
            value if level == preference else 0
            for level in PREFERENCES for value in difference
        ])
        labels.append(int(choice == "A"))
        groups.append(respondent)
        baseline.append(int(difference[0] + PREFERENCES[preference] * difference[1] <= 0))
    if len(set(groups)) < 2 or len(set(labels)) < 2:
        raise ValueError("Provide at least two respondents and both choice labels.")
    missing = set(PREFERENCES) - {row["preference"] for row in rows}
    if missing:
        raise ValueError(f"Provide survey choices for: {', '.join(sorted(missing))}.")

    model = LogisticRegression(fit_intercept=False)
    correct = baseline_correct = evaluated = 0
    for train, test in LeaveOneGroupOut().split(features, labels, groups):
        if len({labels[i] for i in train}) < 2:
            raise ValueError("Both choice labels must remain when holding out each respondent.")
        model.fit([features[i] for i in train], [labels[i] for i in train])
        predicted = model.predict([features[i] for i in test])
        correct += sum(pred == labels[i] for pred, i in zip(predicted, test))
        baseline_correct += sum(baseline[i] == labels[i] for i in test)
        evaluated += len(test)
    model.fit(features, labels)
    weights = dict(zip(PREFERENCES, model.coef_[0].reshape(-1, 2)))
    return weights, correct / evaluated, baseline_correct / evaluated, evaluated


def load_rule_garages(path, purpose="parking", include_meters=False):
    path = Path(path)
    rows = rules.load_inventory(str(path), path.stat().st_mtime_ns, include_meters)
    return [Garage(f"{r['name']} [{r['parking_id']}]", GeoLocation(float(r["lat"]), float(r["lon"])),
                   time(0), time(0), 1440, 0.0, r, purpose)
            for r in rows]


def load_sampled_garages(inventory_path, choices_path, destination_id, scenario, duration):
    # Compatibility adapter: use real-price facilities, not synthetic scenario fees.
    return load_rule_garages(resolve_inventory())


def resolve_inventory():
    """Accept common filenames without silently choosing an older inventory."""
    names = ("sf_parking_inventory_v9(1).csv",
             "sf_parking_inventory_v9 (1).csv",
             "sf_parking_inventory_v9.csv")
    for name in names:
        candidate = ROOT / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Parking inventory not found in {ROOT}. Expected one of {names}")


def operating_hours(garage, day):
    """Display the same daily window used by the V9 eligibility engine."""
    row = garage.rule_row
    if row is None:
        if garage.opens == garage.closes:
            return "24 hours"
        overnight = " (+1 day)" if garage.closes < garage.opens else ""
        return f"{garage.opens:%H:%M}–{garage.closes:%H:%M}{overnight}"
    if rules.holiday(day, row.get("hours_exceptions", "")):
        return "Closed (holiday)"
    window = rules.window(row, day)
    if window is None:
        a, b, _ = rules.COLS[day.weekday()]
        raw = [str(row.get(k, "")).strip() for k in (a, b)]
        if any(x.lower() == "closed" for x in raw):
            return "Closed"
        return "Not established" + (f" ({' / '.join(x for x in raw if x)})" if any(raw) else "")
    lo, hi = window
    if (lo, hi) == (0, 1440):
        return "24 hours"
    def fmt(m):
        if m == 1440:
            return "24:00"
        return f"{m % 1440 // 60:02d}:{m % 60:02d}" + (" (+1 day)" if m > 1440 else "")
    return f"{fmt(lo)}–{fmt(hi)}"


def hours_basis(garage):
    if garage.rule_row is not None and garage.rule_row.get("parking_type") == "street_meter_record":
        return "Meter charging window (simulation)"
    return "Facility access hours"


def adjusted_drive(drive, arrival):
    # Arrival-time proxy; no live traffic or time-dependent road search.
    return replace(drive, minutes=drive.minutes * rush.traffic_multiplier(arrival))


def preference_shortlist(eligible, origin, destination, arrival, weights, limit, preference):
    """Rank cheap geometric estimates before expensive network routing."""
    groups = {False: [], True: []}
    for garage, price in eligible:
        meter = bool(garage.rule_row and garage.rule_row.get("parking_type") == "street_meter_record")
        walk = compute_distance(garage.location, destination) / 75.0
        drive = compute_distance(origin, garage.location) / 400.0 * rush.traffic_multiplier(arrival)
        score = rush.objective_score(weights, price, walk, drive)
        groups[meter].append((rush.ranking_key(preference, price, walk * 75.0, score, garage.name), garage.name, garage, price))
    return [(g, price) for group in groups.values()
            for _, _, g, price in sorted(group, key=lambda x: (x[0], x[1]))[:limit]]


def rank_complete_routes(trips, weights, preference):
    """Recalculate scores from current weights; never cache a ranked result."""
    complete = [replace(t, score=rush.objective_score(weights, t.price, t.minutes, t.drive.minutes))
                for t in trips if t.drive is not None and t.minutes is not None and t.meters is not None]
    return sorted(complete, key=lambda t: rush.ranking_key(preference, t.price, t.meters, t.score, t.garage))


def main():
    generation_start = perf_counter()
    import io

    import streamlit as st

    st.title("San Francisco Parking Optimizer")
    runtime_display = st.empty()
    results_dir = ROOT / "simulation_results"
    map_file = st.sidebar.text_input("Local OpenStreetMap .pbf path")
    garage_file = st.sidebar.text_input("Local garage CSV path")

    @st.cache_resource
    def load_graph(path, modified):
        return read_map(path, pedestrian_only=True)

    cached_route = st.cache_data(ttl=300, show_spinner=False)(fetch_route)

    try:
        modified = Path(map_file).stat().st_mtime_ns if map_file else None
        graph = load_graph(map_file, modified) if map_file else None
    except (OSError, ImportError, RuntimeError, ValueError, KeyError, AssertionError) as error:
        st.error(f"Could not load map or garage data ({error}).")
        return

    if map_file:
        st.caption("Walking distances are measured between nearby mapped pedestrian nodes.")

    driver_path = ROOT / "sf_driver_locations_rev5 (1).csv"
    starting_point = DEMO_ORIGIN
    if driver_path.is_file():
        with driver_path.open(encoding="utf-8-sig", newline="") as source:
            sampled_drivers = {row["driver_id"]: row for row in rules.read_drivers(driver_path)}
        driver_id = st.sidebar.selectbox("Driver starting point", ["Custom", *sampled_drivers])
        if driver_id != "Custom":
            selected = sampled_drivers[driver_id]
            starting_point = GeoLocation(float(selected["start_lat"]), float(selected["start_lon"]))
    else:
        driver_id = "Custom"

    destination_id = "Custom"
    destination_point = DEMO_DESTINATION
    seed = st.sidebar.number_input("Destination sampling seed", 0, 2147483647, 221, key="destination_seed")
    force = st.sidebar.checkbox("Generate new downtown proxy samples", False)
    @st.cache_data(show_spinner=False)
    def load_destinations(seed, force, inventory, versions):
        return ds.sample_destinations(ROOT, inventory, seed, force_inventory=force)
    try:
        inventory = resolve_inventory()
        paths = [inventory, results_dir / "sf_destinations_50.csv", ROOT / "sf_destinations_50.csv", ROOT / "sf_destinations_50_proxy.csv"]
        versions = tuple(p.stat().st_mtime_ns if p.is_file() else None for p in paths)
        samples, source, proxies = load_destinations(int(seed), force, str(inventory), versions)
        sampled_destinations = {r["destination_id"]: r for r in samples}
        st.sidebar.caption(f"{len(samples)} destinations · {source}")
        if proxies:
            st.sidebar.warning("Sampled street coordinates are destination proxies, not verified visitor addresses.")
        def choose_random():
            keys = list(sampled_destinations)
            previous = st.session_state.get("sample_destination")
            st.session_state["sample_destination"] = random.choice([k for k in keys if k != previous] or keys)
        st.sidebar.button("Random destination", on_click=choose_random)
        destination_id = st.sidebar.selectbox(
            "Sampled destination (50 samples)", [*sampled_destinations, "Custom"], key="sample_destination",
            format_func=lambda key: key if key == "Custom" else f"{key} · {sampled_destinations[key]['street_address']}",
        )
        if destination_id != "Custom":
            selected = sampled_destinations[destination_id]
            destination_point = GeoLocation(float(selected["lat"]), float(selected["lon"]))
        st.sidebar.download_button("Download 50 destination samples", ds.csv_text(samples), "sf_destinations_50.csv", "text/csv")
    except (OSError, ValueError, KeyError) as error:
        st.sidebar.warning(f"Could not load destination samples: {error}. Custom coordinates remain available.")

    start_col, dest_col = st.columns(2)
    origin = GeoLocation(
        start_col.number_input("Starting latitude", -90.0, 90.0,
                               starting_point.latitude, format="%.6f", key=f"start_lat_{driver_id}",
                               disabled=driver_id != "Custom"),
        start_col.number_input("Starting longitude", -180.0, 180.0,
                               starting_point.longitude, format="%.6f", key=f"start_lon_{driver_id}",
                               disabled=driver_id != "Custom"),
    )
    latitude = dest_col.number_input("Destination latitude", -90.0, 90.0,
                               destination_point.latitude, format="%.6f", key=f"dest_lat_{destination_id}_{destination_point.latitude}",
                               disabled=destination_id != "Custom")
    longitude = dest_col.number_input("Destination longitude", -180.0, 180.0,
                                destination_point.longitude, format="%.6f", key=f"dest_lon_{destination_id}_{destination_point.longitude}",
                                disabled=destination_id != "Custom")
    date = st.date_input("Garage arrival date (San Francisco local time)")
    clock = st.time_input("Garage arrival time", value=time(12))
    duration = st.number_input("Parking duration (minutes)", min_value=1, max_value=1440, value=60)
    preference = st.selectbox("Parking preference", list(PREFERENCES), index=1)
    radius = st.sidebar.number_input("Nearby radius (m)", min_value=100, value=1500, step=100)
    include_meters = st.sidebar.checkbox("Include street meters (simulation only)", False)
    limit = st.sidebar.number_input("Route candidates per parking group", 1, 100, 8)
    purpose = st.selectbox("Trip purpose", ["parking", "pickup_dropoff"])
    try:
        if garage_file:
            if purpose != "parking":
                st.warning("Legacy garage CSV has no verified free loading rules.")
                return
            garages = read_garages(garage_file)
            st.warning("Legacy CSV: daily hours and hourly rates only.")
        else:
            inventory = resolve_inventory()
            counts, located = rules.inventory_audit(str(inventory), inventory.stat().st_mtime_ns)
            st.metric("Total inventory records", sum(counts.values()))
            st.dataframe([{"Type": k, "Records": v} for k,v in sorted(counts.items())], hide_index=True)
            garages = load_rule_garages(inventory, purpose, include_meters)
            st.caption(f"Coordinate records: {len(located):,}; screening pool: {len(garages):,}")
            if include_meters:
                st.warning("Meter simulation only: default charging hours, M status and assumed 60-minute limit. Posted restrictions, availability and Sunday exceptions are unverified. No routing outside charging windows.")
            st.info("Unknown hours/prices are excluded from routing. "
                    "Special event rates and after-hours exit access are not modeled.")
            st.caption("Numeric V9 rates are modeled as hourly estimates; incomplete tariffs, event pricing and unmodeled discounts may differ.")
    except (OSError, ValueError, TypeError, KeyError) as error:
        st.error(f"Could not load garage data ({error}).")
        return

    destination = GeoLocation(latitude, longitude)
    arrival = datetime.combine(date, clock)
    rush_survey = st.sidebar.file_uploader("Rush-hour survey responses (combined CSV)", type="csv", key="rush_survey")
    default_survey = ROOT / "rush_survey_10_volunteers.csv"
    use_survey = st.sidebar.checkbox("Use survey-derived six-mode scoring", value=True)
    models = None
    try:
        if use_survey:
            if not rush_survey and not default_survey.is_file():
                raise ValueError("Survey CSV missing; upload it or disable survey scoring.")
            fit = st.cache_data(show_spinner=False)(rush.fit_survey)
            models, metrics, respondents = fit(rush_survey.getvalue() if rush_survey else default_survey.read_bytes())
            st.sidebar.write(f"Survey respondents / votes per scenario: {respondents}")
            st.sidebar.dataframe(metrics)
            st.sidebar.caption("Validation refers to pooled survey models, not personalized scores.")
        weights = rush.scoring_weights(preference, arrival, models)
    except (OSError, ValueError, KeyError, ImportError) as error:
        st.error(f"Preference model unavailable: {error}")
        return
    st.write(f"**Active scoring mode:** {preference} / {'Rush hour' if rush.is_rush(arrival) else 'Off-peak'}")
    st.write(f"J = Price + {-weights[1]:.4f} × Walk (min) + {-weights[2]:.4f} × Adjusted drive (min)")
    st.info(rush.ranking_description(preference))
    st.caption("Survey-derived driving weights with explicit preference adjustments; not six independently fitted models." if models else "Provisional six-mode baseline weights.")
    with st.expander("All six scoring functions"):
        st.dataframe([{"Preference": pref, "Period": label, "Price weight": 1.0,
                       "Walk ($/min)": -w[1], "Drive ($/min)": -w[2]}
                      for pref in PREFERENCES for label, dt in [("Off-peak", datetime(2026,12,7,12)), ("Rush hour", datetime(2026,12,7,8))]
                      for w in [rush.scoring_weights(pref, dt, models)]], hide_index=True)
    st.subheader(rush.traffic_period(arrival))
    st.caption("Weekdays: 07:00–10:00 and 16:00–19:00; simulated arrival-time traffic proxy, not live traffic.")
    st.caption(f"Simulated traffic multiplier (arrival-time proxy): {rush.traffic_multiplier(arrival):.2f}×")
    rate = PREFERENCES[preference]
    nearby = [garage for garage in garages if compute_distance(garage.location, destination) <= radius]
    eligible = [(garage, garage.price(arrival, duration)) for garage in nearby]
    eligible = [(garage, price) for garage, price in eligible if price is not None]
    st.caption(f"Eligible facilities: {len(eligible)} / {len(nearby)} nearby modeled facilities")
    eligible = preference_shortlist(eligible, origin, destination, arrival, weights, int(limit), preference)
    st.caption(f"Routing {len(eligible)} shortlisted candidates; active preference per parking group (straight-line proxy for travel). Increase the candidate limit for broader coverage. Not an exhaustive route optimum.")
    garage_by_name = {g.name: g for g, price in eligible}
    local_walks = {}
    if graph is not None:
        local_walks = {
            route.garage: route for route in
            recommend(graph, [g for g, price in eligible], destination, arrival, duration, rate, weights)
        }

    trips = []
    unavailable = []
    with st.spinner("Finding driving and walking routes…"):
        for garage, price in eligible:
            route = local_walks.get(garage.name)
            if route is None and graph is None:
                walk = cached_route("foot", garage.location, destination)
                if walk is not None:
                    route = make_recommendation(garage, price, walk.meters, walk.points, rate, weights)
            if route is None:
                unavailable.append(f"{garage.name} walking")
                route = Recommendation(garage.name, price, None, None, float("inf"), [])
            drive = cached_route("car", origin, garage.location)
            if drive is None:
                unavailable.append(f"{garage.name} driving")
                trips.append(route)
            else:
                drive = adjusted_drive(drive, arrival)
                drive_rate = DRIVE_DOLLARS_PER_MINUTE
                if weights is not None:
                    drive_rate = -weights[2] if len(weights) == 3 else drive_rate * abs(weights[0])
                trips.append(replace(route, drive=drive, score=rush.objective_score(weights, price, route.minutes, drive.minutes) if route.minutes is not None else float("inf")))

    def incomplete(trip):
        return trip.drive is None or trip.minutes is None or trip.meters is None

    trips = rank_complete_routes(trips, weights, preference) + [t for t in trips if incomplete(t)]
    complete = [t for t in trips if not incomplete(t)]
    if preference == "Save money" and complete and min(p for g, p in eligible) < complete[0].price:
        st.warning("A cheaper shortlisted facility lacks a complete route; the top recommendation is the cheapest with a complete route.")
    if complete:
        st.success(f"Top recommendation: {complete[0].garage} | Fee: ${complete[0].price:.2f} | Walk: {complete[0].meters:.0f} m | Weighted score: {complete[0].score:.4f}")
        with st.expander("Compare all three preferences at this arrival time", expanded=True):
            comparison = []
            for pref in PREFERENCES:
                w = rush.scoring_weights(pref, arrival, models)
                ordered = rank_complete_routes(complete, w, pref)
                for rank, t in enumerate(ordered, 1):
                    comparison.append({"Preference": pref, "Rank": rank, "Garage": t.garage,
                                       "Score": round(t.score, 4), "Price ($)": t.price,
                                       "Walk (min)": round(t.minutes, 2), "Drive (min)": round(t.drive.minutes, 2)})
            st.dataframe(comparison, hide_index=True)
            st.caption("Comparison uses the same currently routed candidates and arrival time. Changing preferences may also change the shortlist. Identical rankings are possible when trade-offs do not cross.")
        if len(complete) == 1:
            st.info("Only one complete route is available; preferences cannot change its rank.")
    if unavailable:
        st.warning(f"Route unavailable for {', '.join(unavailable)}. "
                   "Garages with incomplete trips are shown without a rank.")
        if st.button("Retry unavailable routes"):
            cached_route.clear()
            st.rerun()

    route = None
    if trips:
        st.caption(rush.ranking_description(preference) + " "
                   "Scores use the active preference/period weights shown above. Drive estimates use simulated traffic, not live traffic.")
        st.dataframe([
            {"Rank": rank if not incomplete(trip) else None, "Garage": trip.garage,
             "Operating hours (arrival day)": operating_hours(garage_by_name[trip.garage], arrival.date()),
             "Hours type": hours_basis(garage_by_name[trip.garage]), "Price ($)": trip.price,
             "Weighted score": round(trip.score, 4) if not incomplete(trip) else None,
             "Walking penalty": round(-weights[1] * trip.minutes, 4) if trip.minutes is not None else None,
             "Driving penalty": round(-weights[2] * trip.drive.minutes, 4) if trip.drive else None,
             "Drive (km)": round(trip.drive.meters / 1000, 2) if trip.drive else None,
             "Base drive (min)": round(trip.drive.minutes / rush.traffic_multiplier(arrival), 1) if trip.drive else None,
             "Traffic factor": rush.traffic_multiplier(arrival),
             "Adjusted drive (min)": round(trip.drive.minutes, 1) if trip.drive else None,
             "Traffic delay (min)": round(trip.drive.minutes * (1 - 1 / rush.traffic_multiplier(arrival)), 1) if trip.drive else None,
             "Walk (m)": round(trip.meters) if trip.meters is not None else None,
             "Walk (min)": round(trip.minutes, 1) if trip.minutes is not None else None,
             "Total route (km)": round((trip.drive.meters + trip.meters) / 1000, 3) if not incomplete(trip) else None,
             "Total travel (min)": round(trip.drive.minutes + trip.minutes, 1) if not incomplete(trip) else None}
            for rank, trip in enumerate(trips, 1)
        ], hide_index=True)
        # Reset to rank 1 when the optimization inputs or candidate order change.
        import hashlib
        signature = hashlib.sha256(repr((origin, destination, arrival, duration, preference,
                                        tuple(weights), radius, limit, purpose, include_meters,
                                        tuple(t.garage for t in trips))).encode()).hexdigest()[:20]
        index = st.selectbox("Garage routes", range(len(trips)), index=0,
                             key=f"ranked_route_{signature}",
                             format_func=lambda i: f"{i+1}. {trips[i].garage}" if not incomplete(trips[i]) else f"Unranked: {trips[i].garage}")
        route = trips[index]
        selected_garage = garage_by_name[route.garage]
        st.subheader("Selected parking location — operating hours")
        st.write(f"**{route.garage}** · {hours_basis(selected_garage)}")
        st.caption(f"Requested stay: {arrival:%a %Y-%m-%d %H:%M} to {arrival + timedelta(minutes=duration):%a %Y-%m-%d %H:%M}")
        st.write(f"**Arrival-day hours:** {operating_hours(selected_garage, arrival.date())}")
        monday = arrival.date() - timedelta(days=arrival.weekday())
        st.dataframe([
            {"Day": (monday + timedelta(days=i)).strftime("%A"),
             "Date": (monday + timedelta(days=i)).isoformat(),
             "Operating hours": operating_hours(selected_garage, monday + timedelta(days=i))}
            for i in range(7)
        ], hide_index=True)
        if selected_garage.rule_row:
            notes = selected_garage.rule_row.get("hours_exceptions", "").strip()
            if notes:
                st.caption(f"Schedule exceptions: {notes}")
        st.caption("Hours are from the inventory and modeled rules; they do not establish real-time availability. Overnight access may begin on the preceding day.")
    elif not eligible:
        st.info("No garage within the search radius meets the requested stay.")

    st.caption("Routing by OSRM or Valhalla · Map data © OpenStreetMap contributors · "
               "[Improve the map](https://www.openstreetmap.org/fixthemap)")
    st.plotly_chart(
        route_figure([g for g, price in eligible], origin, destination, route),
        config={
            "scrollZoom": True,
            "displayModeBar": True,
            "displaylogo": False,
            "modeBarButtonsToRemove": [
                "toImage", "zoom2d", "pan2d", "select2d", "lasso2d", "autoScale2d",
            ],
        },
    )


    # Wall-clock runtime of this Streamlit run, including route-service waits.
    elapsed = perf_counter() - generation_start
    with runtime_display.container():
        runtime_col, distance_col = st.columns(2)
        runtime_col.metric("Total result generation time", f"{elapsed:.3f} s")
        if route is not None and not incomplete(route):
            total_km = (route.drive.meters + route.meters) / 1000
            distance_col.metric("Total route distance", f"{total_km:.3f} km")
            distance_col.caption(
                f"Drive: {route.drive.meters / 1000:.3f} km · "
                f"Walk: {route.meters / 1000:.3f} km"
            )
        else:
            distance_col.metric("Total route distance", "Unavailable")
        if route is not None:
            distance_col.caption(f"Via {route.garage}")
        if elapsed < 30.0:
            st.caption("Runtime target (< 30 s): met.")
        else:
            st.caption("Runtime target (< 30 s): not met.")
        st.caption("Server-side elapsed time for this run; cached results may be faster. "
                   "Browser rendering and map tile loading are excluded.")


if __name__ == "__main__":
    main()
