"""Batch benchmark for the CS221 parking optimizer. Run with Streamlit."""
import csv
import json
from datetime import datetime, time
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from dataclasses import replace

import pandas as pd
import streamlit as st
import parking_demo_six as demo
import rush_preferences_six as rush
import hashlib
import destination_samples as ds

ROOT = Path(__file__).resolve().parent


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def benchmark_trip(origin, destination, destination_id, arrival, duration,
                   preference, radius, scenario, learned, route_lookup,
                   build_map, garage_file=None, include_meters=False, limit=8, rush_models=None):
    start = perf_counter()
    if garage_file:
        garages = demo.read_garages(garage_file)
    else:
        garages = demo.load_rule_garages(demo.resolve_inventory(), include_meters=include_meters)
    weights = rush.scoring_weights(preference, arrival, rush_models)
    rate = demo.PREFERENCES[preference]
    nearby = [g for g in garages if demo.compute_distance(g.location, destination) <= radius]
    trips = []
    candidates = [(g, g.price(arrival,duration)) for g in nearby]
    candidates = [(g,price) for g,price in candidates if price is not None]
    eligible = len(candidates)
    selected = demo.preference_shortlist(candidates,origin,destination,arrival,weights,int(limit),preference)
    missing = 0
    for garage, price in selected:
        walk = route_lookup('foot', garage.location, destination)
        drive = route_lookup('car', origin, garage.location)
        if walk is None or drive is None:
            missing += 1
            continue
        route = demo.make_recommendation(garage, price, walk.meters, walk.points, rate, weights)
        drive = demo.adjusted_drive(drive, arrival)
        drive_rate = demo.DRIVE_DOLLARS_PER_MINUTE
        if weights is not None:
            drive_rate = -weights[2] if len(weights) == 3 else drive_rate * abs(weights[0])
        trips.append(replace(route, drive=drive, score=rush.objective_score(weights, price, route.minutes, drive.minutes)))
    trips = demo.rank_complete_routes(trips, weights, preference)
    best = trips[0] if trips else None
    if build_map:
        demo.route_figure([g for g,price in selected], origin, destination, best).to_json()
    elapsed = perf_counter() - start
    return dict(preference=preference, price_weight=-weights[0], walk_weight=-weights[1], drive_weight=-weights[2], objective_score=best.score if best else None, generation_time_s=elapsed, traffic_period=rush.traffic_period(arrival), traffic_multiplier=rush.traffic_multiplier(arrival), base_driving_time_min=best.drive.minutes/rush.traffic_multiplier(arrival) if best else None, parking_price=best.price if best else None, adjusted_driving_time_min=best.drive.minutes if best else None, garage=best.garage if best else None,
                driving_distance_m=best.drive.meters if best else None,
                walking_distance_m=best.meters if best else None,
                total_route_distance_m=best.drive.meters + best.meters if best else None,
                eligible_garages=eligible, shortlisted_candidates=len(selected), complete_routes=len(trips), missing_routes=missing,
                status=('partial' if missing else 'ok') if best else ('no_route' if eligible else 'no_eligible_garage'),
                runtime_target_met=elapsed < 30)


def main():
    st.title('Parking Optimizer — Batch Benchmark')
    st.caption('Evaluate driver × destination combinations using the existing online routing and ranking logic.')
    seed = st.sidebar.number_input('Destination sampling seed', 0, 2147483647, 221)
    force = st.sidebar.checkbox('Generate new downtown proxy samples', False)
    try:
        drivers = demo.rules.read_drivers(ROOT / 'sf_driver_locations_rev5 (1).csv')
        destinations, source, proxies = ds.sample_destinations(ROOT, demo.resolve_inventory(), int(seed), force_inventory=force)
        st.caption(f'Destination source: {source}')
        if proxies:
            st.warning('Destination samples are street-coordinate proxies, not verified visitor addresses.')
        st.download_button('Download 50 destination samples', ds.csv_text(destinations), 'sf_destinations_50.csv', 'text/csv')
        assert len(drivers) == len({r['driver_id'] for r in drivers}) == 50
        assert len(destinations) == len({r['destination_id'] for r in destinations}) == 50
        for d in drivers:
            float(d['start_lat']); float(d['start_lon'])
        for d in destinations:
            float(d['lat']); float(d['lon'])
    except (OSError, KeyError, ValueError, AssertionError) as e:
        st.error(f'Expected 50 unique drivers and 50 unique destinations with valid coordinates: {e}')
        return
    with st.sidebar:
        st.header('Benchmark settings')
        n_driver = st.number_input('Drivers', 1, 50, 50)
        n_dest = st.number_input('Destinations', 1, 50, 50)
        date = st.date_input('Arrival date')
        clock = st.time_input('Arrival time', time(12))
        duration = st.number_input('Parking duration (min)', 1, 1440, 60)
        preference = st.selectbox('Preference', list(demo.PREFERENCES), index=1)
        radius = st.number_input('Search radius (m)', 100, 10000, 1500, 100)
        include_meters = st.checkbox('Include street meters (simulation only)', False)
        limit = st.number_input('Route candidates per parking group',1,100,8)
        scenario = 1  # published tariffs, not synthetic scenarios
        garage_file = st.text_input('Optional local garage CSV path') or None
        learned = False  # legacy parameter, six-mode policy supersedes it
        use_survey = st.checkbox("Use survey-derived six-mode scoring", True)
        cache = st.checkbox('Reuse successful routes within this batch', True)
        build_map = st.checkbox('Include map figure creation and JSON serialization', True)
        st.caption('Meter simulation assumes 60-minute maximum and charging windows; actual curb legality is unknown. Shortlist is approximate.')
    upload = st.sidebar.file_uploader('Combined rush survey CSV',type='csv')
    rush_models = None
    default_survey = ROOT / "rush_survey_10_volunteers.csv"
    payload = upload.getvalue() if upload else default_survey.read_bytes() if default_survey.is_file() else None
    if use_survey and not payload:
        st.error("Survey CSV missing; upload it or disable survey scoring."); return
    if use_survey and payload:
        try:
            rush_models, metrics, respondents = st.cache_data(show_spinner=False)(rush.fit_survey)(payload)
            st.sidebar.write(f'Survey respondents / votes per scenario: {respondents}')
            st.sidebar.dataframe(metrics)
        except (ValueError, KeyError, ImportError) as e:
            st.error(str(e)); return
    try:
        active_weights = rush.scoring_weights(preference, datetime.combine(date, clock), rush_models)
    except ValueError as e:
        st.error(str(e)); return
    st.write(f"Active mode: {preference}; {rush.traffic_period(datetime.combine(date, clock))}")
    st.write(f"J = Price + {-active_weights[1]:.4f} × Walk + {-active_weights[2]:.4f} × Adjusted drive")
    st.info(rush.ranking_description(preference))
    inventory = demo.resolve_inventory()
    counts, located = demo.rules.inventory_audit(str(inventory),inventory.stat().st_mtime_ns)
    st.metric('Total inventory records',sum(counts.values()))
    st.dataframe([{'Type':k,'Records':v} for k,v in sorted(counts.items())],hide_index=True)
    total = n_driver * n_dest
    st.metric('Planned combinations', total)
    st.warning('Public routing services are rate-limited. A full batch can take hours or longer. Use a small pilot first; for large runs use an authorized routing service or self-hosted routing. Do not run parallel batches against public endpoints.')
    settings = dict(shortlist_policy="strict_priority_v2", destination_sha256=hashlib.sha256(ds.csv_text(destinations).encode()).hexdigest(), destination_seed=int(seed), policy_version=rush.POLICY_VERSION, use_survey=use_survey, active_weights=list(active_weights), survey_sha256=hashlib.sha256(payload).hexdigest() if payload else None, n_driver=n_driver, n_dest=n_dest, arrival=str(datetime.combine(date, clock)), duration=duration,
                    preference=preference, radius=radius, scenario=scenario, learned=learned,
                    cache=cache, build_map=build_map, garage_file=garage_file, include_meters=include_meters, limit=limit, inventory_mtime=(demo.resolve_inventory()).stat().st_mtime_ns)
    output = ROOT / 'parking_benchmark_priority_results.csv'
    meta = ROOT / 'parking_benchmark_priority_settings.json'
    resume = st.checkbox('Resume matching checkpoint (if available)', True)
    if st.button('Run benchmark', type='primary'):
        records = []
        if resume and output.exists():
            if not meta.exists() or json.loads(meta.read_text()) != settings:
                st.error('Checkpoint settings differ. Uncheck resume to start over (overwrites prior results).')
                return
            records = read_rows(output)
        else:
            output.unlink(missing_ok=True)
            meta.write_text(json.dumps(settings, indent=2))
        done = {(r['driver_id'], r['destination_id']) for r in records}
        route_cache = {}
        def lookup(mode, a, b):
            key = (mode, a.latitude, a.longitude, b.latitude, b.longitude)
            if cache and key in route_cache:
                return route_cache[key]
            result = demo.fetch_route(mode, a, b)
            if cache and result is not None:
                route_cache[key] = result
            return result
        progress = st.progress(min(len(done)/total, 1.0))
        status = st.empty()
        for driver in drivers[:n_driver]:
            for dest in destinations[:n_dest]:
                key = (driver['driver_id'], dest['destination_id'])
                if key in done:
                    continue
                status.write(f'Running {len(done)+1}/{total}: {key[0]} → {key[1]}')
                origin = demo.GeoLocation(float(driver['start_lat']), float(driver['start_lon']))
                destination = demo.GeoLocation(float(dest['lat']), float(dest['lon']))
                begin = perf_counter()
                try:
                    result = benchmark_trip(origin, destination, key[1], datetime.combine(date, clock),
                                            duration, preference, radius, scenario, learned, lookup, build_map, garage_file, include_meters, limit, rush_models)
                    result['error'] = ''
                except Exception as e:
                    result = dict(generation_time_s=perf_counter()-begin, garage=None, driving_distance_m=None,
                                  walking_distance_m=None, total_route_distance_m=None, eligible_garages=None,
                                  complete_routes=None, missing_routes=None, status='error', runtime_target_met=False,
                                  error=str(e))
                fields = ['price_weight','walk_weight','drive_weight','objective_score','generation_time_s','traffic_period','base_driving_time_min','traffic_multiplier','parking_price','adjusted_driving_time_min','garage','driving_distance_m','walking_distance_m','total_route_distance_m','eligible_garages','shortlisted_candidates','complete_routes','missing_routes','status','runtime_target_met','error']
                row = dict(driver_id=key[0], destination_id=key[1], preference=preference, **{f: result.get(f) for f in fields})
                with output.open('a', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    if f.tell() == 0:
                        writer.writeheader()
                    writer.writerow(row)
                done.add(key)
                progress.progress(len(done)/total)
        status.success(f'Completed {len(done)} combinations.')
    if output.exists():
        df = pd.read_csv(output)
        st.subheader('Saved benchmark results')
        if meta.exists():
            st.caption('Saved settings: ' + meta.read_text())
        valid = df[df.status.isin(['ok', 'partial'])]
        full = df[df.status == 'ok']
        c1,c2,c3,c4 = st.columns(4)
        c1.metric('Recorded trips', len(df))
        c2.metric('Complete shortlisted routes (trips)', len(full))
        c3.metric('Median runtime (all)', f'{df.generation_time_s.median():.3f} s')
        c4.metric('Usable result <30 s (all trips)', f'{((df.status.isin(["ok", "partial"])) & (df.generation_time_s < 30)).mean():.1%}')
        st.write('Runtime and distance summary (usable results; distances in meters)')
        st.dataframe(valid[['generation_time_s','total_route_distance_m','walking_distance_m']].describe(percentiles=[.5,.95]))
        st.dataframe(df, hide_index=True)
        st.download_button('Download benchmark CSV', output.read_bytes(), output.name, 'text/csv')
        st.caption('Runtime excludes shared input loading, browser rendering, Streamlit widget overhead and checkpoint writing. Resume starts with an empty in-memory route cache. Partial results may omit better garages.')

if __name__ == '__main__':
    main()
