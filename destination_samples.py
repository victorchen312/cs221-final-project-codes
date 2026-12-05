"""Shared reproducible destination selection for the demo and benchmark."""
import csv
import math
import random
from pathlib import Path


def read_destinations(path):
    rows, ids, coords = [], set(), set()
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            key = str(row.get('destination_id') or '').strip()
            try:
                lat, lon = float(row['lat']), float(row['lon'])
            except (ValueError, TypeError, KeyError):
                continue
            point = (round(lat, 6), round(lon, 6))
            if not key or key == 'Custom' or key in ids or point in coords or not (-90 <= lat <= 90 and -180 <= lon <= 180):
                continue
            ids.add(key); coords.add(point)
            rows.append(dict(destination_id=key, lat=lat, lon=lon, street_address=row.get('street_address') or row.get('address') or key))
    return rows


def sample_destinations(root, inventory, seed=221, count=50, force_inventory=False):
    root = Path(root)
    if not force_inventory:
        for path in (root/'simulation_results'/'sf_destinations_50.csv', root/'sf_destinations_50.csv'):
            if path.is_file():
                rows = read_destinations(path)
                if len(rows) >= count:
                    return (rows if len(rows)==count else random.Random(seed).sample(rows,count)), str(path), False
        proxy = root / 'sf_destinations_50_proxy.csv'
        if seed == 221 and proxy.is_file():
            rows = read_destinations(proxy)
            if len(rows) == count:
                return rows, str(proxy), True
    # Street meter reference points are proxies, NOT verified trip destinations.
    points = {}
    with Path(inventory).open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            if row.get('parking_type') != 'street_meter_record':
                continue
            try:
                lat, lon = float(row['lat']), float(row['lon'])
            except (ValueError, TypeError, KeyError):
                continue
            # Approximate downtown SF bounding box; no claim of legal access.
            if not (37.775 <= lat <= 37.810 and -122.425 <= lon <= -122.390):
                continue
            point = (round(lat,6),round(lon,6))
            points.setdefault(point, row.get('address') or row.get('name') or str(point))
    if len(points)<count:
        raise ValueError(f'Only {len(points)} distinct downtown proxy coordinates; need {count}.')
    chosen = random.Random(seed).sample(sorted(points),count)
    return [dict(destination_id=f'T{i:03d}',lat=p[0],lon=p[1],street_address=points[p]) for i,p in enumerate(chosen,1)], f'Inventory street-coordinate proxies (seed {seed})', True


def csv_text(rows):
    import io
    out=io.StringIO()
    writer=csv.DictWriter(out,fieldnames=['destination_id','lat','lon','street_address'])
    writer.writeheader(); writer.writerows(rows)
    return out.getvalue()
