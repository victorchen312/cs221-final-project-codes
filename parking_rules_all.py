"""V9 inventory adapter. Estimates, not verified live tariffs or availability."""
import csv, re, math
from datetime import datetime, time, timedelta, date
from functools import lru_cache
COLS=[('opens_weekdays','closes_weekdays','hourly_rate_weekdays')]*5+[('opens_Saturday','closes_Saturday','hourly_rate_Saturday'),('Opens_Sunday','Close_Sunday','hourly_rate_Sunday')]
TYPES={'garage','lot','offstreet_facility','garage_and_lot'}
def minute(s):
    m=re.fullmatch(r'(\d{1,2}):(\d{2})(\+1)?',s.strip())
    if not m: raise ValueError(s)
    h,n=int(m[1]),int(m[2]); assert 0<=h<=24 and 0<=n<60 and (h!=24 or n==0)
    return h*60+n+(1440 if m[3] else 0)
def holiday(d,notes):
    notes=notes.lower()
    return ('closed christmas' in notes or 'closed thanksgiving and christmas' in notes) and d.month==12 and d.day==25 or ('closed thanksgiving' in notes and d.month==11 and d.weekday()==3 and 22<=d.day<=28)
def window(row,d):
    a,b,_=COLS[d.weekday()]; notes=row.get('hours_exceptions','')
    if holiday(d,notes): return None
    try:
        lo,hi=minute(row[a]),minute(row[b])
        if d.weekday() in (3,4):
            match=re.search(r'\b'+('Thu' if d.weekday()==3 else 'Fri')+r' (\d\d:\d\d)-(\d\d:\d\d(?:\+1)?)',notes)
            if match: lo,hi=map(minute,match.groups())
        if hi<lo: hi+=1440
        if hi==lo: return None
        return lo,hi
    except (ValueError,AssertionError,KeyError): return None

def allowed(row,arrival,duration):
    if not 0<duration<=1440:return False
    end=arrival+timedelta(minutes=duration); last=(end-timedelta(microseconds=1)).date()
    notes=row.get('hours_exceptions','').lower()
    if ('no overnight' in notes or 'overnight parking not allowed' in notes) and last!=arrival.date():return False
    if any(holiday(arrival.date()+timedelta(days=i),notes) for i in range((last-arrival.date()).days+1)):return False
    covered=arrival
    for offset in (-1,0,1):
        d=arrival.date()+timedelta(days=offset); w=window(row,d)
        if w is None:continue
        base=datetime.combine(d,time()); a,b=[base+timedelta(minutes=m) for m in w]
        if a<=covered<b:covered=b
        if covered>=end:return True
    return False

def rate_bands(text):
    if re.fullmatch(r'\d+(?:\.\d+)?',text):return [(0,1440,float(text))]
    # Explicit meter bands; only used for fee estimation, not curb eligibility.
    m=re.fullmatch(r'(\d+(?:\.\d+)?) \(open-12PM\); (\d+(?:\.\d+)?) \(12-3PM\); (\d+(?:\.\d+)?) \(3-6PM\)',text)
    if m:return [(540,720,float(m[1])),(720,900,float(m[2])),(900,1080,float(m[3]))]
    return []
def meter_quote(row, arrival, duration):
    # Simulation only: stay entirely inside the modeled charging window.
    # Do not infer legal parking or free parking outside charging hours.
    if not 0 < duration <= 60 or row.get('meter_status') != 'M': return None
    end = arrival + timedelta(minutes=duration)
    w = window(row, arrival.date())
    if w is None or end.date() != arrival.date(): return None
    a = arrival.hour*60 + arrival.minute + arrival.second/60
    b = a + duration
    if not w[0] <= a < b <= w[1]: return None
    bands = rate_bands(row[COLS[arrival.weekday()][2]].strip())
    covered = sum(max(0,min(b,hi)-max(a,lo)) for lo,hi,r in bands)
    if abs(covered-duration)>1e-6: return None
    return round(sum(max(0,min(b,hi)-max(a,lo))*r/60 for lo,hi,r in bands),2)

def quote(row,arrival,duration,purpose='parking'):
    if row.get('parking_type') == 'street_meter_record':
        return meter_quote(row,arrival,duration) if purpose=='parking' else None
    if row.get('parking_type') not in TYPES or not allowed(row,arrival,duration):return None
    if purpose=='pickup_dropoff':
        try:return 0.0 if 0<duration<=float(row.get('free_dropoff_max_minutes','')) else None
        except ValueError:return None
    end=arrival+timedelta(minutes=duration); last=(end-timedelta(microseconds=1)).date(); text=row[COLS[arrival.weekday()][2]].strip()
    # Explicit duration-limited flat tariff; Golden Gateway entry restriction.
    m=re.fullmatch(r'(\d+(?:\.\d+)?) flat \((\d+) h\)',text)
    if m:
        if last!=arrival.date() or duration>int(m[2])*60:return None
        if 'Golden Gateway' in row['name'] and arrival.time()<=time(7):return None
        return float(m[1])
    # Package price is known at the stated duration only, not extrapolated.
    m=re.fullmatch(r'(\d+(?:\.\d+)?) per (\d+) h',text)
    if m:return float(m[1]) if last==arrival.date() and duration==int(m[2])*60 else None
    current=arrival; total=0.
    while current<end:
        bands=rate_bands(row[COLS[current.weekday()][2]].strip()); mins=current.hour*60+current.minute+current.second/60
        band=next((b for b in bands if b[0]<=mins<b[1]),None)
        if band is None:return None
        nxt=min(end,datetime.combine(current.date(),time())+timedelta(minutes=band[1]))
        total+=(nxt-current).total_seconds()/3600*band[2];current=nxt
    # Only explicit early-bird conditions with unambiguous same-day windows.
    if last==arrival.date():
        for suffix in ('','_2'):
            days=row.get(f'flat_rate{suffix}_days',''); cond=row.get(f'flat_rate{suffix}_conditions',''); price=row.get(f'flat_rate{suffix}_usd','')
            if days not in ('Mon-Fri','Sat-Sun','Mon-Sun'):continue
            if days=='Mon-Fri' and arrival.weekday()>=5 or days=='Sat-Sun' and arrival.weekday()<5:continue
            m=re.fullmatch(r'Enter (\d\d:\d\d)-(\d\d:\d\d), exit (by|before) (\d\d:\d\d)(?:, same day)?',cond)
            if m:
                a,b,c=minute(m[1]),minute(m[2]),minute(m[4]); t=arrival.hour*60+arrival.minute; e=(end-datetime.combine(arrival.date(),time())).total_seconds()/60
                if a<=t<=b and (e<c or m[3]=='by' and e==c):
                    try:total=min(total,float(price))
                    except ValueError:pass
    return round(total,2)
@lru_cache(maxsize=2)
def inventory_audit(path,modified):
    from collections import Counter
    counts=Counter(); rows=[]; ids=set()
    with open(path,encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            counts[r['parking_type']]+=1
            if r['parking_id'] in ids: raise ValueError('Duplicate parking ID')
            ids.add(r['parking_id'])
            try:
                lat,lon=float(r['lat']),float(r['lon'])
                if not (math.isfinite(lat) and math.isfinite(lon) and abs(lat)<=90 and abs(lon)<=180):continue
            except (ValueError,KeyError):continue
            rows.append(r)
    return dict(counts),tuple(rows)

@lru_cache(maxsize=4)
def load_inventory(path,modified,include_meters=False):
    counts, rows=inventory_audit(path,modified)
    out=[]
    for r in rows:
        if r['parking_type']=='street_meter_record':
            if include_meters and r.get('meter_status')=='M':out.append(r)
        elif r['parking_type'] in TYPES and r.get('hours_basis')=='facility_access':
            notes=(r.get('rate_schedule_notes','')+' '+r.get('hours_exceptions','')).lower()
            if any(t in notes for t in ('same facility as','customer parking','valet only','not public parking')):continue
            out.append(r)
    return tuple(out)

def shortlist(eligible,destination,distance,limit):
    # Screen every eligible candidate; route only the closest in each group.
    # Keeping off-street and meter quotas separate prevents meter domination.
    groups={False:[],True:[]}
    for g,price in eligible:
        groups[bool(getattr(g,'rule_row',None) and g.rule_row.get('parking_type')=='street_meter_record')].append((g,price))
    return [pair for group in groups.values() for pair in sorted(group,key=lambda pair:(distance(pair[0].location,destination),pair[1],pair[0].name))[:limit]]

def read_drivers(path):
    with open(path,encoding='utf-8-sig',newline='') as f:
        rows=[r for r in csv.DictReader(f) if (r.get('driver_id') or '').strip()]
    if len({r['driver_id'] for r in rows})!=len(rows):raise ValueError('Duplicate driver IDs')
    for r in rows:
        if not all(math.isfinite(float(r[k])) for k in ('start_lat','start_lon')):raise ValueError('Invalid driver coordinates')
    return rows
def traffic_multiplier(t):
    if t.weekday()>=5:return 1.0
    h=t.hour+t.minute/60
    return 1.6 if 7<=h<10 else 1.8 if 16<=h<19 else 1.15 if 10<=h<16 else 1.0
