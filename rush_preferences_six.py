"""Shared rush-hour policy and survey-based pairwise preference model."""
import csv
import io
import math

WALK_WEIGHTS = {'Save money': .25, 'Balanced': .50, 'Walk less': 1.0}

def traffic_period(arrival):
    h = arrival.hour + arrival.minute / 60
    if arrival.weekday() >= 5: return 'Weekend'
    if 7 <= h < 10: return 'Morning rush'
    if 16 <= h < 19: return 'Evening rush'
    return 'Weekday off-peak'

def is_rush(arrival):
    return traffic_period(arrival) in ('Morning rush', 'Evening rush')

def traffic_multiplier(arrival):
    period = traffic_period(arrival)
    if period == 'Morning rush': return 1.6
    if period == 'Evening rush': return 1.8
    if period == 'Weekday off-peak' and 10 <= arrival.hour < 16: return 1.15
    return 1.0

def baseline_weights(preference, rush):
    # Provisional dollar-equivalent weights, not survey findings.
    return (-1., -WALK_WEIGHTS[preference], -(.85 if rush else .50))

# A and B: fee USD, actual estimated walking minutes, traffic-inclusive driving minutes.
CHOICES = [((6,4,22),(10,4,12)), ((12,3,15),(7,10,15)),
           ((8,3,24),(8,10,12)), ((5,8,25),(11,3,14)),
           ((10,9,12),(6,4,22)), ((9,5,16),(6,8,20)),
           ((7,12,10),(11,3,18)), ((13,2,11),(5,12,23))]
FIELDS = ['respondent_id','period','scenario_id','a_price','a_walk_min','a_drive_min','b_price','b_walk_min','b_drive_min','choice']

def survey_rows(respondent):
    for period in ('off_peak','rush'):
        for i,(a,b) in enumerate(CHOICES,1):
            # Reverse alternate pairs to reduce systematic position bias.
            if i % 2 == (0 if period == 'rush' else 1): a,b=b,a
            yield dict(zip(FIELDS,[respondent,period,i,*a,*b,'']))

def fit_individual_survey(payload):
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import expit
    rows=list(csv.DictReader(io.StringIO(payload.decode('utf-8-sig') if isinstance(payload,bytes) else payload)))
    ids=set(); seen=set(); data={'off_peak':[], 'rush':[]}
    for r in rows:
        who=r['respondent_id'].strip(); p=r['period'].strip(); c=r['choice'].strip().upper()
        if not who or p not in data or c not in ('A','B'): raise ValueError('Each row needs a respondent ID, valid period and A/B choice.')
        key=(who,p,r['scenario_id'])
        if key in seen: raise ValueError(f'Duplicate answer: {key}')
        seen.add(key); ids.add(who)
        vals=np.array([float(r[k]) for k in FIELDS[3:9]])
        if not np.isfinite(vals).all() or (vals<0).any(): raise ValueError('Invalid price/time values')
        data[p].append((who,(vals[:3]-vals[3:])/np.array([10,10,10]),int(c=='A')))
    if len(ids)<3: raise ValueError('At least three respondents required; aim for 20–30 or more.')
    def fit(items):
        x=np.array([r[1] for r in items]); y=np.array([r[2] for r in items])
        if len(set(y))<2 or np.linalg.matrix_rank(x)<3: raise ValueError('Need both choices and independent price/walk/drive tradeoffs in each training fold.')
        def loss(w):
            z=x@w
            return np.logaddexp(0,z).sum()-y@z+.5*(w@w)
        res=minimize(loss,[-1.,-1.,-1.],bounds=[(None,0)]*3,method='L-BFGS-B')
        if not res.success: raise ValueError('Preference model fit failed')
        return res.x
    models={}; metrics={}
    for p,items in data.items():
        if {r[0] for r in items} != ids: raise ValueError('Each respondent must answer both periods.')
        correct=base=0
        for who in sorted(ids):
            train=[r for r in items if r[0]!=who]; test=[r for r in items if r[0]==who]
            w=fit(train)
            for _,x,y in test:
                correct+=int(int(x@w>=0)==y)
                base+=int(int(x@np.array(baseline_weights('Balanced',p=='rush'))>=0)==y)
        models[p]=(fit(items)/10).tolist()
        metrics[p]={'accuracy':correct/len(items),'baseline':base/len(items),'choices':len(items)}
    return models,metrics,len(ids)


# Aggregate counts preserve the binomial likelihood, but not respondent identity.
def fit_survey(payload):
    import numpy as np
    from scipy.optimize import minimize
    text = payload.decode('utf-8-sig') if isinstance(payload, bytes) else payload
    reader = csv.DictReader(io.StringIO(text))
    if not {'choice_A qty', 'choice_B qty'}.issubset(reader.fieldnames or []):
        models, metrics, n = fit_individual_survey(payload)
        for m in metrics.values(): m['validation'] = 'Leave-one-respondent-out'
        return models, metrics, n
    data = {'off_peak': [], 'rush': []}
    seen = set()
    for r in reader:
        p, sid = r['period'].strip(), r['scenario_id'].strip()
        if p not in data or not sid or (p,sid) in seen:
            raise ValueError('Expected one aggregate row per period and scenario.')
        seen.add((p,sid))
        a,b = int(r['choice_A qty']), int(r['choice_B qty'])
        if min(a,b)<0 or a+b<=0: raise ValueError('Invalid vote counts.')
        vals=np.array([float(r[k]) for k in FIELDS[3:9]])
        if not np.isfinite(vals).all() or (vals<0).any(): raise ValueError('Invalid price/time values.')
        data[p].append((sid,(vals[:3]-vals[3:])/10,a,b))
    totals={a+b for items in data.values() for _,_,a,b in items}
    if len(totals)!=1 or not totals: raise ValueError('Expected the same number of votes per scenario.')
    def fit(items):
        x=np.array([r[1] for r in items]); a=np.array([r[2] for r in items]); b=np.array([r[3] for r in items])
        if np.linalg.matrix_rank(x)<3 or min(a.sum(),b.sum())==0: raise ValueError('Insufficient independent tradeoffs or choice variation.')
        def loss(w):
            z=x@w
            return (a*np.logaddexp(0,-z)+b*np.logaddexp(0,z)).sum()+.5*(w@w)
        res=minimize(loss,[-1.,-1.,-1.],bounds=[(None,0)]*3,method='L-BFGS-B')
        if not res.success: raise ValueError('Preference model fit failed.')
        return res.x
    models={}; metrics={}
    for p,items in data.items():
        if len(items)<4: raise ValueError('Need at least four scenarios per period.')
        correct=base=insample=total=0
        full=fit(items)
        for sid,x,a,b in items:
            w=fit([r for r in items if r[0]!=sid])
            correct+=a if x@w>=0 else b
            base+=a if x@np.array(baseline_weights('Balanced',p=='rush'))>=0 else b
            insample+=a if x@full>=0 else b
            total+=a+b
        models[p]=(full/10).tolist()
        metrics[p]={'accuracy':correct/total,'baseline':base/total,'training_accuracy':insample/total,'choices':total,'validation':'Leave-one-scenario-out (aggregate votes)'}
    return models,metrics,next(iter(totals))


# Versioned policy: survey-derived driving tradeoff + explicit user preferences.
POLICY_VERSION = "six-mode-priority-v2"
PREFERENCE_FACTORS = {
    "Save money": (0.25, 0.5),
    "Balanced": (0.50, 1.0),
    "Walk less": (2.00, 1.0),
}

def scoring_weights(preference, arrival, models=None):
    """Return negative utility coefficients in USD-equivalent units.

    Survey weights are pooled by time period, NOT fitted by preference.
    A walking-cost floor restores explicit user preference when the
    pooled model estimates zero walking disutility.
    """
    walk_floor, drive_factor = PREFERENCE_FACTORS[preference]
    period = "rush" if is_rush(arrival) else "off_peak"
    if models is None:
        walk_cost, drive_cost = 0.0, (0.85 if period == "rush" else 0.50)
    else:
        wp, ww, wd = map(float, models[period])
        if not all(math.isfinite(w) and w <= 0 for w in (wp, ww, wd)) or -wp < 1e-8:
            raise ValueError("Cannot normalize survey weights: invalid or near-zero price coefficient.")
        walk_cost, drive_cost = ww / wp, wd / wp
    # Add any learned walking disutility to the mode-specific walking floor.
    return (-1.0, -(walk_cost + walk_floor), -drive_cost * drive_factor)

def objective_score(weights, price, walk_minutes, adjusted_drive_minutes):
    return -sum(w * x for w, x in zip(weights, (price, walk_minutes, adjusted_drive_minutes)))


def ranking_key(preference, price, walk_meters, score, name):
    """Strict primary preference, weighted score as secondary criterion."""
    if preference == "Save money":
        return (price, score, name)
    if preference == "Walk less":
        return (walk_meters, score, name)
    if preference == "Balanced":
        return (score, price, name)
    raise ValueError(f"Unknown preference: {preference}")


def ranking_description(preference):
    return {"Save money": "Lowest parking fee first; weighted score breaks ties.",
            "Walk less": "Shortest walking distance first; weighted score breaks ties.",
            "Balanced": "Lowest weighted score first; parking fee breaks ties."}[preference]
