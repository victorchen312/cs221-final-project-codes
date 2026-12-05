# San Francisco Parking Optimizer

Use Python 3.11 or 3.12. From this folder, run:

```sh
python -m pip install -r requirements.txt
python -m streamlit run parking_demo.py
```

The app opens on a real OpenStreetMap basemap centered on San Francisco.
Garage A, Garage B, and Your destination are labeled. Use **City view** to
return to the overview, **Destination** to zoom in, the scroll wheel or pinch
to change zoom, and drag to pan.

Enter a starting point and a destination. Choose a garage to see the purple
driving route from the starting point and the blue walking route to the
destination. The table shows route distances, estimated times, and total travel
time. The baseline rank adds parking price, the selected walking-time penalty,
and $0.50 per driving minute. The optional survey rank applies that driving
penalty in the same units as the learned price coefficient. Garage arrival time
is the planned time at the garage. Driving estimates exclude live traffic.

Demo garage locations and rates are illustrative. The app sends route coordinates
to FOSSGIS OSRM and tries Valhalla when OSRM fails. Online routing and map tiles
require internet access. The map and any successful legs remain visible if a
provider fails. A garage needs both legs to receive a rank. Use **Retry
unavailable routes** to retry. An eligible local pedestrian graph can supply
walking routes independently of the online services. Driving still uses online
routing.

## Compare multiple nearby options

The trip planner combines sampled locations and online routing in one view.
Choose **Driver starting point** and **Sampled destination** independently.
The coordinate fields display each sampled pin. Choose **Custom** to enter
your own coordinates. With a sampled destination, the app routes through its
four to eight sample facilities, subject to the selected search radius. Select
a garage below the ranked results to display its driving and walking legs.

Sampled facility pins come from the inventory. The selected scenario supplies
illustrative hourly fees. The app prorates them by the entered duration and
does not enforce access hours or stay limits for sampled facilities. Route
metrics come from the same routing pipeline as custom trips. You can toggle the
simulation-trained weights or upload a survey and enable its weights.

With a custom destination and no garage CSV, the two original demo garages
are used. A custom garage CSV takes precedence for either destination and uses
its stated access hours, stay limits and rates. The local pedestrian map can
still be supplied independently.

To reproduce the offline experiment, install the requirements and run this
command from the extracted project folder:

```sh
python simulate_preferences.py sf_driver_locations_50.csv sf_parking_inventory.csv
```

Seed 221 draws 50 distinct downtown meter pins as destination proxies and pairs
them with the 50 driver origins. Each destination has four to eight managed
facilities within 1,500 m. The 12 scenarios per pair use assumed prices,
straight-line-based drive and walk estimates, and stochastic synthetic choices.
Schedules qualify the starting facility pool; eligibility for a particular real
stay and route quality are not measured by the simulation.

Conditional logistic regression learns price, walk and drive coefficients from
complete choice sets. Every validation fold holds out one driver and their paired
destination. On 600 simulated trips, the model ranked 439 choices first (73.2%)
and the heuristic ranked 412 first (68.7%).

The files in simulation_results contain the 50 destinations, the candidate-level
choices, and the evaluation. For real multi-option survey uploads, use
respondent_id, trip_id, preference, parking_id, price, walk_minutes, drive_minutes,
and chosen. Give each candidate a row and mark exactly one option per trip with
chosen=1. The earlier A/B survey format is also supported.

### Remaining proposal work

- Enrich real downtown candidates with current prices, time limits, and restrictions,
  then connect them to the app's eligibility and cost calculations. Incorporate curb
  rules and day-specific schedules where applicable.
- Supply a local OpenStreetMap pedestrian extract and validate UCS against several
  checked routes. The simulation's distance proxies are not network routes.
- Analyze the published user-research datasets and collect current parking
  priorities and pairwise choices from residents and frequent visitors. Fit the
  model and baseline on the same participant-held-out comparison.
- Run the planned paired pilot with three to five volunteers using the optimizer
  and an existing app. Record decision time, estimated cost, network walking
  distance, preference match, and satisfaction.

## Use a real map and garage data

1. Obtain a downtown San Francisco OpenStreetMap .pbf extract that covers your
   garages, destinations, and surrounding paths. Enter its local path in the sidebar.
2. Prepare a CSV using the demo_garages.csv header. Enter garage pedestrian-exit
   coordinates, daily local opening/closing times in HH:MM, maximum stay in minutes,
   and dollars per hour. Matching opening and closing times specify 24-hour access.
   A closing time earlier than opening time specifies an overnight window.
3. Enter the CSV path, destination coordinates, arrival date and time in San
   Francisco local time, and stay duration. Select a garage to display its route.

The CSV models a repeating daily operating window and one prorated hourly rate.
Use garage records that fit those assumptions. Weekend or holiday schedules,
tiered rates, billing increments, taxes, live occupancy, and curbside restrictions
would require additional data and rules.

Real-map routing uses explicitly mapped OpenStreetMap pedestrian ways, such as
footways, crossings tagged as footways, pedestrian streets, steps, and paths
designated for pedestrians. Local routing matches input coordinates to
pedestrian nodes within 25 m. Map labels show the entered coordinates. Enter
coordinates at the mapped pedestrian exits and destination entrance for the
best match. Incomplete sidewalk mapping can produce no connected route.

Walk distance is the sum of the displayed path's segment lengths. Walking time
uses 75 m/min. Map tiles require an internet connection in the viewer.

## Learn preferences and evaluate

Ask respondents to choose between two eligible garages for each trip. Vary price
and walking time independently, randomize A/B position, and record one stated
preference per respondent. Use this CSV header:

```csv
respondent_id,preference,a_price,a_minutes,b_price,b_minutes,choice
```

Use anonymous respondent IDs, preferences Save money, Balanced, or Walk less,
prices in dollars, times in minutes, and choices A or B. Include examples for
all three preferences and several respondents in each group. Upload the CSV in
the sidebar. Both labels must remain in training after any respondent is held
out. The app compares logistic regression with the weighted baseline on the same
held-out questions. Enable the learned ranking to use the fitted coefficients.

For the 3–5 volunteer pilot in the proposal, record each person's preference
before testing, alternate which app they try first, and assign comparable trips
to the prototype and the comparison app. Record one row per attempt:

```csv
participant_id,task_id,tool,attempt_order,decision_seconds,selected_garage,estimated_price,walking_meters,satisfaction_1_to_5
```

Compare paired differences by participant. Treat the results as a small usability
pilot. The code runs the model comparison; the survey and pilot require real
participants.

## Code entry points

- parking_demo.py contains the HW3 ShortestPathProblem, pricing, ranking,
  preference training, and Streamlit interface.
- util.py provides the supplied HW3 UniformCostSearch.
- map_util.py provides the HW3 CityMap and PBF reader. It imports osmium when a
  local map is loaded, so online routing can run without a PBF parser.
