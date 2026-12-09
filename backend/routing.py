"""Turning an OpenRouteService driving route into the exits the PWA guides to."""

# ORS step "type" codes that correspond to peeling off to the right (highway exits
# are typically keep-right / slight-right onto a ramp). See ORS docs; also matched
# textually against "ramp"/"exit" for robustness.
RIGHT_MANEUVER_TYPES = {5, 13}   # 5 = slight right, 13 = keep right
RIGHTISH_MANEUVER_TYPES = {1, 3, 5, 13}  # + right, sharp right (fallback pool)


def extract_exits(route_geojson):
    """Pull exit-maneuver waypoints from an ORS driving-car geojson response.

    Returns a list of {lat, lon, distance_m, name, instruction, exit_number} where
    distance_m is cumulative from the route start to that maneuver. name/
    instruction/exit_number let the client tell the driver *which* exit (exit_number
    is only present on some off-ramp/roundabout steps -- carried through when ORS
    provides it). A step counts as an exit if it's a keep-right/slight-right
    maneuver or its text mentions a ramp/exit; if none match we fall back to all
    right-ish maneuvers so the client still has something to approach."""
    feat = route_geojson["features"][0]
    coords = feat["geometry"]["coordinates"]        # [[lon,lat], ...]
    exits, fallback = [], []
    cumulative = 0.0
    for seg in feat["properties"]["segments"]:
        for st in seg["steps"]:
            start_cum = cumulative
            cumulative += st.get("distance", 0.0)
            wp = st.get("way_points", [0])[0]
            lon, lat = coords[wp][0], coords[wp][1]
            entry = {
                "lat": lat, "lon": lon, "distance_m": start_cum,
                "name": st.get("name") or "",
                "instruction": st.get("instruction") or "",
                "exit_number": st.get("exit_number"),
            }
            text = (entry["instruction"] + " " + entry["name"]).lower()
            stype = st.get("type")
            if stype in RIGHT_MANEUVER_TYPES or "ramp" in text or "exit" in text:
                exits.append(entry)
            elif stype in RIGHTISH_MANEUVER_TYPES:
                fallback.append(entry)
    return exits or fallback
