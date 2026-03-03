# Sensor Processing

## gps_to_enu.py
Input: Locations dict
Output: Anchor points in meters

## point_interp.py
input: interpolated point, anchor points for curve or spline

- use a sliding window spline regression to interpolate locations in space. so for each timestep, use the spline that wraps it most evenly on both sides in time? (skipp first couple points and end couple points


## parse_bdd.py
-  


