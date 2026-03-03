from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple


WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)


def _geodetic_to_ecef(lat_rad: float, lon_rad: float, alt_m: float) -> Tuple[float, float, float]:
	sin_lat = math.sin(lat_rad)
	cos_lat = math.cos(lat_rad)
	sin_lon = math.sin(lon_rad)
	cos_lon = math.cos(lon_rad)

	n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
	x = (n + alt_m) * cos_lat * cos_lon
	y = (n + alt_m) * cos_lat * sin_lon
	z = (n * (1.0 - WGS84_E2) + alt_m) * sin_lat
	return x, y, z


def _ecef_to_enu(
	dx: float,
	dy: float,
	dz: float,
	ref_lat_rad: float,
	ref_lon_rad: float,
) -> Tuple[float, float, float]:
	sin_lat = math.sin(ref_lat_rad)
	cos_lat = math.cos(ref_lat_rad)
	sin_lon = math.sin(ref_lon_rad)
	cos_lon = math.cos(ref_lon_rad)

	east = -sin_lon * dx + cos_lon * dy
	north = -sin_lat * cos_lon * dx - sin_lat * sin_lon * dy + cos_lat * dz
	up = cos_lat * cos_lon * dx + cos_lat * sin_lon * dy + sin_lat * dz
	return east, north, up


def gps_to_enu(
	locations: Sequence[Dict[str, float]],
) -> List[Dict[str, float]]:
	"""
	Convert a list of location dicts to ENU meters.

	Each input dict must include: timestamp, longitude, latitude.
	The first GPS point becomes the origin (0, 0, 0) in ENU.
	Altitude is assumed to be 0 for all points.
	"""
	if not locations:
		return []

	ref = locations[0]
	ref_lon_deg = ref.get("longitude")
	ref_lat_deg = ref.get("latitude")
	ref_ts = ref.get("timestamp")
	if ref_lon_deg is None or ref_lat_deg is None or ref_ts is None:
		return []

	ref_lon_rad = math.radians(ref_lon_deg)
	ref_lat_rad = math.radians(ref_lat_deg)

	ref_x, ref_y, ref_z = _geodetic_to_ecef(ref_lat_rad, ref_lon_rad, 0.0)

	enu_points: List[Dict[str, float]] = []
	for loc in locations:
		ts = loc.get("timestamp")
		lon_deg = loc.get("longitude")
		lat_deg = loc.get("latitude")
		if ts is None or lon_deg is None or lat_deg is None:
			continue

		lon_rad = math.radians(lon_deg)
		lat_rad = math.radians(lat_deg)
		x, y, z = _geodetic_to_ecef(lat_rad, lon_rad, 0.0)

		dx = x - ref_x
		dy = y - ref_y
		dz = z - ref_z
		east, north, up = _ecef_to_enu(dx, dy, dz, ref_lat_rad, ref_lon_rad)
		enu_points.append({"timestamp": ts, "x": east, "y": north, "z": up})

	return enu_points
