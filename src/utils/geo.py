"""Great-circle distance (km) and initial bearing (degrees, 0 = north, 90 = east) between two points. The arguments are
numpy arrays (or plain numbers) of latitudes and longitudes in degrees."""
import numpy as np

R_EARTH_KM = 6371.0


def distance_km(lat1, lng1, lat2, lng2):
    """Great-circle (haversine) distance in km."""
    p1, p2, dl = np.radians(lat1), np.radians(lat2), np.radians(lng2 - lng1)
    h = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R_EARTH_KM * np.arcsin(np.sqrt(h))


def bearing(lat1, lng1, lat2, lng2):
    """Initial bearing in degrees from point 1 to point 2."""
    p1, p2, dl = np.radians(lat1), np.radians(lat2), np.radians(lng2 - lng1)
    x = np.sin(dl) * np.cos(p2)
    y = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return (np.degrees(np.arctan2(x, y)) + 360) % 360
