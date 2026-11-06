"""Great-circle distance (km) and initial bearing (degrees, 0 = north, 90 = east) as DuckDB SQL expressions."""
R_EARTH_KM = 6371.0


def hav_sql(lat1, lng1, lat2, lng2) -> str:
    """SQL expression for the great-circle distance (km) between two points."""
    return (f"2*{R_EARTH_KM}*asin(sqrt(pow(sin(radians({lat2}-{lat1})/2),2)+cos(radians({lat1}))*cos(radians({lat2}))"
            f"*pow(sin(radians({lng2}-{lng1})/2),2)))")


def bearing_sql(lat1, lng1, lat2, lng2) -> str:
    """SQL expression for the initial bearing (degrees) from point 1 to point 2."""
    return (f"(degrees(atan2(sin(radians({lng2}-{lng1}))*cos(radians({lat2})), cos(radians({lat1}))*sin(radians({lat2}))"
            f"-sin(radians({lat1}))*cos(radians({lat2}))*cos(radians({lng2}-{lng1}))))+360)%360")
