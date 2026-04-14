"""Region configuration utilities."""


def get_region_config(
    region_name="Europe",
    lat_lower=45.0,
    lat_upper=70.0,
    lon_lower=-10.0,
    lon_upper=40.0,
    grid_resolution_deg=2.0,
    simulation_duration_days=1.0,
    min_elevation_deg=5.0,
    epoch=None,
):
    """Return a region configuration dictionary.

    All parameters are optional and can be overridden with keyword arguments.
    The epoch dict should contain Gregorian UT1 fields (year, month, day,
    hour, minute, second) — no ``utc`` key since OrbitPy uses the ``@type``
    field ``GREGORIAN_UT1`` instead.
    """
    if float(lat_lower) >= float(lat_upper):
        raise ValueError("lat_lower must be strictly smaller than lat_upper.")
    if float(lon_lower) >= float(lon_upper):
        raise ValueError("lon_lower must be strictly smaller than lon_upper.")
    if float(grid_resolution_deg) <= 0:
        raise ValueError("grid_resolution_deg must be > 0.")
    if float(simulation_duration_days) <= 0:
        raise ValueError("simulation_duration_days must be > 0.")
    if float(min_elevation_deg) < 0 or float(min_elevation_deg) >= 90:
        raise ValueError("min_elevation_deg must be in [0, 90).")

    if epoch is None:
        epoch = {
            "year": 2024,
            "month": 1,
            "day": 1,
            "hour": 0,
            "minute": 0,
            "second": 0,
        }
    else:
        if not isinstance(epoch, dict):
            raise TypeError("epoch must be a dictionary with Gregorian date fields.")
        for required_key in ["year", "month", "day", "hour", "minute", "second"]:
            if required_key not in epoch:
                raise ValueError("epoch is missing required key '{}'".format(required_key))

    return {
        "region_name": region_name,
        "lat_lower": lat_lower,
        "lat_upper": lat_upper,
        "lon_lower": lon_lower,
        "lon_upper": lon_upper,
        "grid_resolution_deg": grid_resolution_deg,
        "simulation_duration_days": simulation_duration_days,
        "min_elevation_deg": min_elevation_deg,
        "epoch": epoch,
    }


if __name__ == "__main__":
    config = get_region_config()
    print(config)
