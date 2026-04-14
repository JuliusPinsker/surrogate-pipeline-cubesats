"""Build simple constellation dictionaries for OrbitPy."""


def build_constellation(sma, ecc, inc, num_sats, num_planes, aop=0):
    """Build a list of OrbitPy-style orbit-state dictionaries.

    Parameters
    ----------
    sma : float
        Semi-major axis in kilometers.
    ecc : float
        Eccentricity.
    inc : float
        Inclination in degrees.
    num_sats : int
        Total number of satellites.
    num_planes : int
        Number of orbital planes.
    aop : float, optional
        Argument of perigee in degrees.
    """
    if float(sma) <= 6378.137:
        raise ValueError("sma must be greater than Earth's equatorial radius in km (6378.137).")
    if float(ecc) < 0 or float(ecc) >= 1:
        raise ValueError("ecc must be in [0, 1).")
    if float(inc) < 0 or float(inc) > 180:
        raise ValueError("inc must be in [0, 180] degrees.")
    if num_sats <= 0:
        raise ValueError("num_sats must be > 0")
    if num_planes <= 0:
        raise ValueError("num_planes must be > 0")
    if num_sats % num_planes != 0:
        raise ValueError("num_sats must be divisible by num_planes for even distribution")

    sats_per_plane = num_sats // num_planes
    constellation = []

    for plane_index in range(num_planes):
        raan_value = plane_index * (360.0 / float(num_planes))

        for sat_index in range(sats_per_plane):
            # Distribute satellites evenly by true anomaly within each plane
            true_anomaly_value = sat_index * (360.0 / float(sats_per_plane))

            sat_dict = {
                "date": {
                    "@type": "GREGORIAN_UT1",
                    "year": 2024,
                    "month": 1,
                    "day": 1,
                    "hour": 0,
                    "minute": 0,
                    "second": 0,
                },
                "state": {
                    "@type": "KEPLERIAN_EARTH_CENTERED_INERTIAL",
                    "sma": float(sma),
                    "ecc": float(ecc),
                    "inc": float(inc),
                    "raan": float(raan_value),
                    "aop": float(aop),
                    "ta": float(true_anomaly_value),
                },
            }
            constellation.append(sat_dict)

    return constellation


if __name__ == "__main__":
    test_constellation = build_constellation(
        sma=7078,
        ecc=0.0,
        inc=98.0,
        num_sats=12,
        num_planes=3,
        aop=0,
    )

    for index, satellite in enumerate(test_constellation):
        state = satellite["state"]
        print(
            "sat_{:02d}: sma={} km, ecc={}, inc={} deg, raan={} deg, aop={} deg, ta={} deg".format(
                index,
                state["sma"],
                state["ecc"],
                state["inc"],
                state["raan"],
                state["aop"],
                state["ta"],
            )
        )
