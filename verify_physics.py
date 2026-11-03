# checks the generator's elevation angles against skyfield's independent altaz
import numpy as np
from sgp4.api import jday
from skyfield.api import load, wgs84, EarthSatellite
import generate_cells as g

ts = load.timescale()
SITES = [(52, 13), (60, 20), (40, 0)]     # lat, lon inside the european region
MASK = g.ELEV_MASK_DEG


def generator_elevation(el, epoch_days, jds, frs, jd_ut1, lat, lon):
    # same math as the generator: earth fixed position, local up vector, elevation
    ecef = g.propagate_ecef({"sats": [el]}, jds, frs, jd_ut1, epoch_days)[0]
    phi, lam = np.radians(lat), np.radians(lon)
    N = g.AE / np.sqrt(1 - g.E2 * np.sin(phi) ** 2)
    obs = np.array([N * np.cos(phi) * np.cos(lam), N * np.cos(phi) * np.sin(lam),
                    N * (1 - g.E2) * np.sin(phi)])
    up = np.array([np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)])
    los = ecef - obs[:, None]
    sin_el = (up[:, None] * los).sum(0) / np.linalg.norm(los, axis=0)
    return np.degrees(np.arcsin(np.clip(sin_el, -1, 1)))


def check(name, el):
    y, mo, d, h, mi, se = g.EPOCH
    jd0, fr0 = jday(y, mo, d, h, mi, se)
    epoch_days = (jd0 + fr0) - 2433281.5
    secs = np.arange(0, 6 * 3600, 60.0)       # 6 hours at 60 s
    times = ts.utc(y, mo, d, h, mi, se + secs)
    jds, frs = np.full(len(secs), jd0), fr0 + secs / 86400.0

    sat = EarthSatellite.from_satrec(g.make_satrec(*el[:6], epoch_days, *el[6:]), ts)
    print(f"\n{name}")
    for lat, lon in SITES:
        e_gen = generator_elevation(el, epoch_days, jds, frs, times.ut1, lat, lon)
        e_ref = (sat - wgs84.latlon(lat, lon)).at(times).altaz()[0].degrees
        diff = np.abs(e_gen - e_ref)
        agree = ((e_gen >= MASK) == (e_ref >= MASK)).mean() * 100
        print(f"  ({lat}N, {lon}E)  max diff = {diff.max():.4f} deg  "
              f"median = {np.median(diff):.4f} deg  mask agreement = {agree:.2f}%")


check("LEO circular, 550 km, i = 53 deg", (g.AE + 550, 0.0, 53.0, 40.0, 0.0, 10.0))
check("Molniya, e = 0.70, i = 63.4 deg", (g.a_from_revs_per_day(2.0), 0.70, 63.4, 50.0, 270.0, 0.0))
# first satellite of the first repeat-ground-track design, with its corrected mean motion
check("repeat ground track, first design", g.sample_rgt(1, g.RNG_SEED)[0]["sats"][0])
