"""Tabulate the cross-pol Bragg relations used by the dual-pol wave-Doppler estimator.

The NRCS decomposition returns the cross-pol component as one term, because its Bragg
and wave-breaking parts enter the observables with the same coefficients. The inversion
(retrieval_tools.pol_decomposition_dop, config key crosspol_table_file) splits it with
the co-pol Bragg component and gives the Bragg part its own Doppler, through relations
that depend almost only on the incidence angle:

    sigma_brc = rho(inc) * nrcs_bragg_me(M)                 (cross-pol Bragg NRCS)
    v_brc     = v_vv + alpha(inc) * (v_hh - v_vv)           (cross-pol Bragg Doppler)

The alpha relation is exact in DopRIM: the VV, HH and cross-pol Bragg long-wave terms
differ only by their tilt MTF, so alpha = (Mt_cp - Mt_vv) / (Mt_hh - Mt_vv), which
depends on the incidence angle and only weakly on the sea state. tau, the cross-pol
over co-pol wave-breaking NRCS (sigma_wbc = tau(inc) * nrcs_wb(M)), is tabulated for
reference only.

This script takes the per-incidence medians of alpha, rho and tau from one run of the
current model (cross-pol Bragg term from 1971c57, B_wb = 0.022 from a9f604d), per
companion, on the S1 incidence grid (radians, as the k_r/k_s LUT), and writes them to a
netCDF file. The input run is the California scene, so a validation on that scene is
in-sample for rho and alpha. The tables hold for the orbit direction of the input run:
for the other direction HA and HB swap (mirror symmetry of the formation).
"""
import numpy as np
import xarray as xr

RUN_DIR = '/Users/pconroy/postdoc/projects/develop_swb/RESULTS/cali_nov26_3'
RUN = 'cali_nov26_3'
OUT_FILE = '/Users/pconroy/postdoc/projects/develop_swb/LUT/20261001/crosspol_bragg_tables_ascending.nc'
B_WB = 0.022  # B_wb of the input run (tau includes it)


def column_stats(x):
    """Median and 10/90 % percentiles along azimuth, per incidence column."""
    return (np.nanmedian(x, axis=0), np.nanpercentile(x, 10, axis=0),
            np.nanpercentile(x, 90, axis=0), np.sum(np.isfinite(x), axis=0))


def main():
    im = xr.open_dataset(f'{RUN_DIR}/intermediate/intermediate_vars_nonoise_California_T01_{RUN}_350.nc')
    l1b = xr.open_dataset(f'{RUN_DIR}/L1b/GDC_California_T01_{RUN}_350.nc')
    scene = xr.open_dataset(f'{RUN_DIR}/input_scene/input_scene.nc')
    inc = l1b.inc.sel(sat='S1').values                       # S1 incidence [rad], per column
    u10 = np.hypot(scene.wnd_u.values, scene.wnd_v.values)
    order = np.argsort(inc)

    sats = ['HA', 'HB']
    out = {k: [] for k in ['alpha', 'alpha_p10', 'alpha_p90', 'rho_db', 'rho_db_p10', 'rho_db_p90',
                           'tau_db', 'tau_db_p10', 'tau_db_p90', 'count']}
    for sat in sats:
        g = lambda v, **k: im[v].sel(sat=sat, **k).values
        v_vv, v_hh, v_brc = g('dop_bragg_vv_me'), g('dop_bragg_hh_me'), g('dop_bragg_cross_me')
        alpha = (v_brc - v_vv) / (v_hh - v_vv)
        rho_db = 10 * np.log10(g('nrcs_bragg_cross_me') / g('nrcs_bragg_me', pol='M'))
        tau_db = 10 * np.log10(g('nrcs_wb_cross_me') / g('nrcs_wb', pol='M'))
        for name, x in [('alpha', alpha), ('rho_db', rho_db), ('tau_db', tau_db)]:
            med, p10, p90, cnt = column_stats(np.where(np.isfinite(x), x, np.nan))
            out[name].append(med[order])
            out[f'{name}_p10'].append(p10[order])
            out[f'{name}_p90'].append(p90[order])
        out['count'].append(cnt[order])

    tables = xr.Dataset(
        {k: (('sat', 'incidence'), np.stack(v)) for k, v in out.items()},
        coords={'sat': sats, 'incidence': inc[order]},
        attrs={
            'description': 'Cross-pol scattering terms relative to stored co-pol terms, per-incidence medians '
                           '(with 10/90 % percentiles over azimuth): '
                           'sigma_brc = rho * nrcs_bragg_me(M); v_brc = v_vv + alpha * (v_hh - v_vv); '
                           'sigma_wbc = tau * nrcs_wb(M). rho and tau in dB.',
            'source_run': RUN,
            'geometry': 'ascending (for descending passes swap HA and HB)',
            'B_wb': B_WB,
            'u10_range_m_s': f'{np.nanpercentile(u10, 1):.1f}-{np.nanpercentile(u10, 99):.1f}',
            'incidence_units': 'rad (S1 incidence)',
            'note': 'Outside the tabulated incidence range, hold the end values (np.interp).',
        },
    )
    tables.to_netcdf(OUT_FILE)
    print(f'wrote {OUT_FILE}')
    return tables


if __name__ == '__main__':
    t = main()
    for sat in t.sat.values:
        s = t.sel(sat=sat)
        idx = [0, s.incidence.size // 2, -1]
        print(sat, 'inc [deg]', np.degrees(s.incidence.values[idx]).round(1),
              '| alpha', s.alpha.values[idx].round(3), '| rho [dB]', s.rho_db.values[idx].round(2),
              '| tau [dB]', s.tau_db.values[idx].round(2))
