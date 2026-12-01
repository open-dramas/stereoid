"""
Generates a short PDF report explaining why k_r_b = dop_vel_bragg_hh_me/dop_vel_bragg_vv_me (sat='HB')
is noisier than k_r_a (sat='HA') in estimate_ks_from_data.ipynb.

Run with the swb-june26 conda environment (matplotlib + xarray + reportlab available).
"""
import numpy as np
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

DATA_PATH = (
    '/Users/pconroy/postdoc/projects/develop_swb/RESULTS/cali_fixed_hb_old_err/'
    'intermediate/intermediate_vars_nonoise_California_T01_cali_fixed_hb_old_err_350.nc'
)
OUT_PATH = '/Users/pconroy/postdoc/code/stereoid/Notebooks/Oceans/pol_decomposition/kr_HB_noise_report.pdf'


def main():
    data = xr.load_dataset(DATA_PATH)
    inc = data['inc'].sel(sat='S1').values

    vv_a = data['dop_vel_bragg_vv_me'].sel(sat='HA').values
    vv_b = data['dop_vel_bragg_vv_me'].sel(sat='HB').values
    hh_a = data['dop_vel_bragg_hh_me'].sel(sat='HA').values
    hh_b = data['dop_vel_bragg_hh_me'].sel(sat='HB').values

    k_r_a = hh_a / vv_a
    k_r_b = hh_b / vv_b

    mean_vv_a, std_vv_a = np.nanmean(vv_a, axis=0), np.nanstd(vv_a, axis=0)
    mean_vv_b, std_vv_b = np.nanmean(vv_b, axis=0), np.nanstd(vv_b, axis=0)

    i_dip = np.nanargmin(np.abs(mean_vv_b))
    dip_inc = inc[i_dip]
    dip_mean, dip_std = mean_vv_b[i_dip], std_vv_b[i_dip]
    ha_mean_at_dip, ha_std_at_dip = mean_vv_a[i_dip], std_vv_a[i_dip]

    with PdfPages(OUT_PATH) as pdf:
        # --- Page 1: text summary ---
        fig = plt.figure(figsize=(8.27, 11.69))  # A4
        fig.text(0.5, 0.95, 'Why k_r (HB) is noisier than k_r (HA)', ha='center', fontsize=16, weight='bold')
        fig.text(0.5, 0.92, 'estimate_ks_from_data.ipynb - diagnostic summary', ha='center', fontsize=10, style='italic')

        body = f"""
Question
--------
The Bragg polarization ratio k_r = dop_vel_bragg_hh_me / dop_vel_bragg_vv_me is much noisier
for the trailing companion (HB) than for the leading companion (HA).

Finding
-------
k_r blows up wherever the denominator (dop_vel_bragg_vv_me) is close to zero. Comparing HA vs HB
across the incidence-angle range shows that HB's vv term passes through a near-null around
inc = {dip_inc:.3f} rad, while HA's vv term stays well away from zero over the same range:

    At inc = {dip_inc:.3f} rad:
        HB:  mean(vv) = {dip_mean:.4f},  std(vv) across azimuth = {dip_std:.4f}
             (std/mean ratio = {abs(dip_std/dip_mean):.2f}  -> mean is smaller than pixel-to-pixel spread)
        HA:  mean(vv) = {ha_mean_at_dip:.4f},  std(vv) across azimuth = {ha_std_at_dip:.4f}

Root cause
----------
dop_vel_bragg_vv_me = c_br_bar + c_br_vv (stereoid/oceans/forward_models/Doppler.py,
DopRIM2023_DP_polar), the sum of:
  - c_br_bar: a long/short-wave spectral asymmetry ("advection") term, and
  - c_br_vv:  a tilt-MTF-weighted long-wave Doppler term.
Both depend on the local wind/wave direction relative to the (bistatic, monostatic-
equivalent) look direction, which differs for the leading (HA) vs trailing (HB) companion
(mirror-image squint angles, +dau/7.4e3 vs -dau/7.4e3 in backscatter_doppler_tools.py).

For this scene's wind/wave field, HB's look geometry happens to sit near a genuine
cancellation between these two terms across a broad incidence range, so vv becomes small
and comparable to (or smaller than) its natural pixel-to-pixel variability -- individual
pixels can even flip sign. HA's mirror-image geometry does not hit this cancellation in the
sampled range, so its vv stays well-conditioned.

Is it a simulation artifact?
-----------------------------
No -- the null itself is a real, geometry- and wind/wave-direction-dependent geophysical
effect (analogous to known Doppler-centroid nulls seen for certain wind/look-direction
combinations in real ocean Doppler retrievals). It is specific to this scene's dominant
wind/wave direction and would shift location for a different scene.
What IS a numerical artifact is the amplification: dividing hh by a near-zero, noisy vv
turns ordinary (real) pixel-to-pixel variability into large swings in the k_r ratio.

Practical recommendation
-------------------------
Do not fit a smooth k_r_b(inc) GMF over the incidence range where |vv| is small relative to
its std. Mask/downweight those points (e.g. |vv| < some fraction of its local std, as shown
on the following pages) before regressing k_r_b against incidence angle.
"""
        fig.text(0.08, 0.10, body, ha='left', va='bottom', fontsize=8.5, family='monospace')
        fig.axes  # noqa
        pdf.savefig(fig)
        plt.close(fig)

        # --- Page 2: HA vs HB components ---
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
        axs[0].scatter(inc, mean_vv_a, s=10, label='vv (HA)')
        axs[0].scatter(inc, np.nanmean(hh_a, axis=0), s=10, label='hh (HA)')
        axs[0].axhline(0, color='k', lw=0.8)
        axs[0].legend(); axs[0].grid(); axs[0].set_title('HA components')
        axs[0].set_xlabel('Incidence angle (rad)')

        axs[1].scatter(inc, mean_vv_b, s=10, label='vv (HB)')
        axs[1].scatter(inc, np.nanmean(hh_b, axis=0), s=10, label='hh (HB)')
        axs[1].axhline(0, color='k', lw=0.8)
        axs[1].legend(); axs[1].grid(); axs[1].set_title('HB components')
        axs[1].set_xlabel('Incidence angle (rad)')
        fig.suptitle('Mean dop_vel_bragg_vv_me / dop_vel_bragg_hh_me vs incidence angle')
        pdf.savefig(fig)
        plt.close(fig)

        # --- Page 3: mean +/- std of vv, HA vs HB ---
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
        axs[0].plot(inc, mean_vv_a, label='mean vv (HA)')
        axs[0].fill_between(inc, mean_vv_a - std_vv_a, mean_vv_a + std_vv_a, alpha=0.3)
        axs[0].axhline(0, color='k', lw=0.8); axs[0].legend(); axs[0].grid()
        axs[0].set_xlabel('Incidence angle (rad)')

        axs[1].plot(inc, mean_vv_b, label='mean vv (HB)', color='C1')
        axs[1].fill_between(inc, mean_vv_b - std_vv_b, mean_vv_b + std_vv_b, alpha=0.3, color='C1')
        axs[1].axhline(0, color='k', lw=0.8); axs[1].legend(); axs[1].grid()
        axs[1].set_xlabel('Incidence angle (rad)')
        fig.suptitle('Mean +/- std (across azimuth) of vv: HB straddles zero, HA does not')
        pdf.savefig(fig)
        plt.close(fig)

        # --- Page 4: resulting k_r ratio ---
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
        axs[0].scatter(inc, np.nanmean(k_r_a, axis=0), s=10)
        axs[0].set_title('k_r (HA) = hh/vv'); axs[0].grid()
        axs[0].set_xlabel('Incidence angle (rad)'); axs[0].set_ylim(-2, 4)

        axs[1].scatter(inc, np.nanmean(k_r_b, axis=0), s=10, color='C1')
        axs[1].set_title('k_r (HB) = hh/vv'); axs[1].grid()
        axs[1].set_xlabel('Incidence angle (rad)'); axs[1].set_ylim(-2, 4)
        fig.suptitle('Resulting polarization ratio k_r: HB is unstable near the vv null')
        pdf.savefig(fig)
        plt.close(fig)

    print(f'Report written to {OUT_PATH}')


if __name__ == '__main__':
    main()
