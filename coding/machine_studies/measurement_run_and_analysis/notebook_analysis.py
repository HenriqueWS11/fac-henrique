# %% [markdown]
#  # IVU Transverse Impedance Analysis
#
#
#
#  Analysis of two-bunch IVU transverse impedance measurements.
#
#
#
#  The workflow consists of:
#
#
#
#  1. Loading and preparing measurement data
#
#  2. Calculating bunch-to-bunch orbit differences
#
#  3. Inspecting orbit profiles
#
#  4. Calculating the IVU orbit response
#
#  5. Projecting the measured orbit onto the IVU response
#
#  6. Fitting the transverse kick factor
#
#  7. Visualizing the final results

# %%
import os
import numpy as np
import matplotlib.pyplot as plt

from apsuite.commisslib.impedance_ivu_meas import ImpedanceIVUAnalysis, ImpedanceIVUMeasAllBumps

# %% [markdown]
#  ## 1. Measurement data
#
#
#
#  Define the measurement file paths. Each file represents one measurement.

# %%
base_data_dir = os.path.join(
    "/mnt",
    "shared",
    "screens-iocs",
    "data_by_day",
)


# %% [markdown]
#  ### 12/10 data

# %%
data_dir = os.path.join(base_data_dir, "2026-10-12-SI_IVU_impedance_measurement")

files = [f for f in os.listdir(data_dir) if f.startswith('ivu')]
files = [f for f in files if 'wrong' not in f and '501' not in f]
file_paths_12_10 = [os.path.join(data_dir, f) for f in files]

file_paths_12_10.sort()
file_paths_12_10


# %% [markdown]
#  ### 26/10 data

# %%
data_dir = os.path.join(base_data_dir, "2026-10-26-SI_IVU_impedance_measurement")

files = [f for f in os.listdir(data_dir) if f.startswith('ivu')]
file_paths_26_10 = [os.path.join(data_dir, f) for f in files]

file_paths_26_10.sort()
file_paths_26_10


# %% [markdown]
#  ## New Analysis Pipeline
#
#  ### A. Data Loading and Preparation

# %%
measurement = ImpedanceIVUMeasAllBumps(
    ivu_name='ivu18_08',
    isonline=False,
)

measurement.load_and_apply(
    file_paths_26_10[3]
)

measurement.analyze('y')

# %%
print(measurement)

# %% [markdown]
# #### Measurement and preparation summary.

# %%
print(f'IVU: {measurement.ivu_name}')
print(f'Gap: {measurement.gap:.3f} mm')

# %%
print('\nAcquisition joining:')
print(
    '  Acquisition mode: '
    f'{measurement.data[0]["params"]["acquisition_mode"]}'
)

print('\nScan dimensions:')
print(f'  Bumps: {measurement.n_bumps}')
print(f'  Acquisitions per bump: {measurement.n_acquisitions}')
print(f'  BPMs: {measurement.n_bpms}')
print(f'  Turns per acquisition: {measurement.n_turns}')

print('\nCommon BPM metadata:')
print(f'  BPM indices: {measurement.bpm_indices[:5]} ... {measurement.bpm_indices[-5:]}')
print(f'  BPM names: {measurement.bpm_names[:2]} ... {measurement.bpm_names[-2:]}')
print(f'  BPM spos: {measurement.spos_bpms[:2]} ... {measurement.spos_bpms[-2:]} m')

# %%
print('\nPrescribed bump settings')
for bump_index, bump_settings in enumerate(
    measurement.bump_settings
):
    print(f'  Bump {bump_index}: {bump_settings}')

# %% [markdown]
# Bump inference:

# %%
# One SOFB reference orbit per bump configuration.
sofb_refs = np.asarray([
    bump_data['data'][0]['sofb_refy'] for bump_data in measurement.data
])

# Subtract the first bump reference orbit from all reference orbits.
ref_difference = sofb_refs - sofb_refs[0]

# Mean absolute reference-orbit variation across the bump scan.
mean_reference_change = np.mean(np.abs(ref_difference), axis=0)

# The two BPMs with the largest mean variation define the bump location.
bump_bpm_indices = np.argsort(mean_reference_change)[-2:]
bump_bpm_indices = np.sort(bump_bpm_indices)


fig, axs = plt.subplots(1, 3, figsize=(19, 5.5))

labels = [f"Bump {bump['psy']*1e-3} mm" for bump in measurement.bump_settings]

for i in range(measurement.n_bumps):
    axs[0].plot(
        sofb_refs[i], linewidth=1, label=labels[i]
    )
    axs[1].plot(
        ref_difference[i], linewidth=1, label=labels[i]
    )

axs[0].set_title('SOFB reference orbits')
axs[0].set_xlabel('SOFB BPM index')
axs[0].set_ylabel('Vertical orbit [µm]')
axs[0].grid()
axs[0].legend(fontsize='small')

axs[1].set_title(f"Reference orbits relative to Bump {measurement.bump_settings[0]['psy']*1e-3} mm")
axs[1].set_xlabel('SOFB BPM index')
axs[1].set_ylabel('Vertical orbit [µm]')
axs[1].grid()
axs[1].legend(fontsize='small')

axs[2].plot(mean_reference_change.T)
axs[2].axvline(x=bump_bpm_indices[0], color='g', linestyle='--', linewidth=0.8, label = (f'Selected BPM ({bump_bpm_indices[0]})'))
axs[2].axvline(x=bump_bpm_indices[1], color='g', linestyle='--', linewidth=0.8, label = (f'Selected BPM ({bump_bpm_indices[1]})'))
axs[2].set_xlim(30, 90)
axs[2].set_title('Mean reference-subtracted orbit')
axs[2].set_xlabel('SOFB BPM index')
axs[2].set_ylabel('Mean absolute orbit change [µm]')
axs[2].grid()
axs[2].legend();

# %%
print('Measured bump calculation')
print(
    f'  Selected SOFB BPM indices: '
    f'{measurement.bump_info["bpm_indices"]}'
)

print('\nPrescribed and measured bump values')
for i, (settings, y0) in enumerate(
    zip(measurement.bump_settings, measurement.y0)
):
    nominal_y0 = 1e-3 * settings['psy']

    print(
        f'  Bump {i}: '
        f'nominal = {nominal_y0:+.3f} mm, '
        f'measured = {y0:+.3f} mm'
    )

# %% [markdown]
# ### B. Orbit arrays and statistics

# %%
print('Vertical orbit processing')

print(
    f'  Acquisition means: '
    f'{measurement.acquisition_orbit_stats["y"]["mean"].shape}'
)
print(
    f'  Final orbit means: '
    f'{measurement.orbit_stats["y"]["mean"].shape}'
)
print(
    f'  Samples per bump and BPM: '
    f'{measurement.orbit_stats["y"]["n_samples"]}'
)

print('\nMean charge differences')
for i, delta_charge in enumerate(measurement.delta_charge):
    print(
        f'  Bump {i}: '
        f'{delta_charge:.6f} nC'
    )

# %% [markdown]
# ### C. Fits

# %% [markdown]
# IVU Orbit Response

# %%
print('IVU orbit response')
print(
    f'  Horizontal response shape: '
    f'{measurement.M_ivu["x"].shape}'
)
print(
    f'  Vertical response shape: '
    f'{measurement.M_ivu["y"].shape}'
)
print(
    f'  Model IVU indices: '
    f'{measurement.ivu_response_info["ivu_indices"]}'
)
print(
    f'  Finite-difference kick: '
    f'{measurement.ivu_response_info["delta_vkick"]:.2e} rad'
)

# %% [markdown]
# Individual Kicks' Fit

# %%
fit_y = measurement.relative_kick_fit['y']

print('Relative vertical kicks')
for i, (y0, theta, theta_err) in enumerate(
    zip(
        measurement.y0,
        fit_y['theta'],
        fit_y['theta_err'],
    )
):
    print(
        f'  Bump {i}: '
        f'y0 = {y0:+.3f} mm, '
        f'theta = {theta:+.4f} +/- '
        f'{theta_err:.4f} urad/nC'
    )

print('\nConstraint and fit diagnostics')
print(
    f'  Sum of fitted kicks: '
    f'{fit_y["constraint_residual"]:.3e} urad/nC'
)
print(
    f'  Reduced chi2: '
    f'{fit_y["reduced_chi2"]:.3f}'
)

# %%
relative_fit = measurement.relative_kick_fit['y']
global_fit = measurement.kperp_fit['y']

print('Completed vertical analysis')
print(f'  IVU: {measurement.ivu_name}')
print(f'  Gap: {measurement.gap:.3f} mm')

print('\nRelative kick fit')
print(
    f'  Constraint residual: '
    f'{relative_fit["constraint_residual"]:.3e} urad/nC'
)
print(
    f'  Reduced chi2: '
    f'{relative_fit["reduced_chi2"]:.3f}'
)

print('\nDirect kick-factor fit')
print(
    f'  Slope: {global_fit["slope"]:.6f} +/- '
    f'{global_fit["slope_err"]:.6f} urad/(nC mm)'
)
print(
    f'  k_perp: {global_fit["kperp"]:.3f} +/- '
    f'{global_fit["kperp_err"]:.3f} V/(pC m)'
)
print(
    f'  Formal k_perp uncertainty: '
    f'{global_fit["kperp_err_formal"]:.3f} V/(pC m)'
)
print(
    f'  Error inflation: '
    f'{global_fit["inflation"]:.3f}'
)
print(
    f'  Reduced chi2: '
    f'{global_fit["reduced_chi2"]:.3f}'
)

# %% [markdown]
# ### D. Plots

# %% [markdown]
# Mean bunch currents vs acquisitions

# %%
fig, axes = measurement.plot_currents_vs_acquisition()

# %% [markdown]
# Mean orbit differences per acquisition (mean and std calculated over turns)

# %%
fig, ax = measurement.plot_acquisition_means(bump=0.0)

# %%
fig, ax = measurement.plot_acquisition_means(bump=-1.0, acquisitions=range(1,5))

# %% [markdown]
# Mean orbit differences per bump measurement (mean and std calculated across acquisitions and turns)

# %%
fig, axes = measurement.plot_mean_orbits()

# %%
fig, axes = measurement.plot_mean_orbits(ref_bump=0.0)

# %%
fig, axes = measurement.plot_mean_orbits(bumps=[-1.0, 0.0, 1.0], ref_bump=0.0)

# %% [markdown]
# ### Fit results

# %% [markdown]
# Real and model orbits

# %%
fig, axes = measurement.plot_ivu_projection(bump=-1.0, ref_bump=0.0, model='global')

# %% [markdown]
# Individual kicks $\theta_i$ versus bump value $y_0$

# %%
fig, ax = measurement.plot_theta_fit()

# %% [markdown]
# ### Compact results summary

# %%
import pandas as pd

# %%
summary = measurement.get_analysis_summary(
    plane='y',
)

summary_table = pd.DataFrame(
    [summary]
)

formatted_summary = summary_table.style.format({
    'gap [mm]': '{:.3f}',
    'slope [urad/(nC mm)]': '{:.6f}',
    'slope error [urad/(nC mm)]': '{:.6f}',
    'slope formal error [urad/(nC mm)]': '{:.6f}',
    'kperp [V/(pC m)]': '{:.2f}',
    'kperp error [V/(pC m)]': '{:.2f}',
    'kperp formal error [V/(pC m)]': '{:.2f}',
    'relative error [%]': '{:.1f}',
    'error inflation factor': '{:.2f}',
    'chi2': '{:.2f}',
    'reduced chi2': '{:.2f}',
    'relative-kick reduced chi2': '{:.2f}',
    'kick-constraint residual [urad/nC]': '{:.2e}',
})

formatted_summary


# %%
summary = measurement.get_analysis_summary()

print(
    f'{summary["ivu_name"]}, '
    f'gap = {summary["gap [mm]"]:.3f} mm'
)

print(
    f'k_perp = '
    f'{summary["kperp [V/(pC m)]"]:.2f} +/- '
    f'{summary["kperp error [V/(pC m)]"]:.2f} '
    f'V/(pC m)'
)

print(
    f'Reduced chi2 = '
    f'{summary["reduced chi2"]:.2f}'
)


# %%
print(measurement)

# %% [markdown]
#  ## 2. Analysis initialization and data preparation
#
#
#
#  Load the selected measurement configurations, assign their vertical
#
#  bump values, and prepare the data for analysis.
#
#
#
#  Data preparation includes:
#
#
#
#  - calculation of bunch currents and charges
#
#  - inference of vert. bump values from SOFB reference and measured orbits
#
#  - joining odd/even BPM acquisition groups, when applicable
#
#  - creation of the configuration table

# %%
analysis = ImpedanceIVUAnalysis()


analysis.load_data(
    file_paths_26_10[3:4],
    multi_bump=True,
    append=True,
)

# analysis.load_data(
#     file_paths_26_10[5:],
#     multi_bump=True,
#     append=True,
# )

# analysis.load_data(
#     file_paths_12_10[:5],
#     multi_bump=False,
#     append=True,
# )

analysis.prepare_data();


# %%
analysis.data[0]['data'][0]


# %%
from mathphys.functions import load, save
data = load('ivu18_08_gap_16p000.pickle')


# %%
dtm = data['data']['bumps_data']
for i, dt in enumerate(dtm):
    slc = slice(i * 20, (i + 1) * 20)
    d = dt['meas_data']['data'][slc]
    dt['meas_data']['data'] = d


# %%
save(data, 'ivu18_08_gap_16p000_new.pickle')


# %%
dtm[0].keys()


# %%
dtm = data['data']['bumps_data'][0]['meas_data']['data']
for i, d in enumerate(dtm):
    print(i, d['timestamp'])


# %%
analysis.config_table.style.format()


# %% [markdown]
#  ### 2.1 Check infered bump values

# %%
sofb_orbs = analysis.bump_info['sofb_orbits']
sofb_bumps = analysis.bump_info['bump_orbits']
y0_values = analysis.bump_info['y0']

fig, ax = plt.subplots(1, 2, figsize=(14, 6))
ax[0].plot(sofb_orbs.T)
ax[0].set_title("SOFB y Orbit at the two BPMs around the bump")
ax[0].set_xlabel("Bump BPMs (0 and 1)")
ax[0].set_ylabel("SOFB y Orbit [µm]")
ax[0].grid(True)
ax[1].plot(sofb_bumps.T)
ax[1].set_title("After subtracting the reference orbit")
ax[1].set_xlabel("Bump BPMs (0 and 1)")
ax[1].set_ylabel("SOFB y Bump [µm]")
ax[1].grid(True)

print(f"Bump values: {', '.join(f'{y0:.3f}' for y0 in y0_values)} mm")


# %% [markdown]
#  ### 2.2 Check bunch currents during (and across) measurements

# %%
fig, axes = analysis.plot_currents_vs_acquisition(gap=4.3)


# %% [markdown]
#  ## 3. Bunch-to-bunch orbit differences
#
#
#
#  Calculate the vertical orbit difference between the two bunches:
#
#
#
#  \begin{equation}
#
#  \Delta y = y_1 - y_2
#
#  \end{equation}
#
#
#
#  For each configuration, the resulting array has shape:
#
#
#
#  \begin{equation}
#
#  (n_{\mathrm{acq}}, n_{\mathrm{BPM}}, n_{\mathrm{turns}})
#
#  \end{equation}

# %%
analysis.calculate_delta_orbit(
    plane="y",
)

analysis.calculate_delta_orbit_stats(
    plane="y",
);


# %% [markdown]
#  ### 3.1 Raw and charge-normalized orbit data
#
#
#
#  Access the full orbit arrays and their processed statistics. The
#
#  normalized quantities are divided by the mean bunch charge difference
#
#  of each configuration.

# %%
delta_y = analysis.get_delta_orbit(
    plane="y",
    normalized=False,
)

delta_y_norm = analysis.get_delta_orbit(
    plane="y",
    normalized=True,
)

stats_y = analysis.get_delta_orbit_stats(
    plane="y",
    normalized=False,
)

stats_y_norm = analysis.get_delta_orbit_stats(
    plane="y",
    normalized=True,
)


# %% [markdown]
#  Verify the dimensions of the raw, normalized, and processed results for
#
#  one measurement configuration.

# %%
config_to_check = 0

print(
    "Raw orbit shape: ",
    delta_y[config_to_check].shape,
)
print(
    "Normalized orbit shape:",
    delta_y_norm[config_to_check].shape,
)
print(
    "Normalized mean shape: ",
    stats_y_norm["mean"][config_to_check].shape,
)
print(
    "Normalized SEM shape: ",
    stats_y_norm["sem"][config_to_check].shape,
)
print(
    "Number of samples: ",
    stats_y["n_samples"][config_to_check],
)


# %% [markdown]
#  ## 4. Orbit-profile visualization

# %% [markdown]
#  ### 4.1 Acquisition repeatability
#
#
#
#  Compare the turn-averaged orbit-difference profiles obtained from the
#
#  individual acquisitions of one configuration.

# %%
fig, ax = analysis.plot_acquisition_means(
    gap=4.3,
    bump=1.0,
    acqs=np.asarray(range(7)),
    plane='y',
    error='sem',
)


# %% [markdown]
#  ### 4.2 Configuration mean profiles
#
#
#
#  Compare the mean orbit-difference profiles obtained for the different
#
#  vertical orbit bumps.

# %%
%matplotlib inline


# %%
fig, ax = analysis.plot_config_means(
    gap=4.3,
    plane='y',
    error='sem',
)


# %% [markdown]
#  ### 4.3 Reference-subtracted orbit shifts
#
#
#
#  Compare selected configurations relative to the zero-bump
#
#  configuration. Charge normalization accounts for differences in the
#
#  measured bunch charge imbalance.

# %%
# %matplotlib inline


# %%
fig, ax = analysis.plot_config_means(
    gap=4.3,
    ref_bump=0.0,
    plane='y',
    normalized=True,
    error='sem',
)
# fig.set_size_inches(12, 5)


# %%
fig, ax = analysis.plot_config_means(
    gap=4.3,
    bumps=[-1.0, 0.0, 1.0],
    ref_bump=0.0,
    plane='y',
    normalized=True,
    error='sem',
)


# %% [markdown]
#  ## 5. IVU orbit response
#
#
#
#  Calculate the IVU orbit response column using the accelerator model.
#
#  The full response contains the horizontal response followed by the
#
#  vertical response.
#
#
#
#  The selected vertical response is then adapted to the global BPM
#
#  indices used by each measurement configuration.

# %%
# Choose IVU under study
id_name = "IVU18_SI08"

# Calculate and set the IVU response column for the specified IVU
resp_mat, resp_info = analysis.calc_ivu_respmat(
    delta_vkick=5e-6,
    id_name=id_name,
)
M_ivu_y = analysis.set_ivu_respmat(plane="y")


# %% [markdown]
#  Checking dimensions.

# %%
print(analysis.resp_mat.shape)
print(analysis.M_ivu['y'][1].shape)


# %% [markdown]
#  ## 6. Relative kick estimation
#
#  For a fixed IVU gap, let
#
#
#  \begin{equation}
#
#  \mathbf y_i =
#
#  \frac{\langle\Delta\mathbf y_i\rangle}{\Delta q_i}
#
#  \end{equation}
#
#
#  be the charge-normalized mean orbit difference corresponding to bump configuration $i$.
#
#  The orbit is modeled as
#
#
#  \begin{equation}
#
#  \mathbf y_i
#
#  =
#
#  M_{\mathrm{IVU}}\theta_i
#
#  +
#
#  \mathbf b
#
#  +
#
#  \boldsymbol\varepsilon_i,
#
#  \end{equation}
#
#
#  where:
#
#  - $M_{\mathrm{IVU}}$ is the modeled IVU orbit response;
#
#  - $\theta_i$ is the charge-normalized kick for configuration $i$;
#
#  - $\mathbf b$ is a BPM-resolved background common to all bumps at the
#
#    selected gap;
#
#  - $\boldsymbol\varepsilon_i$ contains the remaining orbit discrepancies.
#
#
#  All bump configurations at the same gap are fitted simultaneously. Since a constant contribution parallel to $M_{\mathrm{IVU}}$ cannot be uniquely assigned to either the kicks or the background, the identification condition
#
#
#  \begin{equation}
#
#  \sum_i \theta_i = 0
#
#  \end{equation}
#
#
#  is imposed exactly using a Lagrange multiplier.
#
#
#  The resulting $\theta_i$ values are therefore relative kicks, centered at zero across the bump scan. Their formal covariance is obtained from the constrained weighted least-squares problem.
#
#
#  For each bump, the residual is
#
#  \begin{equation}
#
#  \mathbf r_i
#
#  =
#
#  \mathbf y_i
#
#  -
#
#  M_{\mathrm{IVU}}\hat{\theta}_i
#
#  -
#
#  \hat{\mathbf b}.
#
#  \end{equation}
#
#
#  The individual residual contribution
#
#
#  \begin{equation}
#
#  \chi_i^2
#
#  =
#
#  \mathbf r_i^\mathsf{T}W_i\mathbf r_i
#
#  \end{equation}
#
#
#  is used to inflate the corresponding kick uncertainty when the orbit disagreement is larger than expected from the BPM uncertainties.

# %%
# Get all available gaps for analysis
gaps = np.sort(
    analysis.config_table['gap'].unique()
)

gaps


# %% [markdown]
#  Fit the relative kicks for each measured gap.

# %%
for gap in gaps:
    analysis.fit_relative_kicks(
        gap=gap,
        plane='y',
        error='sem',
    )


# %% [markdown]
#  Inspecting relative-kick result for one selected gap.
#
#
#
#  'theta_err_formal' contains only the propagated BPM uncertainty, while 'theta_err' also includes the individual residual-based inflation.

# %%
# %%

# %%
gap_to_check = gaps[0]

theta_fit = analysis.theta_fits['y'][float(gap_to_check)]

print(f'Gap: {theta_fit["gap"]:.3f} mm')
print('Measured bumps [mm]:')
print(theta_fit['y0'])

print('\nRelative kicks [urad/nC]:')
print(theta_fit['theta'])

print('\nFormal kick uncertainties [urad/nC]:')
print(theta_fit['theta_err_formal'])

print('\nResidual-inflated kick uncertainties [urad/nC]:')
print(theta_fit['theta_err'])

print('\nReduced chi2 by bump:')
print(theta_fit['reduced_chi2_by_bump'])

print('\nSum of relative kicks:')
print(np.sum(theta_fit['theta']))


# %% [markdown]
#  ## 7. Direct transverse kick-factor fit
#
#
#
#  The final kick factor is obtained from a direct fit of the charge-normalized orbit data. Instead of first estimating independent kicks, this model imposes their expected linear dependence on the measured bump:
#
#
#  \begin{equation}
#
#  \theta_i = a y_0^i.
#
#  \end{equation}
#
#
#  The complete orbit model is therefore
#
#
#  \begin{equation}
#
#  \mathbf y_i
#
#  =
#
#  M_{\mathrm{IVU}}\,a\,y_0^i
#
#  +
#
#  \mathbf b
#
#  +
#
#  \boldsymbol\varepsilon_i.
#
#  \end{equation}
#
#
#  The slope $a$ and BPM-resolved background $\mathbf b$ are estimated simultaneously from all bumps at the selected gap.
#
#
#  The formal slope uncertainty is obtained from the full parameter covariance matrix:
#
#
#  \begin{equation}
#
#  \sigma_{a,\mathrm{formal}}
#
#  =
#
#  \sqrt{\left(C_p\right)_{aa}}.
#
#  \end{equation}
#
#
#  A conservative global residual-based correction is then applied:
#
#
#  \begin{equation}
#
#  \sigma_a
#
#  =
#
#  \sigma_{a,\mathrm{formal}}
#
#  \sqrt{\max\left(1,\chi_{\mathrm{red}}^2\right)}.
#
#  \end{equation}
#
#
#  Finally,
#
#
#  \begin{equation}
#
#  k_\perp
#
#  =
#
#  10^{-6}V_{\mathrm{beam}}a.
#
#  \end{equation}
#
#
#  The direct orbit fit is used as the primary kick-factor result. The relative kicks remain useful as an independent diagnostic of linearity and of the quality of the individual bump configurations.

# %% [markdown]
#  Fit the kick factor independently for every gap.

# %%
for gap in gaps:
    analysis.fit_kperp(
        gap=gap,
        plane='y',
        error='sem',
    )


# %% [markdown]
#  ## 7.1 Kick-factor results table
#
#
#
#  The table reports:
#
#
#
#  - the fitted kick factor;
#
#  - its residual-inflated uncertainty;
#
#  - its formal propagated uncertainty;
#
#  - the fitted slope and corresponding uncertainties;
#
#  - the global chi-square and uncertainty inflation factor.

# %%
results = analysis.get_kperp_results_table(
    plane='y',
)

formatted_results = results.style.format({
    'gap [mm]': '{:.3f}',
    'kperp [V/(pC m)]': '{:.2f}',
    'kperp error [V/(pC m)]': '{:.2f}',
    'kperp formal error [V/(pC m)]': '{:.2f}',
    'relative error [%]': '{:.1f}',
    'slope [urad/(nC mm)]': '{:.5f}',
    'slope error [urad/(nC mm)]': '{:.5f}',
    'slope formal error [urad/(nC mm)]': '{:.5f}',
    'error inflation factor': '{:.2f}',
    'chi2': '{:.2f}',
    'reduced chi2': '{:.2f}',
    'dof': '{:.0f}',
    'n_bumps': '{:.0f}',
    'n_bpms': '{:.0f}',
})

formatted_results


# %% [markdown]
#  ## 8. Fit visualization

# %% [markdown]
#  ### 8.1 Relative kicks versus measured bump
#
#  The points are the relative kicks obtained without imposing linearity with the bump. Their vertical error bars contain:
#
#
#  1. the BPM-uncertainty propagation from the joint constrained fit;
#
#  2. the individual residual-based inflation.
#
#
#  The solid line is not fitted to these displayed points. The line comes from the direct orbit fit of Section 7 and is represented using the same mean-zero convention as the relative kicks:
#
#
#  \begin{equation}
#
#  \theta_{\mathrm{model}}(y_0)
#
#  =
#
#  a\left(y_0-\overline{y_0}\right).
#
#  \end{equation}
#
#
#  The shaded region represents the uncertainty propagated from the directly fitted slope $a$.

# %%
for gap in gaps:
    fig, ax = analysis.plot_theta_fit(
        gap=gap,
        plane='y',
    )

    fig.tight_layout()


# %%
import numpy as np

gap = 4.3

theta_fit = analysis.fit_relative_kicks(
    gap=gap,
    plane='y',
    error='sem',
)
analysis.fit_kperp(
    gap=gap,
    plane='y',
    error='sem',
)

y0 = np.asarray(theta_fit['y0'])
theta = np.asarray(theta_fit['theta'])
theta_err = np.asarray(theta_fit['theta_err'])

# Only the linear term theta = slope * y0.
coef = np.polynomial.polynomial.polyfit(
    y0,
    theta,
    deg=[1],
    w=1.0 / theta_err,
)

slope = coef[1]

theta_model = slope * y0
residual = theta - theta_model

chi2 = np.sum((residual / theta_err) ** 2)
dof = len(theta) - 1
reduced_chi2 = chi2 / dof
inflation = np.sqrt(max(1.0, reduced_chi2))

# Formal slope uncertainty for a line forced through zero.
slope_err_formal = 1.0 / np.sqrt(
    np.sum((y0 / theta_err) ** 2)
)

slope_err = slope_err_formal * inflation

kperp = 1e-6 * analysis.beam_voltage * slope
kperp_err = 1e-6 * analysis.beam_voltage * slope_err

print(
    f'k_perp = {kperp:.6g} +/- '
    f'{kperp_err:.6g} V/(pC m)'
)
print(f'reduced chi2 = {reduced_chi2:.6g}')


# %% [markdown]
#  ### 8.2 Individual-theta orbit projection
#
#
#
#  Compare the reference-subtracted measured orbit with the model obtained
#
#  from the independently projected kick angles of the selected and
#
#  reference configurations.

# %%
gap = 4.3
plot_bump = 1.0  # [mm]
ref_bump = -1.0  # [mm]

fig, ax = analysis.plot_ivu_projection(
    gap=gap,
    bump=plot_bump,
    ref_bump=ref_bump,
    plane="y",
    normalized=True,
    model="individual",
)


# %% [markdown]
#  ### 8.3 Global kick-factor orbit projection
#
#
#
#  Compare the reference-subtracted measured orbit with the prediction
#
#  obtained from the common kick-factor fit at the selected gap.

# %%
fig, ax = analysis.plot_ivu_projection(
    gap=gap,
    bump=plot_bump,
    ref_bump=ref_bump,
    plane="y",
    normalized=True,
    model="global",
)


# %% [markdown]
#  ### 8.4 Kick factor versus IVU gap
#
#
#
#  Display all kick-factor fits currently stored in the analysis object.

# %%
fig, ax = analysis.plot_kperp_vs_gap(
    plane="y",
)


# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


# %%
k_perps = np.asarray(results['kperp [V/(pC m)]'])
gaps = np.asarray(results['gap [mm]'])

def model_func(x, offset, a):
    return offset + a / (x**3)

initial_guess = [5000, 1.0]  # [offset, a]
popt, pcov = curve_fit(model_func, gaps, k_perps, p0=initial_guess)

# Extract optimized parameters
fitted_offset, fitted_a = popt
print(f"Fitted Offset: {fitted_offset:.4f}")
print(f"Fitted 'a' coefficient: {fitted_a:.4f}")

# 4. Generate points for a smooth fit line
x_fit = np.linspace(min(gaps), max(gaps), 100)
y_fit = model_func(x_fit, fitted_offset, fitted_a)

# 5. Plot the data points and the fit
plt.figure(figsize=(8, 5))
plt.scatter(gaps, k_perps, color='red', label='Data (k_perps)', zorder=3)
plt.plot(x_fit, y_fit, color='blue', label=f'Fit: $y = {fitted_offset:.2f} + \\frac{{{fitted_a:.2f}}}{{x^3}}$', linewidth=2)

plt.xlabel('x')
plt.ylabel('k_perps')
plt.title('Curve Fit: offset + a/x³')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()


# %%
formatted_results


# %%
