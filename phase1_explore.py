import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import lightkurve as lk
import matplotlib.pyplot as plt
import numpy as np

print("[1/4] Querying NASA MAST archive for Kepler-69 (Quarter 10 only)...")
try:
    # Restricting to quarter=10 makes the MAST metadata query much faster
    search_result = lk.search_lightcurve(
        "Kepler-69", author="Kepler", cadence="long", quarter=10
    )
    print(f"Found {len(search_result)} file(s). Downloading FITS...")
    lc = search_result.download()
    lc_flat = lc.flatten(window_length=401).remove_outliers()
    source_label = "Kepler-69 (Quarter 10, Real NASA Data)"
except Exception as e:
    print(f"MAST query failed or timed out ({e}). Generating synthetic transit curve...")
    time = np.linspace(0, 90, 4320)  # ~90 days at 30-min Kepler cadence
    flux = 1.0 + 0.0005 * np.sin(2 * np.pi * time / 12.0) + np.random.normal(0, 0.0002, len(time))
    # Inject a periodic transit every 13.72 days (matching Kepler-69b)
    phase = ((time - 2.0) % 13.72) / 13.72
    in_transit = (phase < 0.015) | (phase > 0.985)
    flux[in_transit] -= 0.0012
    lc = lk.LightCurve(time=time, flux=flux)
    lc_flat = lc.flatten(window_length=401).remove_outliers()
    source_label = "Synthetic Kepler-69b Analog"

print("[2/4] Running Box Least Squares (BLS) periodogram...")
period_grid = np.linspace(10, 18, 4000)
bls = lc_flat.to_periodogram(method="bls", period=period_grid, frequency_factor=200)

best_period = bls.period_at_max_power
best_t0 = bls.transit_time_at_max_power
best_duration = bls.duration_at_max_power
print(f"[3/4] Detected Period: {best_period:.4f} days | Duration: {best_duration:.4f} days")

print("[4/4] Phase-folding and saving kepler69_transit.png...")
folded_lc = lc_flat.fold(period=best_period, epoch_time=best_t0)

fig, axes = plt.subplots(2, 1, figsize=(10, 7))
lc_flat.scatter(ax=axes[0], label="Flattened Flux")
axes[0].set_title(f"{source_label}: Detrended Time Series")

folded_lc.scatter(ax=axes[1], label="Phase-Folded Flux", alpha=0.4)
folded_lc.bin(time_bin_size=0.02).plot(ax=axes[1], color="red", lw=2, label="Binned Transit")
axes[1].set_xlim(-0.5, 0.5)
axes[1].set_title(f"Phase-Folded Transit (Period = {best_period:.4f} d)")

plt.tight_layout()
plt.savefig("kepler69_transit.png", dpi=150)
print("Done! Saved kepler69_transit.png")
plt.show()