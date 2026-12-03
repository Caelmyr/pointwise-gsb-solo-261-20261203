# BeadRadiance

BeadRadiance is an offline optical workbench for an inert, transparent microsphere cuvette. Its native images record differential scattering across calibrated polar and azimuth angles. Separate camera records provide dark, flat, incident light, empty-cell, direct-light, assembled pupil, and shutter-isolated source measurements. The workbench keeps the original numerical samples, their support flags, and their source clocks with each finding.

All included samples are procedurally generated inert optics teaching records. They model camera counts and independent observations using distinct seeded draws. They represent a fictional teaching instrument. The controls accept recordings in the documented native layout.

## Run

Use `docker compose up --build -d --wait` and open `http://127.0.0.1:20664/`. The HTTP service binds to the loopback interface and stores native acquisitions and saved findings in the named volume `beadradiance-264-data`. Set `BEADRADIANCE_HOST_PORT` and `BEADRADIANCE_VOLUME` for an independent copy. The optional offline wheel bundle unpacks its wheel files into `.wheelhouse`.

## Ordinary measurements

1. **Native angular detector and masks** opens original 16-bit counts, per-pixel support, acquisition clocks, and physical detector coordinates.
2. **Measured detector and dark references** reads bias, flat-field responsivity, actual contributing dark records, and estimated repeat noise.
3. **Physical angular calibration and solid angle** fits surveyed marks and tests independently held marks. Each detector cell uses its own physical solid angle.
4. **Absolute differential scattering image** subtracts the paired independent empty cell and normalizes by measured incident light. Images retain signed differences and unsupported measurements.
5. **Same-wavelength s/p scattering contrast** compares the two measured linear input states on common physical support.
6. **Lorenz–Mie bead size and index fit** compares observed angular profiles to the physical spherical particle solution. It returns diameter, index, population, and separate measurements held outside the fit.
7. **Absolute nonnegative bead mixture** estimates populations within the chosen size classes and shows measured residuals.
8. **Independent ballistic and accepted pupil power** compares the original coaxial blank, assembled reference, and isolated ballistic record within the chosen radius.
9. **Independent ballistic extinction closure** compares conditional angular-model optical depth to a separately observed attenuation measurement.
10. **Independent angular power return** pairs calibrated angles on separate images of the same specimen and reports measured differences and uncertainty.

Additional normal measurements show path-length linearity, diffuse broadening, azimuth harmonics, absorption, lognormal size distributions, finite angle bins, missing-angle bounds, influence of calibration stations, dark transfer, and uncertainty on the independently witnessed pupil. An image label and the receipt name the exact condition used by each method.

## Native record and offline exchange

Open one of the built-in records, or import a native ZIP containing `observation.json` and a single NumPy array for each declared channel and mask. The catalog exposes the record schema, its actual channel inventory, original bytes, and camera point readings. The 16-bit camera ZIP stores original PNGs, mask PNGs, the source manifest, and array declarations sufficient for byte-identical native reconstruction. Independent mounts can additionally record a surveyed angular position for each camera cell. The ordinary pupil calculations use a coaxial circular selection about the nominal center.

Save a finding to retain the exact input hashes, recipe, measured numerical layers, and support bits. The evidence archive includes those original sources and can open in a fresh volume. Reproduce validates the receipt and physically backed numerical layers. A native source point or cutout always keeps actual detector support. The browser can export numeric values and flag reasons.

The teaching model uses monochromatic spherical scattering and radiometric closure. Optical families outside the measured wavelengths or angles require independent evidence. For background on absolute angular imaging and finite collection aperture effects, see [absolute imaging nephelometry](https://amt.copernicus.org/articles/16/3653/2023/index.html) and [finite aperture scattering](https://pmc.ncbi.nlm.nih.gov/articles/PMC4553878/).
