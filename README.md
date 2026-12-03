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

## O05 pool-window rotation separation and liquid receipt

The inert O05 work card in `data/cuvette-orientation-inputs/工卡.md` adds a multi-record orientation adjudication that the single-image **Original azimuth orientation and modulation** operation cannot make alone. For each batch (`c14`, `c26`) it reads the byte-original zero record (`*-fixed`) and the two independently shot retaining-ring scans (`*-rot31`, `*-rot68`, with their own distinct true window masks). Every piece uses its real `s-532` state with its own dark stack, empty-cell frame, incident monitor and support mask.

For the calibrated inner polar window (31–47°) and outer window (67–89°), each polar column is fit on its evidenced instrument azimuth labels with `P(φ)=a+b·cos 2φ+c·sin 2φ` (≥18 azimuth points, full-rank three-term design, positive `a`), giving `C=(b+i c)/a`. Common qualified columns between the zero and rotated originals (≥8) are averaged, then the complex coefficients are decomposed with the per-piece encoder angle `α = physical_coupon_rotation_deg`:

`C(α) = F + M·exp(i·2α)`

`F` is the instrument measurement-window second-order term that stays in instrument coordinates; `M` is the pool-liquid zero-position material term, with strength `|M|` and half-circle axis `arg(M)/2`. The inner window is accepted as the spherical reference only for `|M| ≤ 0.08`; the outer window is accepted for the directional demonstration only for `|M| ≥ 0.18` with a resolved axis. Ring masks are never borrowed across `rot31`/`rot68`; a band a ring did not photograph or an under-fit window is reported pending supplement. The two batches share byte-identical fixed arrays but their independent rotated scans give crossed conclusions (c14: weak inner `|M|≈0.022`, strong outer `|M|≈0.269` axis ≈ −76.4°; c26: strong inner `|M|≈0.272` axis ≈ −57.9°, weak outer `|M|≈0.022`).

The same work-card folder holds `接液秤原码.csv` (UTF-8 BOM). Each receipt row uses its own zero and 10 mg standard: `mass = 10·(mass_ADU−zero_ADU)/(reference_10mg_ADU−zero_ADU)`; the receipt rate is the mass difference over its two real clocks. A complete receipt at ≥1.00 mg/s confirms the receiving gate (the c14 `m4` receipts give ≈1.516 mg/s; `m7` ≈0.591 mg/s is returned as insufficient; `m10` is pending its missing stop reading; c26 has no matching scale code and stays pending).

Run the whole adjudication and write the Save-finding document with:

```
python scripts/o05_workcard.py \
  --inputs-dir data/cuvette-orientation-inputs \
  --output o05-save-finding.json \
  --persist-data-dir data
```

`--select rot68|rot31|outer|inner|<visit>` overrides the default one-ring choice (evidence-complete primary orientation: `c14-rot68` outer directional demo; the `c14-rot31` inner spherical reference is recorded as the other window). The running workbench exposes the same protocol at `GET /api/o05/workcard`, `POST /api/o05/evaluate`, `POST /api/o05/save`, `GET /api/o05/findings[/<id>]`, and the **O05** panel in the browser. The existing single-piece direction map (`anisotropy`) and ordinary independent return scan (`azimuth-return`) are unchanged and continue to work.

## Native record and offline exchange

Open one of the built-in records, or import a native ZIP containing `observation.json` and a single NumPy array for each declared channel and mask. The catalog exposes the record schema, its actual channel inventory, original bytes, and camera point readings. The 16-bit camera ZIP stores original PNGs, mask PNGs, the source manifest, and array declarations sufficient for byte-identical native reconstruction. Independent mounts can additionally record a surveyed angular position for each camera cell. The ordinary pupil calculations use a coaxial circular selection about the nominal center.

Save a finding to retain the exact input hashes, recipe, measured numerical layers, and support bits. The evidence archive includes those original sources and can open in a fresh volume. Reproduce validates the receipt and physically backed numerical layers. A native source point or cutout always keeps actual detector support. The browser can export numeric values and flag reasons.

The teaching model uses monochromatic spherical scattering and radiometric closure. Optical families outside the measured wavelengths or angles require independent evidence. For background on absolute angular imaging and finite collection aperture effects, see [absolute imaging nephelometry](https://amt.copernicus.org/articles/16/3653/2023/index.html) and [finite aperture scattering](https://pmc.ncbi.nlm.nih.gov/articles/PMC4553878/).
