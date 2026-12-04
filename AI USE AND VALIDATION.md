# AI Use and Validation

## AI tools used

- ChatGPT
- OpenAI Codex

The user confirmed that ChatGPT and Codex helped write or revise both supplied Python scripts, and that no validation checks had been run before this review. ChatGPT was also used to review the assignment and attached files; Codex reviewed the source and phantom, performed the checks recorded below, and prepared this README and validation record. 

## What the model is intended to represent

The assignment requires an idealized spin-echo model with proton-density map \(\rho(x,y)\), longitudinal relaxation map \(T_1(x,y)\), transverse relaxation map \(T_2(x,y)\), static-field offset \(\Delta B_0(x,y)\), repetition time \(TR\), echo time \(TE\), and explicit readout timing. Times must be converted consistently to seconds.

For ideal 90° excitation and 180° refocusing pulses, the required spin-echo signal is

\[
M_{SE}(x,y;TR,TE)=\rho(x,y)
\left(1-e^{-TR/T_1(x,y)}\right)e^{-TE/T_2(x,y)}.
\]

The ideal Cartesian encoding and timing-aware spin-echo readout are

\[
S(k_x,k_y)=\int M_{SE}(x,y)e^{-i2\pi(k_xx+k_yy)}\,dx\,dy,
\]

\[
S(k_{x,m},k_{y,n})=\int M_{SE}(x,y)e^{-i2\pi(k_{x,m}x+k_{y,n}y)}
e^{-i2\pi\Delta f(x,y)(t_{mn}-TE)}\,dx\,dy,
\qquad \Delta f=\frac{\gamma}{2\pi}\Delta B_0.
\]

At the echo center, \(t_{mn}=TE\), so static B₀ phase is refocused. The required receiver-noise model adds independent complex Gaussian noise to each k-space sample, with real and imaginary components independently distributed as \(\mathcal{N}(0,\sigma^2)\). The reconstructed complex image is formed with an inverse Fourier transform; its noise scaling depends on the stated FFT normalization.

## What the supplied scripts currently implement

- `mri_brainweb_contrast.py` maps discrete phantom labels to illustrative \(\rho\), \(T_1\), and \(T_2\) values and calculates the ideal spin-echo magnitude factor in the equation above. It does not model \(\Delta B_0\), readout timing, k-space, noise, or reconstruction.
- `mri_single_voxel_forward_model.py` uses a spoiled-GRE steady-state signal with \(T_2^*\), then forms complex Cartesian k-space and applies a unitary inverse FFT. It includes optional B₀ offsets, receiver noise, and motion. Its B₀ phase model uses `TE + time_from_te` rather than the required residual time `t - TE`.

These are implementation descriptions from the code, not claims that the assignment requirements have been met.

## Validation performed for this record

Date: 2026-12-03.

| Check | Expected result | Observed result | Status and interpretation |
|---|---|---|---|
| Python syntax parse of both supplied scripts | Both files parse successfully | Both parsed successfully with Python's AST parser | Pass; this does not show that the programs run or meet the physics requirements. |
| BrainWeb spin-echo signal TE dependence | At fixed TR, the signal ratio is \(e^{-(TE_2-TE_1)/T_2}\) | The extracted signal function matched the ratio at a representative positive \(T_1,T_2,TR,TE\) | Pass for this equation-level check. |
| BrainWeb spin-echo signal TR direction | At fixed TE, increasing TR increases signal toward the long-TR limit | Signal increased when TR was raised in the representative check | Pass for this equation-level check. |
| Single-region centered-pixel k-space, with B₀ set to zero | Magnitude is constant across Cartesian k-space | The extracted encoding function produced constant magnitude | Pass for this encoding check only. |
| Single-region shifted-pixel k-space, with B₀ set to zero | Magnitude remains constant and phase has the predicted spatial-shift ramp | The extracted encoding function matched the predicted phase ramp | Pass for this encoding check only. |
| Single-region B₀ phase at the echo center | At \(t=TE\), residual static-field phase is zero | With the code's current timing, the center sample contains the factor \(e^{-i2\pi\Delta f TE}\) | Fail; the implementation does not satisfy the required spin-echo refocusing model. |
| Full interactive launch, phantom loading, noise statistics, Parseval/FFT scaling, inverse consistency, all required contrast scans, and all four B₀ experiments | Successful execution and reported expected-versus-observed results | Not run in this environment. Matplotlib and NiBabel were unavailable, so the interactive programs and MINC loading could not be exercised here. | Not validated. |

The equation checks extracted individual functions from the supplied files; they did not execute either complete GUI program. No independent reference implementation or reconstruction-consistency study has been completed.

## AI-generated results that failed a validation check

The B₀ echo-center check performed for this record failed: the single-region script retains a phase proportional to \(\Delta f\,TE\) at its nominal echo center. This contradicts the assignment's spin-echo readout equation. It must be corrected and the four B₀ cases rerun before those results can be trusted. The scripts were AI-assisted; this failed check was found during the present review, and no earlier validation run was reported.

## Trustworthiness and remaining validation

The current implementation is **not yet validated as a complete MRI simulator**. The two passing equation checks cover only the BrainWeb signal expression and ideal Cartesian point encoding. Before interpreting final images, the project still needs to:

1. Implement one consistent spin-echo simulator using \(T_2\), a timing-aware readout phase relative to TE, and explicit \(\rho,T_1,T_2,\Delta B_0,TR,TE\), and readout-time inputs.
2. Generate and report the short-TR/short-TE, long-TR/long-TE, and long-TR/short-TE images with exact timing values.
3. Run all four required B₀ conditions on the same object and show field, frequency, reconstructed magnitude, and phase maps.
4. State noise \(\sigma\) relative to peak k-space signal and verify complex-image noise scaling and the Rayleigh background mean.
5. Complete the remaining Section 7 checks: inverse consistency, Parseval relation, uniform-object k-space, spin-echo TE/TR behavior, zero-field equivalence, constant-offset refocusing, linear-field phase ramp, and line-by-line timing distortion.
6. Compare at least one result with an independent analytical, hand-calculated, library, or separately written reference; perform a noiseless reconstruction-consistency check; and record observed outcomes in the assignment's validation table.
7. Add any available detail about which AI tool contributed which code sections, equations, or debugging changes.

Only after these checks pass, or any failures are explained and fixed, should the group describe the final implementation as trustworthy.
