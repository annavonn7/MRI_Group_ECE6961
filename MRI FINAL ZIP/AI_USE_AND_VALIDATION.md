# AI Use and Validation

## Scope

The user requested an AI-use and validation record for the supplied assignment and MRI programs. The assignment's general validation framework is applied here to the programs' implemented models. The single-voxel program is validated as the spoiled-GRE forward model it contains; the BrainWeb program is validated as its simplified spin-echo contrast visualization. This record does not treat a particular sequence type as a prerequisite for the general code-validation checks.

The assignment asks groups to document the AI tool, its contribution, the governing equations, validation tests, any AI-generated result that initially failed validation, and why the final implementation is trustworthy. Assignment directions are distinct from the user's request; the assignment's general validation checks are in Sections 5.1-5.3 and its summary table in Section 10.

## AI-use disclosure

- **AI tool:** OpenAI Codex (GPT-6).
- **AI contribution:** Reviewed the supplied assignment and programs, planned and ran numerical validations, and drafted this record. No source-code changes were made.
- **Human responsibility:** The assignment places responsibility for scientific claims and submitted code on the student group. Review the calculations and adapt this disclosure if AI contributed to the code earlier in its development.

## Models and equations

### Single-voxel program

The main script implements a spoiled gradient-echo signal for one finite circular object. With \(E_1=e^{-TR/T_1}\) and flip angle \(\alpha=2\pi\gamma B_1t_p\), its signal at echo time is

\[
S_{TE}=\rho\frac{(1-E_1)\sin\alpha}{1-E_1\cos\alpha}e^{-TE/T_2^*}.
\]

The object is sampled on an image grid. Spatial encoding uses Fourier phase factors \(e^{-i2\pi(k_xx+k_yy)}\); the code applies a factor of \(1/N\). Its off-resonance phase evolves as \(e^{-i2\pi\Delta f(TE+t)}\) during readout. It optionally changes the object halfway through acquisition, adds complex receiver noise, and reconstructs with a centered 2-D inverse FFT using `norm="ortho"`.

The complex noise added to each sample is \(\eta=\sigma(a+ib)/\sqrt{2}\), with independent standard normal \(a,b\), so the expected real and imaginary variances are each \(\sigma^2/2\) and the complex RMS magnitude is \(\sigma\).

### BrainWeb contrast program

The second program uses the simplified ideal spin-echo signal

\[
S=\rho(1-e^{-TR/T_1})e^{-TE/T_2}.
\]

It assigns illustrative baseline \(\rho,T_1,T_2\) values to labels in the supplied discrete phantom. Its gadolinium control applies \(1/T_1'=1/T_1+4.5C\) and \(1/T_2'=1/T_2+5.0C\), with concentration \(C\) in mM. This is an educational contrast illustration, not a quantitative tissue or pharmacokinetic model.

## Execution environment

Used the bundled Python 3.14 runtime at `.python\\python.exe` with NumPy, Matplotlib, and NiBabel. The supplied MINC phantom loaded as a 181 x 217 x 181 uint8 array with labels 0-9. The BrainWeb script used slice 90, resampled to 128 x 128. Both scripts ran under Matplotlib's noninteractive Agg backend. Both figures rendered; calls to `plt.show()` emitted the expected warning that Agg is noninteractive. A live GUI session was unavailable, so validation used programmatic controls and numerical checks rather than mouse interaction.

## General validation results

These checks correspond to the assignment's single-feature, independent-reference, and reconstruction-consistency framework (Sections 5.1-5.3) and its zero-input, scaling, single-feature, noise-statistics, independent-reference, and reconstruction rows (Section 10).

| Test | Expected result | Observed result | Status |
|---|---|---|---|
| Single feature: point object | A single point gives constant k-space magnitude | Peak-to-peak magnitude range across all samples was 6.94e-18 | Pass |
| Single feature: shifted point | Moving a point by one x pixel adds the analytically predicted k-space phase ramp | Maximum complex error versus the direct phase-ramp prediction was 2.36e-15 | Pass |
| Predicted location | Inverse reconstruction peaks at the known point location | Reconstructed peak at array index (20, 37), matching the input | Pass |
| Independent reference | Selected encoder samples agree with a direct Fourier sum | Four k-space samples agreed within 1e-12 absolute/relative tolerance | Pass |
| Uniform object | A spatially constant object concentrates at the k-space origin | Maximum at center index (32, 32); only one sample exceeded 1e-10 | Pass |
| Zero input | Zero object produces zero ideal measurements | All encoded samples exactly zero | Pass |
| Scaling | Doubling object amplitude doubles ideal encoded data | Arrays agreed with twice the original to 1e-12 absolute tolerance | Pass |
| Reconstruction consistency | Forward/inverse FFT pair recovers the acquired data | Centered unitary FFT round-trip agreed to 1e-12 tolerance | Pass |
| Parseval relation | Unitary FFT preserves squared magnitude sum | Relative energy error was 0.00 at reported precision | Pass |
| Noise statistics | Real/imaginary variance and complex RMS match the stated model | From 80 independent seeds at \(\sigma=0.2\): real variance 0.01996, imaginary variance 0.01999, complex RMS 0.19986; expected 0.02000, 0.02000, 0.20000 | Pass |
| BrainWeb signal equation | Implemented value agrees with direct analytical calculation | Agreement within floating-point tolerance | Pass |
| BrainWeb TR/TE behavior | For fixed positive T1/T2, signal rises with TR and falls with TE | Both checks passed | Pass |
| BrainWeb tissue maps | Density is nonnegative and T1/T2 are positive; unknown labels are rejected | Constraints passed; label 255 raised `ValueError` | Pass |
| BrainWeb Gd behavior | Positive Gd concentration shortens effective T1 and T2 | Both relaxation times decreased | Pass |
| BrainWeb control endpoints | Dose, TR, and TE endpoint changes execute without exception | Low and high values were applied programmatically | Pass |
| Render inspection | Panels and labels are visible | Single-voxel layout is legible; BrainWeb's long rightmost plot title is clipped at the right edge | BrainWeb layout issue |

The four-sample independent reference was calculated directly from the Fourier sum, not by reusing the encoder's matrix multiplication. The repeated-noise experiment exercised the program's actual `make_kspace` implementation with distinct seeds; the confidence tolerance was set to 8% for each component variance and 5% for complex RMS, and all observed values were within tolerance.

## Initial validation harness correction

An early draft of the ad hoc checks failed two assertions because the test expectations were wrong: Parseval's expected energy multiplied by the GRE signal even though the test object already had unit amplitude, and the test incorrectly required the calculated RF flip angle to be less than \(\pi\). Correcting those harness assumptions produced the passing results above. No model output failed a corrected check.

## Trustworthiness and limits

The validation uses analytical values, a direct Fourier-sum reference, known point-object behavior, and independent noise realizations. It therefore checks more than whether the displayed images look plausible. The results support the tested signal equations, Fourier encoding/reconstruction behavior, linearity, and complex-noise variance behavior. They do not establish clinical accuracy or scanner-specific fidelity. The BrainWeb tissue properties and contrast agent relaxivities are illustrative. The BrainWeb plot-title clipping is a visible presentation defect. Mouse-driven interaction was not tested because this run used a noninteractive backend.
