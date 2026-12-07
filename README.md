# MRI Forward-Model Project

This project contains two educational MRI programs built around the supplied BrainWeb discrete-label phantom. The scripts illustrate relaxation-weighted signal formation, Cartesian k-space encoding, inverse-FFT image formation, and selected acquisition effects. They are still under development and do not yet meet all MRI requirements in the assignment; see [AI USE AND VALIDATION.md](AI%20USE%20AND%20VALIDATION.md) for the current audit and validation record.

## Files

Keep these three files in the same folder:

- `mri_single_voxel_forward_model.py` — interactive finite circular-region example. It calculates a spoiled gradient-echo signal, encodes complex k-space, optionally adds receiver noise and B₀ offsets, and displays an inverse-FFT magnitude image. Motion is enabled at startup.
- `mri_brainweb_contrast.py` — interactive 2D BrainWeb label-slice example. It assigns illustrative proton-density, T₁, and T₂ values to tissue labels and displays a simplified spin-echo contrast image.
- `phantom_1.0mm_normal_crisp.mnc` — 3D discrete tissue-label phantom. It contains labels, not measured or supplied proton-density, T₁, or T₂ maps; those values are defined illustratively in the BrainWeb script.

The BrainWeb script loads the phantom from the relative path in `BRAINWEB_MINC` near the top of the file. The default value expects the exact filename above in the script's working folder. It uses axial slice index 90 and resamples the displayed slice to 128 × 128 pixels.

## Requirements

Use Python 3 with NumPy and Matplotlib. The BrainWeb script also requires NiBabel to read the MINC file. No dependency versions are pinned in the supplied project.

Install the packages with:

```powershell
python -m pip install numpy matplotlib nibabel
```

## Run

Open a terminal in the folder containing the scripts and phantom, then run either program:

```powershell
python mri_single_voxel_forward_model.py
```

```powershell
python mri_brainweb_contrast.py
```

Both programs open interactive Matplotlib windows. Use the sliders and checkboxes to change the displayed parameters. Close the window to exit. The scripts do not currently save figures automatically.

## Run in Visual Studio Code

1. Put both `.py` files and `phantom_1.0mm_normal_crisp.mnc` in the same project folder.
2. In VS Code, choose **File → Open Folder…** and open that folder. Install Microsoft's **Python** extension if VS Code prompts you.
3. Select the Python interpreter for the project: open the Command Palette with **Ctrl+Shift+P**, choose **Python: Select Interpreter**, and select the environment where the packages below are installed.
4. Open **Terminal → New Terminal**. Confirm the terminal is in the project folder, then install the packages into the selected environment:

   ```powershell
   python -m pip install numpy matplotlib nibabel
   ```

5. Run either script from that terminal:

   ```powershell
   python mri_single_voxel_forward_model.py
   ```

   ```powershell
   python mri_brainweb_contrast.py
   ```

   You can also open a script and click **Run Python File** in the upper-right corner. For the BrainWeb program, make sure its working folder contains the MINC phantom under the filename configured by `BRAINWEB_MINC`.

## Current scope and limitations

- The BrainWeb script makes a direct image-domain signal map; it does not generate k-space or reconstruct an image.
- The single-region script uses a spoiled gradient-echo/T₂* signal equation, not the assignment's required ideal spin-echo/T₂ equation.
- The B₀ phase handling in the single-region script does not implement the assignment's spin-echo refocusing at TE. Do not treat its current B₀ results as validated spin-echo results.
- The required set of three spin-echo contrasts, four controlled B₀ comparisons, complex k-space and phase displays, and validation summary have not yet been produced.
- The tissue relaxation and density values in the BrainWeb script are illustrative assignments to labels, not quantitative maps read from the MINC phantom.

See [AI USE AND VALIDATION.md](AI%20USE%20AND%20VALIDATION.md) for checks completed so far and work still needed before submission.
