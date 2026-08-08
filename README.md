# DefectForge

**DefectForge** is a controllable few-shot diffusion system that generates realistic industrial defects and corresponding masks. It extends [AnomalyDiffusion](https://github.com/sjtuplayer/anomalydiffusion) (AAAI 2024) to create synthetic defect image-mask pairs and evaluates whether synthetic defects improve anomaly-detection performance compared with conventional augmentation using [Anomalib](https://github.com/openvinotoolkit/anomalib).

## Key Features

1. **Synthetic Defect Generation:** Built on AnomalyDiffusion for few-shot generation of anomalous industrial samples.
2. **Severity Control (Original):** Adjust diffusion inference steps and guidance scale to generate Low, Medium, and High severity defects.
3. **Quality Filtering (Original):** Automatically filters out unrealistic generations using SSIM-based validation.
4. **Interactive UI:** Includes a Gradio interface where users can draw masks on normal images and instantly generate synthetic defects.
5. **Downstream Evaluation:** Uses Anomalib's PatchCore to compare detection performance trained on Real-only vs Real+Synthetic data.

## Kaggle Implementation

This project is packaged to run entirely inside a single Kaggle Notebook (`DefectForge_Complete.py`) using a Tesla T4 GPU.

### How to use:
1. Create a new notebook on Kaggle and select **GPU T4x2** as the accelerator.
2. Upload the `DefectForge_Complete.py` script or copy-paste its contents into notebook cells.
3. Run the cells sequentially.
4. The notebook will automatically:
   - Download the MVTec AD dataset (`ipythonx/mvtec-ad`) using `kagglehub`.
   - Clone the required repositories.
   - Run anomaly generation on the `bottle` and `hazelnut` categories.
   - Run the PatchCore evaluation to demonstrate the augmentation benefits.
   - Launch a Gradio web interface inline.

## Original Contributions

While AnomalyDiffusion provides the core diffusion logic, DefectForge introduces:
- **Severity Control wrapper:** Maps UI severity levels to diffusion steps and scale.
- **SSIM Quality Filter:** Automatically rejects low-quality or unchanged synthetic defects.
- **Gradio Interface:** For interactive, user-drawn mask-based defect generation.
- **Automated Pipeline:** Wraps the entire end-to-end flow into a single executable script.

## Acknowledgements
- [AnomalyDiffusion (AAAI 2024)](https://github.com/sjtuplayer/anomalydiffusion)
- [Anomalib](https://github.com/openvinotoolkit/anomalib)
- [MVTec AD Dataset](https://www.mvtec.com/company/research/datasets/mvtec-ad)
