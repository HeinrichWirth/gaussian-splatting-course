# Static training on the project A photographs

[Русский](README_ru.md)

L07 continues the external NVIDIA PhysicalAI-NuRec-PPISP sculpture capture reconstructed in R09. The photographs, attribution and CC BY 4.0 license are in [sfm-example](../sfm-example/README.md). This is a small, reproducible experiment at 80 × 53 pixels, not a production reconstruction. Its world units have no established conversion to metres.

`config.json` declares nine independent 600-update runs. Each starts with the same 192 positions, scales, opacities and training-derived colors. The first five use degree-zero SH so that enabling degree-two SH changes directional capacity without also changing the constant-color parameterization. The frame order and update budget stay fixed. The final three runs compare topology changes and loss functions; the elapsed times are measurements, not equalized budgets.

There are 17 training photographs, three validation photographs (`DSC_4052.jpg`, `DSC_4073.jpg`, `DSC_4091.jpg`), and one test photograph (`DSC_4040.jpg`). Validation features participated in SfM, but validation RGB is excluded from both fitting and initial colors. Test features did not build the cloud; the known test camera was used to assess projection. This is therefore a held-out-image comparison with known camera geometry, not a claim about recovering an unknown pose.

Images are decoded from sRGB before BOX resizing. Half-pixel camera resizing matches the image resampling. Losses and reported MSE/L1/SSIM use linear RGB. MSE is averaged over all pixels and three channels; split metrics average the equally sized views. SSIM uses valid 7 × 7 Gaussian windows, sigma 1.5, population variances, and constants 0.01² and 0.03². Reported PSNR is calculated from the split MSE with peak value 1, rather than averaged per-view PSNR. Its interpretation is covered later in T03.

`study.json` records the comparisons, metrics, histories, enabled parameters, topology events, configuration and source fingerprints. Each run directory contains a portable `scene.json`, snapshots every 100 updates, a `report.json`, and a complete `checkpoint.json` with raw parameters and Adam moments. A scene can be rendered in S06; a checkpoint can resume fitting. They serve different purposes. JSON bytes are preserved by `.gitattributes` because checkpoint snapshots carry byte hashes. Python source hashes normalize CRLF to LF so that Windows and Linux checkouts identify the same code.

`views.json` contains the resized linear-RGB targets and cameras for the browser. Its interactive controls render the saved model again; they do not run training. The browser's three-way comparison uses the original camera. A displaced camera has no corresponding ground-truth photograph in that comparison.

`interventions/` starts five copies of the final mixed-loss checkpoint: no intervention, clone, split, prune, and opacity reset. Each case records the immediate result and the result after 50 additional updates. Automatic topology changes are disabled during these additional updates in every case. Selection uses training screen gradients or opacity, never test error. These examples expose the short-term damage and subsequent adjustment instead of treating a topology change as an image-preserving operation.

The four `benchmark-*.json` reports use a separate deterministic 64-splat, 64 × 48 scene. They record real CPU and Intel GPU execution, warm-up, synchronized forward/backward times, all parameter gradients and memory measurements. CPU process RSS includes the interpreter and other live allocations; GPU allocator peaks cover device tensors and cache. Those byte counts describe different scopes and cannot be read as a direct memory-efficiency comparison. The transparent tiled Python implementation can be slower, especially on a GPU with many small launches; it is not the optimized CUDA implementation from the original paper.

Commands for training, continuation, interventions and CPU/GPU measurements are collected in the [main README](../../README.md#static-scene-training).
