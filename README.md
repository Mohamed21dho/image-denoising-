# Image Denoising: Classical Filters vs CNN

Removing noise from images with **filters implemented from scratch in NumPy** (bilateral, Gaussian, median, wavelet, Laplacian sharpening and their combinations), compared with a **convolutional neural network** in PyTorch.

The dataset is pairs of clean and noisy images from Kaggle (`Ground_truth/` and `Noisy_folder/`), converted to grayscale and resized to 256×256.

## Notebooks

### `1_classical_filters_denoising.ipynb`
- **Bilateral filter** written by hand: a pixel-by-pixel weighted average using both spatial distance and intensity difference
- **Gaussian**, **median** and **Laplacian** filters with manual convolution loops
- **Wavelet denoising** with soft thresholding of the detail coefficients (PyWavelets)
- Combinations: median + Laplacian (denoise, then sharpen edges) and median + Gaussian
- Visual comparison of clean / noisy / denoised images, scored with pixel accuracy, PSNR and SSIM
- **Fair comparison** of all filters on the same images with PSNR and SSIM, against the noisy input as a baseline
- **Vectorized versions** of the filters: the same math applied to a stack of shifted copies of the image instead of a Python pixel loop. They are checked to give identical output and run about 40–110x faster
- **Parameter tuning with 5-fold cross-validation over the images**: every parameter combination (kernel size, sigma, wavelet type, level, threshold...) is scored on the training folds, and the chosen setting is tested on held-out images

### `2_cnn_denoising.ipynb`
- PyTorch dataset of noisy/clean pairs and a convolutional network trained with MSE loss
- **Residual denoising CNN** (DnCNN-style): the network predicts the noise, and the output is `noisy - predicted noise`, with batch normalization
- **5-fold cross-validation** over the image pairs, with a validation split inside each training set for **early stopping**
- PSNR / SSIM on the test images of every fold, compared with the noisy input and a median filter

## Docs
`docs/` contains my survey of denoising methods, a paper review, references and the presentation.

## Run
The notebooks were written for Google Colab. Upload the dataset zip (`archive (1).zip`) to `/content`, then run the cells in order.

```bash
pip install opencv-python-headless PyWavelets scikit-image scikit-learn torch torchvision matplotlib pandas tqdm
```
