import warnings
warnings.filterwarnings('ignore')
from lenspack import peaks
from lenspack.image.transforms import starlet2d
from lenspack.image.filters import aperture_mass
import numpy as np
from scipy.ndimage import gaussian_filter, convolve, laplace
from pynkowski.stats import minkowski
from pynkowski.data.array import DataArray
from scipy.fft import fft2
from scipy import ndimage, stats
from tqdm import tqdm
import torch

# feature 0: 2D power spectrum
def power_spectrum(x, pixsize, kedge):

    # Ensure the input array is 2D
    assert x.ndim == 2

    # Compute the 2D FFT of the input map and take its squared magnitude (power spectrum)
    xk = np.fft.rfft2(x)  # Real-to-complex FFT (along last axis)
    xk2 = (xk * xk.conj()).real  # Power spectrum: |FFT|^2

    # Get the shape of the input map
    Nmesh = x.shape

    # Compute the wavenumber grid (k-space)
    k = np.zeros((Nmesh[0], Nmesh[1] // 2 + 1))
    # Square of the frequency in the first axis
    k += np.fft.fftfreq(Nmesh[0], d=pixsize).reshape(-1, 1) ** 2
    # Square of the frequency in the second axis (real FFT)
    k += np.fft.rfftfreq(Nmesh[1], d=pixsize).reshape(1, -1) ** 2
    # Convert from (1/length)^2 to angular frequency in radian units
    k = k ** 0.5 * 2 * np.pi

    # Bin each k value according to the bin edges provided in kedge
    index = np.searchsorted(kedge, k)

    # Bin the power values, number of modes, and wavenumbers
    power = np.bincount(index.flatten(), weights=xk2.flatten())
    Nmode = np.bincount(index.flatten())
    power_k = np.bincount(index.flatten(), weights=k.flatten())

    # Adjust for symmetry in the real FFT: include the mirrored part (excluding Nyquist frequency)
    if Nmesh[1] % 2 == 0:  # Even number of columns
        power += np.bincount(index[..., 1:-1].flatten(), weights=xk2[..., 1:-1].flatten())
        Nmode += np.bincount(index[..., 1:-1].flatten())
        power_k += np.bincount(index[..., 1:-1].flatten(), weights=k[..., 1:-1].flatten())
    else:  # Odd number of columns
        power += np.bincount(index[..., 1:].flatten(), weights=xk2[..., 1:].flatten())
        Nmode += np.bincount(index[..., 1:].flatten())
        power_k += np.bincount(index[..., 1:].flatten(), weights=k[..., 1:].flatten())

    # Exclude the first bin (typically corresponds to DC mode)
    power = power[1:len(kedge)]
    Nmode = Nmode[1:len(kedge)]
    power_k = power_k[1:len(kedge)]

    # Average the power and wavenumber in each bin, only where Nmode > 0
    select = Nmode > 0
    power[select] = power[select] / Nmode[select]
    power_k[select] = power_k[select] / Nmode[select]

    # Normalize the power spectrum by the map area
    power *= pixsize ** 2 / Nmesh[0] / Nmesh[1]

    # Return the binned k values and corresponding power spectrum
    return power_k, power

# feature 2: peak counts
def compute_peak_counts(kappa_map, k_edge, mask):
    """
    计算 κ-map 的峰计数直方图。
    kappa_map: 2D numpy array
    """
    counts, bin_edges = peaks.peaks_histogram(kappa_map, bins=k_edge, mask=mask)
    return counts

# feature 3: Minkowski functionals
def compute_MFs(kappa_map, us, mask):
    field = DataArray(
        field=kappa_map,
        mask=mask,
        normalise=False
    )
    V0 = minkowski.V0(field, us, verbose=False)
    V1 = minkowski.V1(field, us, verbose=False)
    V2 = compute_V2(field, us, verbose=False)
    MFs = np.hstack([V0,V1,V2])
    return MFs

def define_ubins(us, edges):
    """Return the bins for the computation of statistics. They are returned as (centre of bin, width of bin).

    Parameters
    ----------
    us : np.array
        The thresholds at which MFs have to be computed.

    edges : bool, optional
        If False (default), the given `us` is assumed to be an array of uniformly distributed thresholds, which are taken as the central values of the bins.
        If True, input `us` is assumed to be a monotonically increasing array of bin edges, including the rightmost edge, allowing for non-uniform distributions of thresholds.
        In the latter case, the effective thresholds are the central value of the given bins.

    Returns
    -------
    us : np.array
        The central value of the bins.

    dus : np.array
        The width of the bins.

    """
    us = np.atleast_1d(us)

    if edges:
        dus = (us[1:] - us[:-1])
        us = (us[1:] + us[:-1]) / 2.
    else:
        if us.shape == (1,):
            dus = np.array([0.1])
        else:
            dus = (us[1] - us[0]) * np.ones(us.shape[0])
            if not (np.isclose(us[1:] - us[:-1], dus[0])).all():
                raise ValueError('The threshold distribution is not uniform. Please set `edges=True`.')
    return us, dus

def general_curvature(field, order):
    if field.dim == 2:
        if order == 1:  # Geodesic curvature κ  (times |∇f|)
            num = 2. * field.first_der[0] * field.first_der[1] * field.second_der[2] - field.first_der[0] ** 2. * \
                  field.second_der[1] - field.first_der[1] ** 2. * field.second_der[0]
            den = field.first_der[0] ** 2. + field.first_der[1] ** 2.
            return num / den

def _MF_prefactor(d, j):
    """Compute the prefactor in the definition of Minkowski Functionals. This factor multiplies the integral of the curvatures.

    Parameters
    ----------
    d : int
        The dimension of the ambient space (e.g., 2 for the sphere).

    j : int
        The index of the Minkowski functional (`j>=1`).

    Returns
    -------
    prefactor : float
        The prefactor in the definition of MFs.

    """
    from scipy.special import comb, gamma
    return 1. / (comb(d, j) * j * np.pi ** (j / 2.) / gamma(j / 2. + 1.))

def compute_V2(field, us, edges=False, verbose=True):
    """Compute the third Minkowski Functional, $V_2$, normalized by the volume of the space.

    Parameters
    ----------
    field : DataField or TheoryField
        Field on which to compute $V_2$, which can be a theoretical field or a data field. Its dimension must be at least 2.

    us : np.array
        The thresholds where $V_2$ is computed.

    edges : bool, optional
        If False (default), the given `us` is assumed to be an array of uniformly distributed thresholds, which are taken as the central values of the bins.
        If True, input `us` is assumed to be a monotonically increasing array of bin edges, including the rightmost edge, allowing for non-uniform distributions of thresholds.
        In the latter case, the effective thresholds are the central value of the given bins.

    verbose : bool, optional
        If True (default), progress bars are shown for the computations on data.

    Returns
    -------
    V2 : np.array
        The values of the second Minkowski Functional at the given thresholds.

    """
    if field.dim < 2:
        raise ValueError(f"V2 is defined for fields with at least 2 dimensions, but this field is {field.dim}D.")

    us = np.atleast_1d(us)
    us, dus = define_ubins(us, edges)

    if field.first_der is None:
        field.get_first_der()
    if field.second_der is None:
        field.get_second_der()

    stat = np.zeros_like(us)
    curv = general_curvature(field, 1)
    # inf修正
    curv[np.isinf(curv)] = 0.0
    for ii in tqdm(np.arange(us.shape[0]), disable=not verbose):
        this_mask = (us[ii] + dus[ii] / 2. > field.field) & (us[ii] - dus[ii] / 2. <= field.field)
        stat[ii] = np.nanmean((curv * this_mask / dus[ii])[field.mask])
        # print(ii, np.argwhere(np.isinf((curv * this_mask / dus[ii])[field.mask])))
    return _MF_prefactor(field.dim, 2) * stat


# feature 4: statistical features
def extract_stats(img):
    # Flatten for moments
    flat = img.flatten()

    # Basic moments
    mean_val = np.mean(flat)
    std_val = np.std(flat)
    skew_val = stats.skew(flat, nan_policy='omit')
    kurt_val = stats.kurtosis(flat, nan_policy='omit')

    # Spatial: Simplified ACF lag-1 along long axis (average over short axis)
    img_1d = np.mean(img, axis=1)  # Average to 1D (1424,)
    acf_lag1 = np.corrcoef(img_1d[:-1], img_1d[1:])[0, 1]

    # Local variance: Mean std over 32x32 patches (approx, for efficiency)
    n_patches_h = 1424 // 32
    n_patches_w = 176 // 32
    local_vars = []
    for i in range(n_patches_h):
        for j in range(n_patches_w):
            patch = img[i * 32:(i + 1) * 32, j * 32:(j + 1) * 32]
            local_vars.append(np.std(patch))
    local_var_mean = np.mean(local_vars)

    # Power spectrum: 2D FFT, azimuthal average, log bins (first 5 low-k bins mean, slope)
    fft_img = np.abs(fft2(img)) ** 2
    rows, cols = fft_img.shape
    center_row, center_col = rows // 2, cols // 2
    y, x = np.ogrid[:rows, :cols]
    radius = np.sqrt((x - center_col) ** 2 + (y - center_row) ** 2)

    # Bins: 10 bins
    max_r = min(rows, cols) // 2
    bins = np.linspace(0, max_r, 11)
    ps_means = []
    k_centers = []
    for b in range(10):
        mask = (radius >= bins[b]) & (radius < bins[b + 1])
        if np.sum(mask) > 0:
            ps_bin = np.mean(fft_img[mask])
            ps_means.append(ps_bin)
            k_centers.append((bins[b] + bins[b + 1]) / 2)
        else:
            ps_means.append(0)
            k_centers.append(bins[b])

    # PS mean (first 5 low-k)
    ps_mean_low = np.mean(ps_means[:5])

    # PS slope: fit log-log for k>0
    valid_idx = np.where(np.array(k_centers) > 0)[0]
    if len(valid_idx) > 1:
        log_k = np.log(np.array(k_centers)[valid_idx])
        log_ps = np.log(np.maximum(np.array(ps_means)[valid_idx], 1e-10))  # Avoid log0
        slope = np.polyfit(log_k, log_ps, 1)[0]
    else:
        slope = 0
    features = {
        'mean': mean_val,  # 图像均值：整个图像像素的平均值，反映整体"亮度"偏移。
        'std': std_val,  # 图像标准差：像素值的离散程度，衡量整体变异性。
        'skew': skew_val,  # 偏度：分布的偏斜度，正值表示右尾长（更多高值像素）。
        'kurt': kurt_val,  # 峰度：分布的"尖锐度"，高值表示尾部有更多极端像素。
        'acf_lag1': acf_lag1,  # 自相关滞后1：相邻像素的相关性，反映图像的连续性。
        'local_var_mean': local_var_mean,  # 局部方差均值：小区域内变异性的平均，捕捉局部纹理差异。
        'ps_mean_low': ps_mean_low,  # 低k功率谱均值：傅里叶低频分量的平均功率，突出大尺度信号。
        'ps_slope': slope  # 功率谱斜率：频谱的衰减率，量化尺度依赖的功率分布。
    }
    features = np.array([features[key] for key in ['mean', 'std', 'skew', 'kurt', 'acf_lag1', 'local_var_mean', 'ps_mean_low', 'ps_slope']])
    return features

# feature 5: multiscale moments
def extract_multiscale_moments(X_train, n_scales=5):
    N = X_train.shape[0]
    features = []

    for i in tqdm(range(N)):
        img = X_train[i].astype(float)
        img_norm = (img - np.mean(img)) / (np.std(img) + 1e-8)

        feat = []

        # 不同光滑尺度
        for scale_idx in range(n_scales):
            sigma = 1 + scale_idx * 2  # 光滑半径

            # 高斯光滑
            smoothed = ndimage.gaussian_filter(img_norm, sigma=sigma)

            # 计算矩统计
            mean_val = np.mean(smoothed)
            std_val = np.std(smoothed)
            skew_val = stats.skew(smoothed.flatten())
            kurt_val = stats.kurtosis(smoothed.flatten())

            # 计算梯度
            gy, gx = np.gradient(smoothed)
            grad_mag = np.sqrt(gx ** 2 + gy ** 2)

            feat.extend([
                mean_val, std_val, skew_val, kurt_val,
                np.mean(grad_mag), np.std(grad_mag),
                np.mean(grad_mag ** 2),  # 能量
                np.max(grad_mag)
            ])

        features.append(feat)

    return np.array(features)

# feature 6: multiscale 2D starlet transform
def extract_starlet_with_lenspack(X_train, n_scales=5):
    N = X_train.shape[0]
    features = []

    for idx in tqdm(range(N)):
        img = X_train[idx].astype(float)
        img_norm = (img - np.mean(img)) / (np.std(img) + 1e-8)

        try:
            # 使用官方starlet2d变换
            starlet_coeffs = starlet2d(img_norm, nscales=n_scales)

            feat = []
            # 遍历每个尺度
            for scale_idx in range(len(starlet_coeffs)):
                coeff = starlet_coeffs[scale_idx]

                # 8个统计量
                feat.extend([
                    np.mean(np.abs(coeff)),  # 平均幅度
                    np.std(coeff),  # 标准差
                    np.max(np.abs(coeff)),  # 最大幅度
                    np.sum(np.abs(coeff)),  # L1范数
                    stats.skew(coeff.flatten()),  # 偏斜度
                    stats.kurtosis(coeff.flatten()),  # 峰度
                    np.mean(coeff[coeff > 0]),  # 正系数平均
                    np.mean(np.abs(coeff[coeff < 0]))  # 负系数平均
                ])

            features.append(feat)

        except Exception as e:
            print(f"Error in starlet extraction for image {idx}: {e}")
            features.append(np.zeros(n_scales * 8))

    return np.array(features)

# feature 9: aperture mass
def extract_aperture_mass_with_lenspack(X_train, scales=None):
    """
    使用lenspack官方aperture_mass实现
    在多个尺度上计算aperture mass

    输入: (N, H, W)
    输出: (N, len(scales)*4)
    """
    if scales is None:
        scales = [2, 4, 8, 16]  # 4个不同尺度

    N = X_train.shape[0]
    features = []

    for idx in tqdm(range(N)):
        img = X_train[idx].astype(float)
        img_norm = (img - np.mean(img)) / (np.std(img) + 1e-8)

        feat = []

        try:
            for scale in scales:
                # 计算该尺度的aperture mass
                try:
                    apm = aperture_mass(img_norm, theta=scale, filter='starlet')

                    feat.extend([
                        np.mean(apm),
                        np.std(apm),
                        np.sum(np.abs(apm)),
                        stats.skew(apm.flatten())
                    ])
                except:
                    feat.extend([0, 0, 0, 0])

        except Exception as e:
            print(f"Aperture mass error for image {idx}: {e}")
            feat = np.zeros(len(scales) * 4)

        features.append(feat)

    return np.array(features)

# feature 11: 1-point PDF
def extract_pdf_features(X_train, kappa_bins=None):
    """
    X_train: (N, H, W)
    Returns: (N, C) normalized histogram (PDF)
    """
    if kappa_bins is None:
        kappa_bins = np.linspace(-0.05, 0.2, 50)

    N = X_train.shape[0]
    C = len(kappa_bins) - 1
    features = np.zeros((N, C))

    for i in tqdm(range(N)):
        hist, _ = np.histogram(X_train[i].ravel(), bins=kappa_bins, density=True)
        features[i] = hist
    return features

# feature 12: gradient/curvature statistic
def extract_gradient_curvature_stats(X_input):
    """
    梯度/曲率统计特征
    计算梯度和曲率的统计量，可以有效区分平坦区域和结构丰富区域

    Args:
        X_input: (N, H, W) numpy array or torch tensor
    Returns:
        (N, C) numpy array，C=26
    """
    if isinstance(X_input, torch.Tensor):
        X = X_input.cpu().numpy()
    else:
        X = X_input.copy()

    N, H, W = X.shape
    features = []

    for img in X:
        # img_norm = (img - img.mean()) / (img.std() + 1e-8)
        img_norm = img

        # 一阶梯度
        grad_x = ndimage.sobel(img_norm, axis=0)
        grad_y = ndimage.sobel(img_norm, axis=1)
        grad_magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)

        # 二阶导数（曲率）
        laplacian = laplace(img_norm)

        # 梯度统计
        grad_stats = [
            np.mean(grad_magnitude),
            np.std(grad_magnitude),
            np.median(grad_magnitude),
            np.percentile(grad_magnitude, 25),
            np.percentile(grad_magnitude, 75),
            np.min(grad_magnitude),
            np.max(grad_magnitude),
            stats.skew(grad_magnitude.flatten()),
            stats.kurtosis(grad_magnitude.flatten()),
            np.sum(grad_magnitude > np.mean(grad_magnitude)) / (H * W),  # 高梯度像素比例
        ]

        # 梯度方向
        grad_angle = np.arctan2(grad_y, grad_x)
        grad_angle_stats = [
            np.mean(np.sin(grad_angle)),
            np.mean(np.cos(grad_angle)),
            stats.entropy(np.histogram(grad_angle, bins=16)[0] + 1e-10),
        ]

        # 曲率统计
        laplacian_abs = np.abs(laplacian)
        laplacian_stats = [
            np.mean(laplacian_abs),
            np.std(laplacian_abs),
            np.median(laplacian_abs),
            np.percentile(laplacian_abs, 75),
            np.min(laplacian_abs),
            np.max(laplacian_abs),
            stats.skew(laplacian_abs.flatten()),
            stats.kurtosis(laplacian_abs.flatten()),
        ]

        # Hessian矩阵特征
        hess_xx = ndimage.sobel(grad_x, axis=0)
        hess_yy = ndimage.sobel(grad_y, axis=1)
        hess_xy = ndimage.sobel(grad_x, axis=1)

        trace_hess = hess_xx + hess_yy
        det_hess = hess_xx * hess_yy - hess_xy ** 2

        hessian_stats = [
            np.mean(np.abs(trace_hess)),
            np.std(np.abs(trace_hess)),
            np.mean(np.abs(det_hess)),
            np.std(np.abs(det_hess)),
            np.sum(det_hess > 0) / (H * W),  # 凸点比例
        ]

        feat = grad_stats + grad_angle_stats + laplacian_stats + hessian_stats
        feat = np.array(feat)
        features.append(feat)

    return np.array(features)

# feature 13: entropy/information theory
def extract_entropy_information_theory(X_input):
    """
    熵/信息论指标
    使用多种熵定义和信息论量，捕捉图像复杂性和不确定性
    
    Args:
        X_input: (H, W) numpy array or torch tensor
    Returns:
        (C) numpy array，C=18
    """
    if isinstance(X_input, torch.Tensor):
        X = X_input.cpu().numpy()
    else:
        X = X_input.copy()
    
    N, H, W = X.shape
    features = []

    for img in X:
        # img_norm = (img - img.mean()) / (img.std() + 1e-8)
        img_norm = img
    
        # 1. Shannon熵
        hist, _ = np.histogram(img_norm.flatten(), bins=256)
        hist = hist / np.sum(hist)
        shannon_ent = -np.sum(hist[hist > 0] * np.log2(hist[hist > 0]))

        # 2. 归一化熵
        max_entropy = np.log2(256)
        normalized_entropy = shannon_ent / max_entropy

        # 3. Rényi熵 (α=2)
        renyi_ent = -np.log2(np.sum(hist ** 2))

        # 4. 二阶熵（局部复杂性）
        img_int = (img_norm * 255).astype(np.uint8)
        hist_2d, _, _ = np.histogram2d(
            img_int.flatten()[:-1], img_int.flatten()[1:],
            bins=16, range=[[0, 256], [0, 256]]
        )
        hist_2d = hist_2d / np.sum(hist_2d)
        entropy_2d = -np.sum(hist_2d[hist_2d > 0] * np.log2(hist_2d[hist_2d > 0]))

        # 5. Fisher信息
        grad_x = ndimage.sobel(img_norm, axis=0)
        grad_y = ndimage.sobel(img_norm, axis=1)
        grad_mag = np.sqrt(grad_x**2 + grad_y**2)
        fisher_info = np.sum(grad_mag ** 2)

        # 6. 相对熵（KL散度）- 与高斯分布比较
        img_flat = img_norm.flatten()
        mu, sigma = img_flat.mean(), img_flat.std()
        gaussian_pdf = stats.norm.pdf(np.linspace(0, 1, 256), mu, sigma)
        gaussian_pdf = gaussian_pdf / np.sum(gaussian_pdf)
        kl_div = np.sum(hist[hist > 0] * np.log2(hist[hist > 0] / (gaussian_pdf[hist > 0] + 1e-10)))

        # 7. 条件熵（梯度的熵）
        grad_hist, _ = np.histogram(grad_mag.flatten(), bins=64)
        grad_hist = grad_hist / np.sum(grad_hist)
        grad_entropy = -np.sum(grad_hist[grad_hist > 0] * np.log2(grad_hist[grad_hist > 0]))

        # 8. 互信息相关
        local_mean = gaussian_filter(img_norm, sigma=2)
        mutual_info = stats.entropy(np.histogram(img_norm.flatten(), bins=32)[0] + 1e-10)

        # 9. 稀疏性度量 (Gini系数)
        sorted_vals = np.sort(img_flat)
        gini = (2 * np.sum(np.arange(1, len(sorted_vals)+1) * sorted_vals)) / (len(sorted_vals) * np.sum(sorted_vals) + 1e-10) - (len(sorted_vals) + 1) / len(sorted_vals)

        # 10. 能量谱的熵
        fft_img = np.abs(np.fft.fft2(img_norm))
        power_spec = fft_img ** 2 / np.sum(fft_img ** 2)
        power_entropy = -np.sum(power_spec[power_spec > 0] * np.log2(power_spec[power_spec > 0]))

        feat = [
            shannon_ent,
            normalized_entropy,
            renyi_ent,
            entropy_2d,
            fisher_info,
            kl_div,
            grad_entropy,
            mutual_info,
            gini,
            power_entropy,
        ]

        # 补充高阶统计
        feat.extend([
            np.percentile(grad_mag.flatten(), 25),
            np.percentile(grad_mag.flatten(), 75),
            stats.skew(img_flat),
            stats.kurtosis(img_flat),
            np.std(local_mean),
            np.mean(np.abs(img_norm - local_mean)),
            np.sum(img_flat > np.mean(img_flat)) / len(img_flat),
            np.std(img_flat) / (np.mean(np.abs(img_flat)) + 1e-10),
        ])

        feat = np.array(feat)
        features.append(feat)
    
    return np.array(features)

# 特征17: Moran's I / Geary's C
def extract_spatial_autocorrelation_fast(X_input):
    if isinstance(X_input, torch.Tensor):
        X = X_input.cpu().numpy()
    else:
        X = np.asarray(X_input)
    N, H, W = X.shape
    features = []

    # 定义4邻域卷积核
    kernel = np.array([[0,1,0],
                       [1,0,1],
                       [0,1,0]], dtype=np.float32)

    for img in X:
        img_norm = (img - img.mean()) / (img.std() + 1e-8)

        # ---------------------------
        # (1) 全局 Moran’s I
        # ---------------------------
        n = H * W
        mean_val = img_norm.mean()
        centered = img_norm - mean_val

        # 邻域平均
        neighbor_sum = convolve(img_norm, kernel, mode='reflect')
        neighbor_count = convolve(np.ones_like(img_norm), kernel, mode='reflect')
        neighbor_mean = neighbor_sum / (neighbor_count + 1e-10)

        # Moran’s I公式矢量化
        sxx = np.sum(centered ** 2)
        wxx = np.sum(centered * (neighbor_mean - mean_val))
        morans_i = (n / np.sum(neighbor_count)) * (wxx / (sxx + 1e-10))

        # ---------------------------
        # (2) Geary’s C
        # ---------------------------
        diff_sq = 0
        for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            shifted = np.roll(img_norm, shift=(di, dj), axis=(0, 1))
            diff_sq += (img_norm - shifted) ** 2
        gearys_c = (np.sum(diff_sq) / (2 * np.sum(neighbor_count))) / (sxx / (n - 1) + 1e-10)

        feat = [morans_i, gearys_c]

        # ---------------------------
        # (3) 多尺度 Gaussian 模糊
        # ---------------------------
        for sigma in [1, 2, 3]:
            blurred = gaussian_filter(img_norm, sigma=sigma)
            mean_val = blurred.mean()
            centered = blurred - mean_val
            sxx = np.sum(centered ** 2)
            neighbor_sum = convolve(blurred, kernel, mode='reflect')
            neighbor_count = convolve(np.ones_like(blurred), kernel, mode='reflect')
            neighbor_mean = neighbor_sum / (neighbor_count + 1e-10)
            wxx = np.sum(centered * (neighbor_mean - mean_val))
            moran_sigma = (n / np.sum(neighbor_count)) * (wxx / (sxx + 1e-10))
            diff_sq = 0
            for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                shifted = np.roll(blurred, shift=(di, dj), axis=(0, 1))
                diff_sq += (blurred - shifted) ** 2
            geary_sigma = (np.sum(diff_sq) / (2 * np.sum(neighbor_count))) / (sxx / (n - 1) + 1e-10)
            feat.extend([moran_sigma, geary_sigma])

        # ---------------------------
        # (4) 局部 Moran’s I（卷积替代滑窗）
        # ---------------------------
        local_mean = convolve(img_norm, kernel, mode='reflect') / 4
        local_moran = (img_norm - mean_val) * (local_mean - mean_val)
        feat.extend([
            np.mean(local_moran),
            np.std(local_moran),
            np.max(local_moran),
            np.min(local_moran)
        ])

        # ---------------------------
        # (5) 空间熵（直方图）
        # ---------------------------
        hist, _ = np.histogram(local_moran.flatten(), bins=16)
        p = hist / np.sum(hist)
        spatial_entropy = -np.sum(p[p > 0] * np.log2(p[p > 0]))
        feat.append(spatial_entropy)

        # ---------------------------
        # (6) 交互统计
        # ---------------------------
        feat.extend([
            morans_i - gearys_c,
            morans_i * gearys_c
        ])

        feat = np.array(feat)
        features.append(feat)

    return np.array(features)