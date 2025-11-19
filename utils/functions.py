import datetime
import logging
import os
import pytz
from .utils import Score
import numpy as np
import torch
from tqdm import tqdm
import random

def build_exp_dir():
    """一次性建好 log / ckpt / visualize 并返回主目录"""
    beijing_tz = pytz.timezone('Asia/Shanghai')
    exp_time = datetime.datetime.now(beijing_tz).strftime("%Y%m%d_%H%M%S")
    root_dir = os.path.join("./experiment_outputs", exp_time)
    for sub in ["log", "ckpt", "visualize"]:
        os.makedirs(os.path.join(root_dir, sub), exist_ok=True)
    return root_dir

def setup_logging(exp_root):
    log_path = os.path.join(exp_root, "log", "training.log")
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(message)s',
        handlers=[logging.FileHandler(log_path),
                  logging.StreamHandler()]
    )
    return logging.getLogger()

def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def relative_l2_error_np(pred, target, eps=1e-8):
    """
    pred/target: (B, N, C) 任意形状，但形状必须相同
    返回标量 float
    """
    diff_norm   = np.linalg.norm(pred - target, axis=1)      # (B,)
    target_norm = np.linalg.norm(target, axis=1)             # (B,)
    return float((diff_norm / (target_norm + eps)).sum())

def evaluate_model(model, data_loader, y_true, label_scaler, config, device=None):
    if device is None:
        device = config.DEVICE

    model.eval()
    means_pred_list, sigmas_pred_list = [], []

    pbar = tqdm(data_loader, total=len(data_loader), desc="Evaluating")
    with torch.no_grad():
        for _, f in pbar:
            f = f.to(device)
            output = model(f)
            means_pred, sigmas_pred = output[..., :2], output[..., 2:]
            means_pred_list.append(means_pred.cpu().numpy())
            sigmas_pred_list.append(sigmas_pred.cpu().numpy())

    # 拼接所有 batch
    mean_pred = np.concatenate(means_pred_list, axis=0)
    mean_pred = label_scaler.inverse_transform(mean_pred)

    errorbar = np.concatenate(sigmas_pred_list, axis=0)
    errorbar = errorbar * label_scaler.var_ ** 0.5

    # 包含先验：参数不能为负
    negative_mask = mean_pred - errorbar < 0
    errorbar[negative_mask] = mean_pred[negative_mask]

    # 计算评价指标
    score = Score._score_phase1(
        true_cosmo=y_true,
        infer_cosmo=mean_pred,
        errorbar=errorbar
    )
    mse = np.sum((y_true - mean_pred) ** 2) / y_true.size
    relative_l2 = relative_l2_error_np(mean_pred, y_true) / len(y_true)

    # 打印结果
    print('Averaged score:', np.mean(score))
    print('Averaged error bar:', np.mean(errorbar, axis=0))
    print('Averaged MSE:', mse)
    print('Averaged relative L2 error:', relative_l2)

    return {
        'mean_pred': mean_pred,
        'errorbar': errorbar,
        'score': score,
        'mse': mse,
        'relative_l2': relative_l2
    }

def enforce_non_negative_prior(mean_pred, errorbar):
    mean_pred = np.asarray(mean_pred)
    errorbar = np.asarray(errorbar).copy()
    
    # 找出可能导致下界为负的情况
    negative_mask = mean_pred - errorbar < 0
    # 修正 errorbar 为 mean_pred，保证 mean_pred - errorbar >= 0
    errorbar[negative_mask] = mean_pred[negative_mask]
    
    return errorbar

def summarize_predictions(y_true, mean_pred, errorbar):
    """根据预测的均值与误差条计算主指标。"""
    mean_pred = np.asarray(mean_pred)
    errorbar = enforce_non_negative_prior(mean_pred, errorbar)

    score = Score._score_phase1(
        true_cosmo=y_true,
        infer_cosmo=mean_pred,
        errorbar=errorbar
    )
    mse = np.mean((y_true - mean_pred) ** 2)
    relative_l2 = relative_l2_error_np(mean_pred, y_true) / len(y_true)

    return {
        'mean_pred': mean_pred,
        'errorbar': errorbar,
        'score': score,
        'mse': mse,
        'relative_l2': relative_l2
    }

def fit_affine_sigma_calibration(
        y_true,
        mean_pred,
        errorbar,
        slope_clip=(0.5, 1.5),
        sigma_clip=(0.5, 2.5),
        eps=1e-8
):
    """基于训练集拟合逐维线性偏差与不确定度缩放。"""
    y_true = np.asarray(y_true)
    mean_pred = np.asarray(mean_pred)
    errorbar = np.asarray(errorbar)

    slopes, intercepts = [], []
    for dim in range(mean_pred.shape[1]):
        x = mean_pred[:, dim]
        y = y_true[:, dim]
        A = np.vstack([x, np.ones_like(x)]).T
        slope, intercept = np.linalg.lstsq(A, y, rcond=None)[0]
        if slope_clip is not None:
            slope = np.clip(slope, slope_clip[0], slope_clip[1])
        slopes.append(slope)
        intercepts.append(intercept)

    slopes = np.asarray(slopes)
    intercepts = np.asarray(intercepts)

    sigma_corr = errorbar * np.abs(slopes)
    mean_corr = mean_pred * slopes + intercepts
    residuals_sq = (y_true - mean_corr) ** 2
    sigma_sq = np.maximum(sigma_corr ** 2, eps)
    sigma_scale = np.sqrt((residuals_sq.mean(axis=0) + eps) / (sigma_sq.mean(axis=0) + eps))
    if sigma_clip is not None:
        sigma_scale = np.clip(sigma_scale, sigma_clip[0], sigma_clip[1])

    return {
        'slopes': slopes,
        'intercepts': intercepts,
        'sigma_scale': sigma_scale
    }

def apply_affine_sigma_calibration(mean_pred, errorbar, calibration, enforce_prior=False, floor=1e-4):
    """应用线性偏差修正与不确定度缩放。"""
    mean_pred = np.asarray(mean_pred)
    errorbar = np.asarray(errorbar)
    slopes = np.asarray(calibration['slopes'])
    intercepts = np.asarray(calibration['intercepts'])
    sigma_scale = np.asarray(calibration['sigma_scale'])

    mean_corr = mean_pred * slopes + intercepts
    sigma_corr = errorbar * np.abs(slopes) * sigma_scale
    if enforce_prior:
        sigma_corr = enforce_non_negative_prior(mean_corr, sigma_corr, floor=floor)
    else:
        sigma_corr = np.maximum(sigma_corr, floor)
    return mean_corr, sigma_corr

def inference_model(model, data_loader, label_scaler, config, device=None):
    if device is None:
        device = config.DEVICE

    model.eval()
    means_pred_list, sigmas_pred_list = [], []

    pbar = tqdm(data_loader, total=len(data_loader), desc="Evaluating")
    with torch.no_grad():
        for _, f in pbar:
            f = f.to(device)
            output = model(f)
            means_pred, sigmas_pred = output[..., :2], output[..., 2:]
            means_pred_list.append(means_pred.cpu().numpy())
            sigmas_pred_list.append(sigmas_pred.cpu().numpy())

    # 拼接所有 batch
    mean_pred = np.concatenate(means_pred_list, axis=0)
    mean_pred = label_scaler.inverse_transform(mean_pred)

    errorbar = np.concatenate(sigmas_pred_list, axis=0)
    errorbar = errorbar * label_scaler.var_ ** 0.5

    # 包含先验：参数不能为负
    negative_mask = mean_pred - errorbar < 0
    errorbar[negative_mask] = mean_pred[negative_mask]

    return {
        'mean_pred': mean_pred,
        'errorbar': errorbar
    }