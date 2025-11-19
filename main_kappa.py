import os
import time
import warnings
import numpy as np
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
from sklearn.preprocessing import StandardScaler

from models.model_dict import ModelDict
from utils.utils import Utility, Data
from utils.loss_fns import KL_div_posterior_loss
from utils.get_args import parse_args
from utils.functions import build_exp_dir, setup_logging, seed_everything, evaluate_model, inference_model
from utils.CosmologyDataset import CosmologyDataset
from utils.config import Config
from utils.functions import summarize_predictions, fit_affine_sigma_calibration, apply_affine_sigma_calibration

def main(args):
    #<<<<<<<<<<< Step1: Set up experiment directories and log records >>>>>>>>>>>#
    exp_root = build_exp_dir()
    logger = setup_logging(exp_root)

    # 将字符串转换为整数列表
    if args.traditional_f_pos:
        traditional_f_pos = [int(x) for x in args.traditional_f_pos.split(',')]
    else:
        traditional_f_pos = []
    
    # 将 args 信息写入日志
    logger.info("===== Experiment Configuration =====")
    for k, v in vars(args).items():
        logger.info(f"{k}: {v}")
    logger.info("====================================")

    root_dir = os.getcwd()
    print("Root directory is", root_dir)

    #<<<<<<<<<<< Step2: Load original data >>>>>>>>>>>>>>>>>>>>>>>>#
    # USE_PUBLIC_DATASET = False
    USE_PUBLIC_DATASET = True
    DATA_DIR = args.data_dir

    # Initialize Data class object
    data_obj = Data(data_dir=DATA_DIR, USE_PUBLIC_DATASET=USE_PUBLIC_DATASET)

    print("Loading split training and validation data...")
    start_time = time.time()
    noisy_kappa_train = Utility.load_np(data_dir=DATA_DIR, file_name="noisy_kappa_train.npy")
    label_train = Utility.load_np(data_dir=DATA_DIR, file_name="label_train.npy")
    noisy_kappa_val = Utility.load_np(data_dir=DATA_DIR, file_name="noisy_kappa_val.npy")
    label_val = Utility.load_np(data_dir=DATA_DIR, file_name="label_val.npy")
    print("Data loading completed.")
    end_time = time.time()
    print(f"Time taken to load data: {end_time - start_time:.2f} seconds.")

    Ntrain = label_train.shape[0]*label_train.shape[1]
    Nval = label_val.shape[0]*label_val.shape[1]

    print(f'Shape of the split training data = {noisy_kappa_train.shape}')
    print(f'Shape of the split validation data = {noisy_kappa_val.shape}')
    print(f'Shape of the split training labels = {label_train.shape}')
    print(f'Shape of the split validation labels = {label_val.shape}')

    # Reshape the data for CNN
    X_train = noisy_kappa_train.reshape(Ntrain, *data_obj.shape)
    X_val = noisy_kappa_val.reshape(Nval, *data_obj.shape)
    y_train = label_train.reshape(Ntrain, 5)[:, :2]
    y_val = label_val.reshape(Nval, 5)[:, :2]

    print(f'Shape of the split training data = {X_train.shape}')
    print(f'Shape of the split validation data = {X_val.shape}')
    print(f'Shape of the split training labels = {y_train.shape}')
    print(f'Shape of the split validation labels = {y_val.shape}')

    args.shapelist = X_train.shape[-2:]
    print("Image shape:", args.shapelist)

    # 得到均值和方差用于图像标准化
    meanstd = Utility.load_np(DATA_DIR, "official/kappa_meanstd.npy")
    means = meanstd[0]
    stds = meanstd[1]
    print("Training image mean:", means)
    print("Training image std:", stds)

    #<<<<<<<<<<< Step3: Load the data extracted by traditional feature extraction methods >>>>>>>>>>>>>>>>>>>>>>>>#
    ############# 特征0~3:
    f_0_3_train = Utility.load_np(DATA_DIR, "official/f_0_3_train.npy")
    f_0_3_val = Utility.load_np(DATA_DIR, "official/f_0_3_val.npy")
    f_0_3_test = Utility.load_np(DATA_DIR, "official/f_0_3_test.npy")

    f_traditional_scaler = StandardScaler()
    f_0_3_train_scaled = f_traditional_scaler.fit_transform(f_0_3_train)
    f_0_3_val_scaled = f_traditional_scaler.transform(f_0_3_val)
    f_0_3_test_scaled = f_traditional_scaler.transform(f_0_3_test)

    print("f_0_3_train shape:", f_0_3_train_scaled.shape)
    print("f_0_3_val shape:", f_0_3_val_scaled.shape)
    print("f_0_3_test shape:", f_0_3_test_scaled.shape)

    ############# 特征4:
    f_4_train = Utility.load_np(data_dir=DATA_DIR, file_name="official/f_4_train.npy")
    f_4_val = Utility.load_np(data_dir=DATA_DIR, file_name="official/f_4_val.npy")
    f_4_test = Utility.load_np(data_dir=DATA_DIR, file_name="official/f_4_test.npy")

    f_train_features_scaler = StandardScaler()
    f_4_train_scaled = f_train_features_scaler.fit_transform(f_4_train)
    f_4_val_scaled = f_train_features_scaler.transform(f_4_val)
    f_4_test_scaled = f_train_features_scaler.transform(f_4_test)

    print("f_4_train_scaled shape:", f_4_train_scaled.shape)
    print("f_4_val_scaled shape:", f_4_val_scaled.shape)
    print("f_4_test_scaled shape:", f_4_test_scaled.shape)

    ############# 特征5:
    f_5_train = Utility.load_np(data_dir=DATA_DIR, file_name="official/f_5_train.npy")
    f_5_val = Utility.load_np(data_dir=DATA_DIR, file_name="official/f_5_val.npy")
    f_5_test = Utility.load_np(data_dir=DATA_DIR, file_name="official/f_5_test.npy")

    f_train_features_scaler = StandardScaler()
    f_5_train_scaled = f_train_features_scaler.fit_transform(f_5_train)
    f_5_val_scaled = f_train_features_scaler.transform(f_5_val)
    f_5_test_scaled = f_train_features_scaler.transform(f_5_test)

    print("f_5_train_scaled shape:", f_5_train_scaled.shape)
    print("f_5_val_scaled shape:", f_5_val_scaled.shape)
    print("f_5_test_scaled shape:", f_5_test_scaled.shape)

    ############# 特征6:
    f_6_train = Utility.load_np(data_dir=DATA_DIR, file_name="official/f_6_train.npy")
    f_6_val = Utility.load_np(data_dir=DATA_DIR, file_name="official/f_6_val.npy")
    f_6_test = Utility.load_np(data_dir=DATA_DIR, file_name="official/f_6_test.npy")

    f_train_features_scaler = StandardScaler()
    f_6_train_scaled = f_train_features_scaler.fit_transform(f_6_train)
    f_6_val_scaled = f_train_features_scaler.transform(f_6_val)
    f_6_test_scaled = f_train_features_scaler.transform(f_6_test)

    print("f_6_train_scaled shape:", f_6_train_scaled.shape)
    print("f_6_val_scaled shape:", f_6_val_scaled.shape)
    print("f_6_test_scaled shape:", f_6_test_scaled.shape)

    ############# 特征7:
    f_7_train = Utility.load_np(data_dir=DATA_DIR, file_name="official/f_7_train.npy")
    f_7_val = Utility.load_np(data_dir=DATA_DIR, file_name="official/f_7_val.npy")
    f_7_test = Utility.load_np(data_dir=DATA_DIR, file_name="official/f_7_test.npy")

    f_train_features_scaler = StandardScaler()
    f_7_train_scaled = f_train_features_scaler.fit_transform(f_7_train)
    f_7_val_scaled = f_train_features_scaler.transform(f_7_val)
    f_7_test_scaled = f_train_features_scaler.transform(f_7_test)

    print("f_7_train_scaled shape:", f_7_train_scaled.shape)
    print("f_7_val_scaled shape:", f_7_val_scaled.shape)
    print("f_7_test_scaled shape:", f_7_test_scaled.shape)

    ############# 特征8:
    f_8_train = Utility.load_np(data_dir=DATA_DIR, file_name="official/f_8_train.npy")
    f_8_val = Utility.load_np(data_dir=DATA_DIR, file_name="official/f_8_val.npy")
    f_8_test = Utility.load_np(data_dir=DATA_DIR, file_name="official/f_8_test.npy")

    f_train_features_scaler = StandardScaler()
    f_8_train_scaled = f_train_features_scaler.fit_transform(f_8_train)
    f_8_val_scaled = f_train_features_scaler.transform(f_8_val)
    f_8_test_scaled = f_train_features_scaler.transform(f_8_test)

    print("f_8_train_scaled shape:", f_8_train_scaled.shape)
    print("f_8_val_scaled shape:", f_8_val_scaled.shape)
    print("f_8_test_scaled shape:", f_8_test_scaled.shape)

    ############# 特征9:
    f_9_train = Utility.load_np(data_dir=DATA_DIR, file_name="official/f_9_train.npy")
    f_9_val = Utility.load_np(data_dir=DATA_DIR, file_name="official/f_9_val.npy")
    f_9_test = Utility.load_np(data_dir=DATA_DIR, file_name="official/f_9_test.npy")

    f_train_features_scaler = StandardScaler()
    f_9_train_scaled = f_train_features_scaler.fit_transform(f_9_train)
    f_9_val_scaled = f_train_features_scaler.transform(f_9_val)
    f_9_test_scaled = f_train_features_scaler.transform(f_9_test)

    print("f_9_train_scaled shape:", f_9_train_scaled.shape)
    print("f_9_val_scaled shape:", f_9_val_scaled.shape)
    print("f_9_test_scaled shape:", f_9_test_scaled.shape)

    ############# 特征10:
    f_10_train = Utility.load_np(data_dir=DATA_DIR, file_name="official/f_10_train.npy")
    f_10_val = Utility.load_np(data_dir=DATA_DIR, file_name="official/f_10_val.npy")
    f_10_test = Utility.load_np(data_dir=DATA_DIR, file_name="official/f_10_test.npy")

    f_train_features_scaler = StandardScaler()
    f_10_train_scaled = f_train_features_scaler.fit_transform(f_10_train)
    f_10_val_scaled = f_train_features_scaler.transform(f_10_val)
    f_10_test_scaled = f_train_features_scaler.transform(f_10_test)

    print("f_10_train_scaled shape:", f_10_train_scaled.shape)
    print("f_10_val_scaled shape:", f_10_val_scaled.shape)
    print("f_10_test_scaled shape:", f_10_test_scaled.shape)

    #<<<<<<<<<<< Step4: Select and merge traditional features >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>#

    f_train_scaled = np.hstack([f_0_3_train_scaled, f_4_train_scaled, f_5_train_scaled, f_6_train_scaled, f_7_train_scaled, f_8_train_scaled, f_9_train_scaled, f_10_train_scaled])
    f_val_scaled = np.hstack([f_0_3_val_scaled, f_4_val_scaled, f_5_val_scaled, f_6_val_scaled, f_7_val_scaled, f_8_val_scaled, f_9_val_scaled, f_10_val_scaled])
    f_test_scaled = np.hstack([f_0_3_test_scaled, f_4_test_scaled, f_5_test_scaled, f_6_test_scaled, f_7_test_scaled, f_8_test_scaled, f_9_test_scaled, f_10_test_scaled])
    print("f_train_scaled after hstack:", f_train_scaled.shape)
    print("f_val_scaled after hstack:", f_val_scaled.shape)
    print("f_test_scaled after hstack:", f_test_scaled.shape)
    print("切分前传统特征的总维数f_dim:", f_train_scaled.shape[-1])

    # f_train_tmp存储最后选择得到的特征，初始为空
    f_dist = {
        0:(0,10),
        1:(10,30),
        2:(30,90),
        3:(90,98),
        4:(98,138),
        5:(138,186),
        6:(186,202),
        7:(202,251),
        8:(251,277),
        9:(277,295),
        10:(295,310)
    }
    f_train_tmp = np.empty((f_train_scaled.shape[0], 0))
    f_val_tmp = np.empty((f_val_scaled.shape[0], 0))
    f_test_tmp = np.empty((f_test_scaled.shape[0], 0))
    for i in range(0, 11):
        if i in traditional_f_pos:
            print(f"选择的传统特征位置参数traditional_f_pos = {traditional_f_pos}")
            f_train_tmp = np.hstack([f_train_tmp, f_train_scaled[:, f_dist[i][0]:f_dist[i][1]]])
            f_val_tmp = np.hstack([f_val_tmp, f_val_scaled[:, f_dist[i][0]:f_dist[i][1]]])
            f_test_tmp = np.hstack([f_test_tmp, f_test_scaled[:, f_dist[i][0]:f_dist[i][1]]])
        
    f_train_scaled = f_train_tmp
    f_val_scaled = f_val_tmp
    f_test_scaled = f_test_tmp

    print("切分后f_train_scaled shape:", f_train_scaled.shape)
    print("切分后f_val_scaled shape:", f_val_scaled.shape)
    print("切分后f_test_scaled shape:", f_test_scaled.shape)

    args.f_dim = f_train_scaled.shape[-1]
    print("切分后传统特征的总维数f_dim:", args.f_dim)
    #<<<<<<<<<<< Step5: Train model >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>#

    config = Config(args, exp_root, data_obj)
    print(f"Using device: {config.DEVICE}")

    def train_epoch(model, dataloader, loss_fn, optimizer, device):
        """Trains the model for one epoch."""
        model.train()
        total_loss = 0
        pbar = tqdm(dataloader, total=len(dataloader), desc="Training")
        for X, y, f in pbar:
            X, y, f = X.to(device), y.to(device), f.to(device)

            # Forward pass
            output = model(X, f)
            pred_means, pred_sigmas = output[..., :2], output[..., 2:]
            loss = loss_fn(pred_means, pred_sigmas, y)

            # Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        return total_loss / len(dataloader)

    def validate_epoch(model, dataloader, loss_fn, device):
        """Validates the model on the validation/test set."""
        model.eval()
        total_loss = 0
        pbar = tqdm(dataloader, total=len(dataloader), desc="Validating")
        with torch.no_grad():
            for X, y, f in pbar:
                X, y, f = X.to(device), y.to(device), f.to(device)
                output = model(X, f)
                pred_means, pred_sigmas = output[..., :2], output[..., 2:]
                total_loss += loss_fn(pred_means, pred_sigmas, y).item()

        return total_loss / len(dataloader)

    # Image standardization
    from torchvision import transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[means], std=[stds]),
    ])
    print(f"Image stats (from train set): Mean={means}, Std={stds}")

    # Label standardization
    label_scaler = StandardScaler()
    y_train_scaled = label_scaler.fit_transform(y_train)
    y_val_scaled = label_scaler.transform(y_val)
    print(f"Label stats (from train set): Mean={label_scaler.mean_}, Std={np.sqrt(label_scaler.var_)}")

    # Create Datasets and DataLoaders
    train_dataset = CosmologyDataset(
        data=X_train,
        labels=y_train_scaled,
        transform=transform,
        f_traditional=f_train_scaled
    )
    val_dataset = CosmologyDataset(
        data=X_val,
        labels=y_val_scaled,
        transform=transform,
        f_traditional=f_val_scaled
    )

    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False)

    # Initialize the model
    model = ModelDict().get_model(args).to(config.DEVICE)

    USE_PRETRAINED_MODEL = False
    # USE_PRETRAINED_MODEL = True

    if not USE_PRETRAINED_MODEL:
        # Train the model
        loss_fn = KL_div_posterior_loss
        if args.optimizer == 'Adam':
            optimizer = torch.optim.Adam(model.parameters(),
                                        lr=config.LEARNING_RATE,
                                        weight_decay=config.WEIGHT_DECAY)
        else:
            optimizer = torch.optim.AdamW(model.parameters(),
                                        lr=config.LEARNING_RATE,
                                        weight_decay=config.WEIGHT_DECAY)
        if args.scheduler == 'ReduceLROnPlateau':
            scheduler = ReduceLROnPlateau(optimizer,
                                        mode='min',
                                        factor=0.5,
                                        patience=5)
        else:
            scheduler = CosineAnnealingLR(optimizer, T_max=config.EPOCHS, eta_min=config.LEARNING_RATE / 10)

        # Training Loop
        best_val_loss = float('inf')
        start_time = time.time()
        for epoch in range(config.EPOCHS):
            train_loss = train_epoch(model, train_loader, loss_fn, optimizer, config.DEVICE)
            val_loss = validate_epoch(model, val_loader, loss_fn, config.DEVICE)

            scheduler.step(val_loss)
            # scheduler.step()
            logger.info(f"Epoch {epoch + 1}/{config.EPOCHS} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")

            # Save the best model based on validation loss
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), config.MODEL_SAVE_PATH)
                logger.info(f"  -> New best model saved to {config.MODEL_SAVE_PATH}")

        end_time = time.time()
        logger.info(f"\nTraining finished in {(end_time - start_time) / 60:.2f} minutes.")

        model.load_state_dict(torch.load(config.MODEL_SAVE_PATH, weights_only=True))  # Directly load the best model

    else:
        # Check if the pretrained model exists
        if os.path.exists(config.MODEL_SAVE_PATH):
            # If the pretrained model exists, load the model
            model.load_state_dict(torch.load(config.MODEL_SAVE_PATH, weights_only=True))

        else:
            # If the pretrained model doesn't exist, show the warning message
            warning_msg = f"The path of pretrained model doesn't exist"
            warnings.warn(warning_msg)

    #<<<<<<<<<<< Step6: save model output(in train dataset) >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>#

    train_loader_not_shuffle = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=False) 

    train_metrics = evaluate_model(
        model=model,
        data_loader=train_loader_not_shuffle,
        y_true=y_train,
        label_scaler=label_scaler,
        config=config
    )
    logger.info(f"Train averaged score: {np.mean(train_metrics['score'])}")
    logger.info(f"Train averaged error bar: {np.mean(train_metrics['errorbar'], 0)}")
    logger.info(f"Train averaged mse: {train_metrics['mse']}")
    logger.info(f"Train averaged relative l2 error: {train_metrics['relative_l2']}")

    # 将模型在训练集上的mean_pred和errorbar保存下来,json文件
    train_data_save = {"means": train_metrics["mean_pred"].tolist(), "errorbars": train_metrics["errorbar"].tolist()}
    train_save_dir = os.path.join(exp_root, "train_predictions.json")
    import json
    with open(train_save_dir, "w") as f:
        json.dump(train_data_save, f)
    #<<<<<<<<<<< Step7: save model output(in validation dataset) >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>#

    val_metrics = evaluate_model(
        model=model,
        data_loader=val_loader,
        y_true=y_val,
        label_scaler=label_scaler,
        config=config
    )
    logger.info(f"Val averaged score: {np.mean(val_metrics['score'])}")
    logger.info(f"Val averaged error bar: {np.mean(val_metrics['errorbar'], 0)}")
    logger.info(f"Val averaged mse: {val_metrics['mse']}")
    logger.info(f"Val averaged relative l2 error: {val_metrics['relative_l2']}")

    # 将模型在验证集上的mean_pred和errorbar保存下来,json文件
    val_data_save = {"means": val_metrics["mean_pred"].tolist(), "errorbars": val_metrics["errorbar"].tolist()}
    val_save_dir = os.path.join(exp_root, "val_predictions.json")
    import json
    with open(val_save_dir, "w") as f:
        json.dump(val_data_save, f)
    
    #<<<<<<<<<<< Step8: Linear calibration and uncertainty scaling(may not be used) >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>#

    calibration = fit_affine_sigma_calibration(
        y_true=y_train,
        mean_pred=train_metrics['mean_pred'],
        errorbar=train_metrics['errorbar']
    )
    logger.info(
        "Calibration params | slopes: %s | intercepts: %s | sigma_scale: %s",
        calibration['slopes'],
        calibration['intercepts'],
        calibration['sigma_scale']
    )

    train_mean_cal, train_errorbar_cal = apply_affine_sigma_calibration(
        train_metrics['mean_pred'],
        train_metrics['errorbar'],
        calibration,
        enforce_prior=False
    )
    train_metrics_cal = summarize_predictions(y_train, train_mean_cal, train_errorbar_cal)
    logger.info(f"Train averaged score (calibrated): {train_metrics_cal['score']}")
    logger.info(f"Train averaged error bar (calibrated): {np.mean(train_metrics_cal['errorbar'], axis=0)}")
    logger.info(f"Train averaged mse (calibrated): {train_metrics_cal['mse']}")
    logger.info(f"Train averaged relative l2 error (calibrated): {train_metrics_cal['relative_l2']}")

    val_mean_cal, val_errorbar_cal = apply_affine_sigma_calibration(
        val_metrics['mean_pred'],
        val_metrics['errorbar'],
        calibration,
        enforce_prior=False
    )
    val_metrics_cal = summarize_predictions(y_val, val_mean_cal, val_errorbar_cal)
    logger.info(f"Val averaged score (calibrated): {val_metrics_cal['score']}")
    logger.info(f"Val averaged error bar (calibrated): {np.mean(val_metrics_cal['errorbar'], axis=0)}")
    logger.info(f"Val averaged mse (calibrated): {val_metrics_cal['mse']}")
    logger.info(f"Val averaged relative l2 error (calibrated): {val_metrics_cal['relative_l2']}")

    calibration_path = os.path.join(exp_root, "calibration_params.npz")
    np.savez(
        calibration_path,
        slopes=calibration['slopes'],
        intercepts=calibration['intercepts'],
        sigma_scale=calibration['sigma_scale']
    )
    logger.info(f"Calibration parameters saved to {calibration_path}")

    label_scaler_path = os.path.join(exp_root, "label_scaler.npz")
    np.savez(
        label_scaler_path,
        mean=label_scaler.mean_,
        scale=label_scaler.scale_,
        var=label_scaler.var_
    )
    logger.info(f"Label scaler statistics saved to {label_scaler_path}")

    #<<<<<<<<<<< Step9: save model output(in test dataset) >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>#
    # 在测试集上进行推理
    noisy_kappa_test = Utility.load_np(data_dir=DATA_DIR, file_name="noisy_kappa_test.npy")
    Ntest = noisy_kappa_test.shape[0]
    X_test = noisy_kappa_test
    y_test_label = np.zeros((Ntest, 2))
    test_dataset = CosmologyDataset(
        data=X_test,
        labels=y_test_label,
        transform=transform,
        f_traditional=f_test_scaled
    )
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False)
    # 创建一个全0的y_test，因为测试集没有标签
    
    test_metrics = inference_model(
        model=model,
        data_loader=test_loader,
        label_scaler=label_scaler,
        config=config
    )

    # 将模型在测试集上的mean_pred和errorbar保存下来,json文件
    test_data_save = {"means": test_metrics["mean_pred"].tolist(), "errorbars": test_metrics["errorbar"].tolist()}
    test_save_dir = os.path.join(exp_root, "test_predictions.json")
    import json
    with open(test_save_dir, "w") as f:
        json.dump(test_data_save, f)

if __name__ == '__main__':
    args = parse_args()

    seed_everything(42)

    if args.phase == "train":
        main(args)