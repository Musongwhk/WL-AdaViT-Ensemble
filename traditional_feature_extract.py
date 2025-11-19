import argparse
import os
import time
import numpy as np
from tqdm import tqdm
from utils.utils import Utility, Data
from utils.functions import seed_everything
from utils.traditional_method import (
    power_spectrum, compute_peak_counts, compute_MFs, extract_stats,
    extract_multiscale_moments, extract_starlet_with_lenspack,
    extract_aperture_mass_with_lenspack, extract_pdf_features,
    extract_gradient_curvature_stats, extract_entropy_information_theory,
    extract_spatial_autocorrelation_fast
)


def extract_main_traditional_features(X, data_obj, l_edge, k_edge, us):
    """Extract traditional features (0-3): PSA, peak, MF, stats"""
    f_psa, f_peak, f_mf, f_stats = [], [], [], []
    for x in tqdm(X, desc="Extracting traditional features"):
        _, psa = power_spectrum(x, data_obj.pixelsize_radian, l_edge)
        peak = compute_peak_counts(x, k_edge, data_obj.mask)
        mf = compute_MFs(x, us, data_obj.mask)
        stats = extract_stats(x)
        f_psa.append(psa)
        f_peak.append(peak)
        f_mf.append(mf)
        f_stats.append(stats)
    
    f_psa = np.stack(f_psa, axis=0)
    f_peak = np.stack(f_peak, axis=0)
    f_mf = np.stack(f_mf, axis=0)
    f_stats = np.stack(f_stats, axis=0)
    
    return np.hstack([f_psa, f_peak, f_mf, f_stats])


def process_dataset(X_train, X_val, X_test, data_obj, l_edge, k_edge, us):
    """Process all datasets and extract all features"""
    
    # Feature extraction functions mapping
    feature_extractors = [
        ("f_0_3", lambda X: extract_main_traditional_features(X, data_obj, l_edge, k_edge, us)),
        ("f_4", extract_multiscale_moments),
        ("f_5", extract_starlet_with_lenspack),
        ("f_6", extract_aperture_mass_with_lenspack),
        ("f_7", extract_pdf_features),
        ("f_8", extract_gradient_curvature_stats),
        ("f_9", extract_entropy_information_theory),
        ("f_10", extract_spatial_autocorrelation_fast),
    ]
    
    datasets = {
        'train': X_train,
        'val': X_val,
        'test': X_test
    }
    
    for feature_name, extractor in feature_extractors:
        print(f"\n{'='*60}")
        print(f"Extracting {feature_name} features...")
        print(f"{'='*60}")
        
        for dataset_name, X in datasets.items():
            print(f"\nProcessing {dataset_name} set ({len(X)} samples)...")
            features = extractor(X)
            print(f"  Shape: {features.shape}")
            
            # Save features
            output_path = f"official/{feature_name}_{dataset_name}.npy"  # replace this with your own path
            Utility.save_np(data_obj.data_dir, output_path, features)
            print(f"  Saved to: {os.path.join(data_obj.data_dir, output_path)}")


def main():
    # Step 1: Setup
    parser = argparse.ArgumentParser(description="Extract traditional features.")

    parser.add_argument("--data_dir", type=str, help="Directory where your data is stored")
    args = parser.parse_args()

    root_dir = os.getcwd()
    print("Root directory is", root_dir)

    # Step 2: Data Loading
    USE_PUBLIC_DATASET = True
    DATA_DIR = args.data_dir

    # Initialize Data class
    data_obj = Data(data_dir=DATA_DIR, USE_PUBLIC_DATASET=USE_PUBLIC_DATASET)
    # data_obj.load_train_data()
    # data_obj.load_test_data()

    print("Loading split training and validation data...")
    start_time = time.time()
    
    noisy_kappa_train = Utility.load_np(DATA_DIR, "noisy_kappa_train.npy")
    noisy_kappa_val = Utility.load_np(DATA_DIR, "noisy_kappa_val.npy")
    noisy_kappa_test = Utility.load_np(DATA_DIR, "noisy_kappa_test.npy")
    
    print("Data loading completed.")
    end_time = time.time()
    print(f"Time taken to load data: {end_time - start_time:.2f} seconds.")

    # Prepare labels and features
    Ntrain = noisy_kappa_train.shape[0] * noisy_kappa_train.shape[1]
    Nval = noisy_kappa_val.shape[0] * noisy_kappa_val.shape[1]

    X_train = noisy_kappa_train.reshape(Ntrain, *data_obj.shape)
    X_val = noisy_kappa_val.reshape(Nval, *data_obj.shape)
    X_test = noisy_kappa_test.astype(np.float32)

    print(f"X_train shape: {X_train.shape}")
    print(f"X_val shape: {X_val.shape}")
    print(f"X_test shape: {X_test.shape}")

    # Feature extraction parameters
    l_edge = np.logspace(2, 4, 11)
    k_edge = np.linspace(-0.03, 0.19, 21)
    us = np.linspace(-0.03, 0.19, 20)

    # Process all datasets
    process_dataset(X_train, X_val, X_test, data_obj, l_edge, k_edge, us)

    print("\n" + "="*60)
    print("All features extracted and saved successfully!")
    print("="*60)


if __name__ == '__main__':
    seed_everything(42)
    main()