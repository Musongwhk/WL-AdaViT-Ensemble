import os
import json
import time
import zipfile
import datetime
import numpy as np
import matplotlib.pyplot as plt
import torch

class Utility:
    @staticmethod
    def add_noise(data, mask, ng, pixel_size=2., seed=None):
        """
        Add noise to a noiseless convergence map.

        Parameters
        ----------
        data : np.array
            Noiseless convergence maps.
        mask : np.array
            Binary mask map.
        ng : float
            Number of galaxies per arcmin². This determines the noise level; a larger number means smaller noise.
        pixel_size : float, optional
            Pixel size in arcminutes (default is 2.0).
        """

        if seed:
            rng = np.random.default_rng(seed)
            noise = rng.standard_normal(data.shape)  # 等价于 randn
        else:
            noise = np.random.randn(*data.shape)
        return data + noise * 0.4 / (2 * ng * pixel_size ** 2) ** 0.5 * mask

    @staticmethod
    def add_noise_torch(data, mask, ng, pixel_size=2., seed=None):
        generator = None
        if seed is not None:
            generator = torch.Generator(device=data.device).manual_seed(seed)

        noise = torch.randn(data.size(),
                            dtype=data.dtype,
                            device=data.device,
                            generator=generator).to(data.device)

        amp = 0.4 / (2.0 * ng * pixel_size ** 2) ** 0.5
        
        return data + noise * amp * mask

    @staticmethod
    def load_np(data_dir, file_name):
        file_path = os.path.join(data_dir, file_name)
        return np.load(file_path)
    # def load_np(data_dir, file_name, mmap_mode=None):
    #     file_path = os.path.join(data_dir, file_name)
    #     return np.load(file_path, mmap_mode=mmap_mode)  # 添加 mmap_mode='r'

    @staticmethod
    def save_np(data_dir, file_name, data):
        file_path = os.path.join(data_dir, file_name)
        np.save(file_path, data)

    @staticmethod
    def save_json_zip(submission_dir, json_file_name, zip_file_name, data):
        """
        Save a dictionary with 'means' and 'errorbars' into a JSON file,
        then compress it into a ZIP file inside submission_dir.

        Parameters
        ----------
        submission_dir : str
            Path to the directory where the ZIP file will be saved.
        file_name : str
            Name of the ZIP file (without extension).
        data : dict
            Dictionary with keys 'means' and 'errorbars'.

        Returns
        -------
        str
            Path to the created ZIP file.
        """
        os.makedirs(submission_dir, exist_ok=True)

        json_path = os.path.join(submission_dir, json_file_name)

        # Save JSON file
        with open(json_path, "w") as f:
            json.dump(data, f)

        # Path to ZIP
        zip_path = os.path.join(submission_dir, zip_file_name)

        # Create ZIP containing only the JSON
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(json_path, arcname=json_file_name)

        # Remove the standalone JSON after zipping
        os.remove(json_path)

        return zip_path


class Data:
    def __init__(self, data_dir, USE_PUBLIC_DATASET):
        self.USE_PUBLIC_DATASET = USE_PUBLIC_DATASET
        self.data_dir = data_dir
        self.mask_file = 'WIDE12H_bin2_2arcmin_mask.npy'
        self.viz_label_file = 'label.npy'
        if self.USE_PUBLIC_DATASET:
            self.kappa_file = 'WIDE12H_bin2_2arcmin_kappa.npy'
            self.label_file = self.viz_label_file
            self.Ncosmo = 101  # Number of cosmologies in the entire training data
            self.Nsys = 256  # Number of systematic realizations in the entire training data
            self.test_kappa_file = 'WIDE12H_bin2_2arcmin_kappa_noisy_test.npy'
            self.Ntest = 4000  # Number of instances in the test data
        else:
            self.kappa_file = 'sampled_WIDE12H_bin2_2arcmin_kappa.npy'
            self.label_file = 'sampled_label.npy'
            self.Ncosmo = 3  # Number of cosmologies in the sampled training data
            self.Nsys = 20  # Number of systematic realizations in the sampled training data
            self.test_kappa_file = 'sampled_WIDE12H_bin2_2arcmin_kappa_noisy_test.npy'
            self.Ntest = 3  # Number of instances in the sampled test data

        self.shape = [1424, 176]  # dimensions of each map
        self.pixelsize_arcmin = 2  # pixel size in arcmin
        self.pixelsize_radian = self.pixelsize_arcmin / 60 / 180 * np.pi  # pixel size in radian
        self.ng = 30  # galaxy number density. This determines the noise level of the experiment. Do not change this number.

        self.mask = Utility.load_np(data_dir=self.data_dir,
                                    file_name=self.mask_file)

    def load_train_data(self):
        self.mask = Utility.load_np(data_dir=self.data_dir,
                                    file_name=self.mask_file)  # A binary map that shows which parts of the sky are observed and which areas are blocked
        self.kappa = np.zeros((self.Ncosmo, self.Nsys, *self.shape), dtype=np.float16)
        self.kappa[:, :, self.mask] = Utility.load_np(data_dir=self.data_dir,
                                                      file_name=self.kappa_file)  # Training convergence maps
        self.label = Utility.load_np(data_dir=self.data_dir,
                                     file_name=self.label_file)  # Training labels (cosmological and physical paramameters) of each training map
        self.viz_label = Utility.load_np(data_dir=self.data_dir,
                                         file_name=self.viz_label_file)  # For visualization of parameter distributions

    def load_test_data(self):
        self.kappa_test = np.zeros((self.Ntest, *self.shape), dtype=np.float16)
        self.kappa_test[:, self.mask] = Utility.load_np(data_dir=self.data_dir,
                                                        file_name=self.test_kappa_file)  # Test noisy convergence maps


class Visualization:

    @staticmethod
    def plot_mask(mask):
        plt.figure(figsize=(30, 100))
        plt.imshow(mask.T)
        plt.show()

    @staticmethod
    def plot_noiseless_training_convergence_map(kappa):
        plt.figure(figsize=(30, 100))
        plt.imshow(kappa[0, 0].T, vmin=-0.02, vmax=0.07)
        plt.show()
        # plt.savefig("./visualize/noiseless_training_convergence_map_normed.png")
        # plt.close()

    @staticmethod
    def plot_noisy_training_convergence_map(kappa, mask, pixelsize_arcmin, ng):
        plt.figure(figsize=(30, 100))
        plt.imshow(Utility.add_noise(kappa[0, 0], mask, ng, pixelsize_arcmin).T, vmin=-0.02, vmax=0.07)
        plt.show()

    @staticmethod
    def plot_cosmological_parameters_OmegaM_S8(label):
        plt.scatter(label[:, 0, 0], label[:, 0, 1])
        plt.xlabel(r'$\Omega_m$')
        plt.ylabel(r'$S_8$')
        plt.show()

    @staticmethod
    def plot_baryonic_physics_parameters(label):
        plt.scatter(label[0, :, 2], label[0, :, 3])
        plt.xlabel(r'$T_{\mathrm{AGN}}$')
        plt.ylabel(r'$f_0$')
        plt.show()

    @staticmethod
    def plot_photometric_redshift_uncertainty_parameters(label):
        plt.hist(label[0, :, 4], bins=20)
        plt.xlabel(r'$\Delta z$')
        plt.show()


class Score:
    @staticmethod
    def _score_phase1(true_cosmo, infer_cosmo, errorbar):
        """
        Computes the log-likelihood score for Phase 1 based on predicted cosmological parameters.

        Parameters
        ----------
        true_cosmo : np.ndarray
            Array of true cosmological parameters (shape: [n_samples, n_params]).
        infer_cosmo : np.ndarray
            Array of inferred cosmological parameters from the model (same shape as true_cosmo).
        errorbar : np.ndarray
            Array of standard deviations (uncertainties) for each inferred parameter
            (same shape as true_cosmo).

        Returns
        -------
        np.ndarray
            Array of scores for each sample (shape: [n_samples]).
        """

        sq_error = (true_cosmo - infer_cosmo) ** 2
        scale_factor = 1000  # This is a constant that scales the error term.
        score = - np.sum(sq_error / errorbar ** 2 + np.log(errorbar ** 2) + scale_factor * sq_error, 1)
        score = np.mean(score)
        if score >= -10 ** 6:  # Set a minimum of the score (to properly display on Codabench)
            return score
        else:
            return -10 ** 6

def get_model_parameters_num(model):
    model_parameters = filter(lambda p: p.requires_grad, model.parameters())
    num_params = sum([np.prod(p.size()) for p in model_parameters])
    # print(f'\nThe model has {num_params} params \n')
    return num_params

class Score:
    @staticmethod
    def _score_phase1(true_cosmo, infer_cosmo, errorbar):

        sq_error = (true_cosmo - infer_cosmo) ** 2
        scale_factor = 1000  # This is a constant that scales the error term.
        score = - np.sum(sq_error / errorbar ** 2 + np.log(errorbar ** 2) + scale_factor * sq_error, 1)
        score = np.mean(score)
        if score >= -10 ** 6:  # Set a minimum of the score (to properly display on Codabench)
            return score
        else:
            return -10 ** 6