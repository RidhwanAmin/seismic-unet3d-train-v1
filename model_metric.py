# from sklearn.metrics import mean_squared_error, mean_absolute_error
from skimage.metrics import structural_similarity, peak_signal_noise_ratio, mean_squared_error
import torch
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import zoom
from config import args
try:
    from tensorboardX import SummaryWriter
except ImportError:
    print("Warning: tensorboardX not available. Tensorboard logging disabled.")
    SummaryWriter = None
import time
from torchvision.utils import save_image


def save_img(input, output, comp_B, mask, save_path):
    input = input.detach().cpu().numpy()[0, 0]
    output = output.detach().cpu().numpy()[0, 0]
    mask = mask.detach().cpu().numpy()[0, 0]
    comp_B = comp_B.detach().cpu().numpy()[0, 0]

    # Get dimensions: (T, H, W) = (1000, 64, 64)
    T, H, W = input.shape
    
    # Use middle indices for better visualization
    t_mid = T // 2  # Middle time slice (500)
    h_mid = H // 2  # Middle height slice (32)  
    w_mid = W // 2  # Middle width slice (32)

    # Extract slices - all will be 64x64
    input_tline = input[t_mid, :, :]    # Time slice: (64, 64)
    input_xline = input[:, h_mid, :]    # Height slice: (1000, 64) - needs resizing
    input_iline = input[:, :, w_mid]    # Width slice: (1000, 64) - needs resizing

    output_tline = output[t_mid, :, :]   # Time slice: (64, 64)
    output_xline = output[:, h_mid, :]   # Height slice: (1000, 64)
    output_iline = output[:, :, w_mid]   # Width slice: (1000, 64)

    comp_B_tline = comp_B[t_mid, :, :]   # Time slice: (64, 64)
    comp_B_xline = comp_B[:, h_mid, :]   # Height slice: (1000, 64)
    comp_B_iline = comp_B[:, :, w_mid]   # Width slice: (1000, 64)

    mask_tline = mask[t_mid, :, :]       # Time slice: (64, 64)
    mask_xline = mask[:, h_mid, :]       # Height slice: (1000, 64)
    mask_iline = mask[:, :, w_mid]       # Width slice: (1000, 64)

    # For visualization, resize the 1000x64 slices to 64x64 to match
    from scipy.ndimage import zoom
    
    # Target size for all slices
    target_size = (64, 64)
    
    # Helper function to ensure exact target size
    def resize_to_target(arr, target_size):
        resized = zoom(arr.astype(np.float32), 
                      (target_size[0]/arr.shape[0], target_size[1]/arr.shape[1]), 
                      order=1)
        # Ensure exact dimensions by cropping or padding if necessary
        if resized.shape != target_size:
            # Create output array with exact target size
            result = np.zeros(target_size, dtype=resized.dtype)
            # Copy the resized data, handling potential size mismatches
            h_copy = min(resized.shape[0], target_size[0])
            w_copy = min(resized.shape[1], target_size[1])
            result[:h_copy, :w_copy] = resized[:h_copy, :w_copy]
            return result
        return resized
    
    # Apply consistent resizing
    input_xline = resize_to_target(input_xline, target_size)
    input_iline = resize_to_target(input_iline, target_size)
    output_xline = resize_to_target(output_xline, target_size)
    output_iline = resize_to_target(output_iline, target_size)
    comp_B_xline = resize_to_target(comp_B_xline, target_size)
    comp_B_iline = resize_to_target(comp_B_iline, target_size)
    mask_xline = resize_to_target(mask_xline, target_size)
    mask_iline = resize_to_target(mask_iline, target_size)

    imgs = [input_tline, input_xline, input_iline, output_tline, output_xline, output_iline, mask_tline * input_tline,
            mask_xline * input_xline,
            mask_iline * input_iline, comp_B_tline, comp_B_xline, comp_B_iline]

    for i in range(len(imgs)):
        imgs[i] = plt.get_cmap('seismic')(imgs[i])[:, :, :-1].transpose((2, 0, 1))[None, :, :, :]

    imgs = torch.from_numpy(np.concatenate(imgs, axis=0))
    save_image(imgs, save_path + '_0_.png', nrow=3)
    # ==============================================
    # Last slices
    input_tline = input[-1, :, :]        # Time slice: (64, 64)
    input_xline = input[:, -1, :]        # Height slice: (1000, 64)
    input_iline = input[:, :, -1]        # Width slice: (1000, 64)

    output_tline = output[-1, :, :]      # Time slice: (64, 64)
    output_xline = output[:, -1, :]      # Height slice: (1000, 64)
    output_iline = output[:, :, -1]      # Width slice: (1000, 64)

    comp_B_tline = comp_B[-1, :, :]      # Time slice: (64, 64)
    comp_B_xline = comp_B[:, -1, :]      # Height slice: (1000, 64)
    comp_B_iline = comp_B[:, :, -1]      # Width slice: (1000, 64)

    mask_tline = mask[-1, :, :]          # Time slice: (64, 64)
    mask_xline = mask[:, -1, :]          # Height slice: (1000, 64)
    mask_iline = mask[:, :, -1]          # Width slice: (1000, 64)

    # Resize the 1000x64 slices to 64x64 to match using the helper function
    input_xline = resize_to_target(input_xline, target_size)
    input_iline = resize_to_target(input_iline, target_size)
    output_xline = resize_to_target(output_xline, target_size)
    output_iline = resize_to_target(output_iline, target_size)
    comp_B_xline = resize_to_target(comp_B_xline, target_size)
    comp_B_iline = resize_to_target(comp_B_iline, target_size)
    mask_xline = resize_to_target(mask_xline, target_size)
    mask_iline = resize_to_target(mask_iline, target_size)

    imgs = [input_tline, input_xline, input_iline, output_tline, output_xline, output_iline, mask_tline * input_tline,
            mask_xline * input_xline,
            mask_iline * input_iline, comp_B_tline, comp_B_xline, comp_B_iline]

    for i in range(len(imgs)):
        imgs[i] = plt.get_cmap('seismic')(imgs[i])[:, :, :-1].transpose((2, 0, 1))[None, :, :, :]

    imgs = torch.from_numpy(np.concatenate(imgs, axis=0))
    save_image(imgs, save_path + '-1_.png', nrow=3)

    # Middle slices (already calculated above, reuse the indices)
    input_tline = input[t_mid, :, :]     # Time slice: (64, 64)
    input_xline = input[:, h_mid, :]     # Height slice: (1000, 64)
    input_iline = input[:, :, w_mid]     # Width slice: (1000, 64)

    output_tline = output[t_mid, :, :]   # Time slice: (64, 64)
    output_xline = output[:, h_mid, :]   # Height slice: (1000, 64)
    output_iline = output[:, :, w_mid]   # Width slice: (1000, 64)

    comp_B_tline = comp_B[t_mid, :, :]   # Time slice: (64, 64)
    comp_B_xline = comp_B[:, h_mid, :]   # Height slice: (1000, 64)
    comp_B_iline = comp_B[:, :, w_mid]   # Width slice: (1000, 64)

    mask_tline = mask[t_mid, :, :]       # Time slice: (64, 64)
    mask_xline = mask[:, h_mid, :]       # Height slice: (1000, 64)
    mask_iline = mask[:, :, w_mid]       # Width slice: (1000, 64)

    # Resize the 1000x64 slices to 64x64 to match using the helper function
    input_xline = resize_to_target(input_xline, target_size)
    input_iline = resize_to_target(input_iline, target_size)
    output_xline = resize_to_target(output_xline, target_size)
    output_iline = resize_to_target(output_iline, target_size)
    comp_B_xline = resize_to_target(comp_B_xline, target_size)
    comp_B_iline = resize_to_target(comp_B_iline, target_size)
    mask_xline = resize_to_target(mask_xline, target_size)
    mask_iline = resize_to_target(mask_iline, target_size)

    imgs = [input_tline, input_xline, input_iline, output_tline, output_xline, output_iline, mask_tline * input_tline,
            mask_xline * input_xline,
            mask_iline * input_iline, comp_B_tline, comp_B_xline, comp_B_iline]

    for i in range(len(imgs)):
        imgs[i] = plt.get_cmap('seismic')(imgs[i])[:, :, :-1].transpose((2, 0, 1))[None, :, :, :]

    imgs = torch.from_numpy(np.concatenate(imgs, axis=0))
    save_image(imgs, save_path + '_mid_.png', nrow=3)



class lossState_1():
    def __init__(self, print_freq):
        self.print_frep = print_freq
        self.g_gan_loss_3d = []
        self.d_loss_3d = []
        self.tce_loss = []
        self.g_gan_loss_2d = []
        self.d_loss_2d_t = []
        self.d_loss_2d_ix = []
        self.start_time = time.time()

    def update(self, g_gan_loss_3d, d_loss_3d, tce_loss, g_gan_loss_2d, d_loss_2d_t, d_loss_2d_ix, idx):
        self.g_gan_loss_3d.append(g_gan_loss_3d)
        self.d_loss_3d.append(d_loss_3d)
        self.tce_loss.append(tce_loss)
        self.g_gan_loss_2d.append(g_gan_loss_2d)
        self.d_loss_2d_t.append(d_loss_2d_t)
        self.d_loss_2d_ix.append(d_loss_2d_ix)

        if idx % self.print_frep == 0:
            g_gan_loss_3d = np.mean(self.g_gan_loss_3d)
            d_loss_3d = np.mean(self.d_loss_3d)
            tce_loss = np.mean(self.tce_loss)
            g_gan_loss_2d = np.mean(self.g_gan_loss_2d)
            d_loss_2d_t = np.mean(self.d_loss_2d_t)
            d_loss_2d_ix = np.mean(self.d_loss_2d_ix)

            print("==================Iteration:%d, time taken: %.2f===================" % (
                idx, time.time() - self.start_time))
            print("g_gan_loss_3d:%.4f, g_gan_loss_2d:%.4f, tce_loss:%.4f" % (
                g_gan_loss_3d, g_gan_loss_2d, tce_loss))
            print("d_loss_3d:%.4f, d_loss_2d_t:%.4f, d_loss_2d_ix:%.4f" % (
                d_loss_3d, d_loss_2d_t, d_loss_2d_ix))
            print('=====================================================================')

            self.start_time = time.time()
            self.g_gan_loss_3d = []
            self.d_loss_3d = []
            self.tce_loss = []
            self.g_gan_loss_2d = []
            self.d_loss_2d_t = []
            self.d_loss_2d_ix = []


class lossState():
    def __init__(self, print_freq):
        self.print_frep = print_freq
        self.g_gan_loss_3d = []
        self.d_loss_3d = []
        self.tce_loss = []
        self.g_gan_loss_2d = []
        self.d_loss_2d_ix = []
        self.start_time = time.time()

    def update(self, g_gan_loss_3d, d_loss_3d, tce_loss, g_gan_loss_2d, d_loss_2d_ix, idx):
        self.g_gan_loss_3d.append(g_gan_loss_3d)
        self.d_loss_3d.append(d_loss_3d)
        self.tce_loss.append(tce_loss)
        self.g_gan_loss_2d.append(g_gan_loss_2d)
        self.d_loss_2d_ix.append(d_loss_2d_ix)

        if idx % self.print_frep == 0:
            g_gan_loss_3d = np.mean(self.g_gan_loss_3d)
            d_loss_3d = np.mean(self.d_loss_3d)
            tce_loss = np.mean(self.tce_loss)
            g_gan_loss_2d = np.mean(self.g_gan_loss_2d)
            d_loss_2d_ix = np.mean(self.d_loss_2d_ix)

            print("==================Iteration:%d, time taken: %.2f===================" % (
                idx, time.time() - self.start_time))
            print("g_gan_loss_3d:%.4f, g_gan_loss_2d:%.4f, tce_loss:%.4f" % (
                g_gan_loss_3d, g_gan_loss_2d, tce_loss))
            print("d_loss_3d:%.4f, d_loss_2d_ix:%.4f" % (
                d_loss_3d, d_loss_2d_ix))
            print('=====================================================================')

            self.start_time = time.time()
            self.g_gan_loss_3d = []
            self.d_loss_3d = []
            self.tce_loss = []
            self.g_gan_loss_2d = []
            self.d_loss_2d_ix = []
