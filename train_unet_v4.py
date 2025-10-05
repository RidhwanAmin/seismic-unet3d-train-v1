# %% [markdown]
# # 🚨 **IMPORTANT: Restart Kernel and Run All Cells Below** 🚨
# 
# **The CUDA environment needs to be properly initialized. Please:**
# 1. **Restart the kernel** (Kernel → Restart)
# 2. **Run all cells in order** from Cell 1 to avoid CUDA initialization conflicts
# 
# This will ensure `CUDA_VISIBLE_DEVICES=2` is set before PyTorch initializes CUDA.
# **Note:** This configuration uses GPU device 2 (the third GPU).

# %%
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1" 
os.environ["WORLD_SIZE"] = "1"
import torch

# Optimize for A100 Tensor Cores
# 'medium' provides good balance between speed and precision
# Use 'high' for maximum performance if you can accept slightly lower precision
torch.set_float32_matmul_precision('medium')
print("✅ Set float32 matmul precision to 'medium' for Tensor Core optimization")

# %%

import torch
import os
import sys
# Add parent directory to path for imports
current_dir = os.getcwd()
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)


# %%
# Create UNet trainer with visualization capabilities
# First, we need to handle the argparse issue in config.py when running in Jupyter
import sys
import argparse
from argparse import Namespace
train_path='/raid/ridhwan/synthoseis/output/version1_synthetic_100Samples_Sythentic',
# Create default arguments that match config.py structure
default_args = Namespace(
    print_freq=10,
    Gbase=48,
    Dbase=64,
    G_lr=0.0001,
    D_lr=0.0004,
    Adam_beta=(0., 0.9),
    advfun='lsgan',
    sample_slices=8,
    n_threads=10,
    batch_size=1,
    train_path=train_path,
    restore='logs/unet3d/version_4/checkpoints/epoch=165-step=63065.ckpt',
    data_shape=(1009,64,64),
    ema_model=True
)

# Temporarily patch sys.argv to avoid argparse conflicts
original_argv = sys.argv.copy()
sys.argv = ['jupyter_notebook']  # Clean argv for argparse

try:
    from modelGAN_KIV import modelGANTrainer
    trainer = modelGANTrainer(cfg=default_args)
    print("✅ Successfully created modelGANTrainer with default configuration")
finally:
    # Restore original argv
    sys.argv = original_argv

# %%
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# %%
# Memory-efficient data loading with effective batch size 4
from dataset import create_data_splits
data_path = '/raid/ridhwan/synthoseis/output/version1_synthetic_100Samples_Sythentic'
train_files, test_files = create_data_splits(data_dir=data_path)


# Use physical batch size that fits in memory
physical_batch_size = 1  # What actually fits in GPU memory

from dataset_fixed import PairedImagesDataModule_Fixed, create_data_splits

# Set reasonable number of workers (4-8 is typically optimal)
num_workers = min(os.cpu_count() // 2, 8)  # Use half of available CPUs, max 8
print(f"Using {num_workers} workers for data loading")

data_module = PairedImagesDataModule_Fixed(
    train_files, 
    test_files, 
    batch_size=physical_batch_size, #4,
    transform=True,
    num_workers=num_workers  # Add num_workers parameter
)
data_module.setup()

train_loader_efficient = data_module.train_dataloader()
test_loader_efficient = data_module.test_dataloader()



# Calculate effective batch size using gradient accumulation
physical_batch_size = 1  # What fits in GPU memory
desired_batch_size = 4   # What you want for training
accumulate_grad_batches = desired_batch_size // physical_batch_size


import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger

logger = TensorBoardLogger("logs/", name="unet3d")

# Fix CUDA device configuration
if torch.cuda.is_available():
    # Explicitly set to use only device 2 (third GPU)
    accelerator = "gpu"
    devices = [0]  # Use GPU 2 (appears as device 0 due to CUDA_VISIBLE_DEVICES=2)
    print(f"🎯 Using GPU device 2, total available: {torch.cuda.device_count()}")
else:
    accelerator = "cpu"
    devices = "auto"
    print("🖥️  Using CPU")

trainer_efficient = pl.Trainer(
    accelerator=accelerator,
    devices=devices,  # Explicitly specify device 0
    max_epochs=1001,
    check_val_every_n_epoch=1,  # Run validation every epoch to see plots
    limit_val_batches=1,

    # Memory optimization settings
    #accumulate_grad_batches=accumulate_grad_batches,  # Accumulate gradients over 4 batches
    #precision="16-mixed",  # Use the recommended format instead of just 16
    
    # Additional memory optimizations
    enable_checkpointing=True,  # Use gradient checkpointing
    strategy="auto",  # Automatic strategy selection
    
    # Logging and checkpointing
    log_every_n_steps=1,
    enable_progress_bar=True,
    logger=logger
)



# Additional memory optimizations
if torch.cuda.is_available():
    torch.cuda.empty_cache()  # Clear GPU cache

trainer.set_transformer(data_module.global_transformer)

trainer_efficient.fit(trainer, train_loader_efficient, test_loader_efficient)

# %%
import pickle

# obj0, obj1, obj2 are
#  created here...

# Saving the objects:
f = open('efficient_trainer_v4.pkl', 'wb')  # Python 3: open(..., 'wb')
pickle.dump([test_loader_efficient, trainer_efficient], f)

# %% [markdown]
# ## Fixed Validation Plotting
# 
# The validation plotting has been fixed to:
# 1. ✅ Use proper indexing for matplotlib subplots (`axes[0]`, `axes[1]`, `axes[2]` instead of `axes[0,0]`)
# 2. ✅ Show denormalized data in proper seismic ranges
# 3. ✅ Include proper plot titles and layout
# 4. ✅ Handle memory cleanup with `plt.close()`
# 
# Now the validation plots should display correctly with proper seismic data ranges!

# %% [markdown]
# ## ✅ Fixed Image Saving Dimension Mismatch
# 
# **Problem Fixed:** The image saving function was causing concatenation errors due to dimension mismatches when resizing seismic slices.
# 
# **Root Cause:** When resizing 1000×64 slices to 64×64 using `scipy.ndimage.zoom`, floating-point precision issues could result in dimensions like 65×64 instead of exactly 64×64.
# 
# **Solution Applied:**
# - Added a robust `resize_to_target()` helper function that ensures exact target dimensions
# - Handles any size mismatches by cropping or zero-padding as needed
# - All image slices now have guaranteed consistent 64×64 dimensions before concatenation
# 
# **Result:** Training can now save visualization images without the dimension mismatch error.
# 
# ---


