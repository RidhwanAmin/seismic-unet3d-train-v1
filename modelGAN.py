import os
import random
from argparse import Namespace

import torch
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
import torch.nn as nn 
import pytorch_lightning as pl

from config import args  # args should be an argparse.Namespace or similar
from modules.G_Net import G_Net
from modules.D_Net import D_Net2d, D_Net3d, AdversarialLoss, TCE_loss
from model_metric import lossState, save_img
from plot_visualize import plot_composed_image, plot_validation_results

def get_2d_slice(gt_seis, fake_seis, sample_slices=args.sample_slices):
    """Extract 2D slices from 3D seismic data for 2D discriminators"""
    B, C, T, I, X = gt_seis.shape
    
    # Ensure we don't sample more slices than available
    sample_slices = min(sample_slices, T)
    sample_slices_i = min(int(sample_slices / 2), I)
    sample_slices_x = min(int(sample_slices / 2), X)
    
    sample_slices_t = random.sample(range(T), sample_slices)
    sample_slices_i_idx = random.sample(range(I), sample_slices_i)
    sample_slices_x_idx = random.sample(range(X), sample_slices_x)

    # Time slices
    gt_seis_slice_t = gt_seis[:, :, sample_slices_t].permute((0, 2, 1, 3, 4)).reshape(-1, C, I, X)
    fake_seis_slice_t = fake_seis[:, :, sample_slices_t].permute((0, 2, 1, 3, 4)).reshape(-1, C, I, X)
    
    # Inline and crossline slices
    gt_seis_slice_i = gt_seis[:, :, :, sample_slices_i_idx].permute((0, 3, 1, 2, 4)).reshape(-1, C, T, X)
    gt_seis_slice_x = gt_seis[:, :, :, :, sample_slices_x_idx].permute((0, 4, 1, 2, 3)).reshape(-1, C, T, I)
    gt_seis_slice_ix = torch.cat([gt_seis_slice_i, gt_seis_slice_x], dim=0)

    fake_seis_slice_i = fake_seis[:, :, :, sample_slices_i_idx].permute((0, 3, 1, 2, 4)).reshape(-1, C, T, X)
    fake_seis_slice_x = fake_seis[:, :, :, :, sample_slices_x_idx].permute((0, 4, 1, 2, 3)).reshape(-1, C, T, I)
    fake_seis_slice_ix = torch.cat([fake_seis_slice_i, fake_seis_slice_x], dim=0)

    return gt_seis_slice_t, gt_seis_slice_ix, fake_seis_slice_t, fake_seis_slice_ix


class modelGANTrainer(pl.LightningModule):
    def __init__(self, cfg: Namespace = args):
        super().__init__()
        # Save hyperparams for checkpointing/CLI visibility
        self.save_hyperparameters(vars(cfg) if isinstance(cfg, Namespace) else cfg)

        # Models
        self.G_model = G_Net(cfg.Gbase)
        self.D_model3d = D_Net3d(base=cfg.Dbase)
        self.D_model2d_ix = D_Net2d(base=cfg.Dbase)
        # self.D_model2d_t = D_Net2d(base=cfg.Dbase)

        # Losses and hyperparams
        self.advloss = AdversarialLoss(cfg.advfun, target_real_label=1.0, target_fake_label=0.0)
        self.tce_loss = TCE_loss()
        self.cfg = cfg

        # For manual optimization with mixed precision
        self.automatic_optimization = False
        # Initialize GradScaler correctly. Enable it only when CUDA is available to avoid
        # internal _scale being None or incorrect initialization when running on CPU
        try:
            self.scaler = GradScaler("cuda", enabled=torch.cuda.is_available())
        except TypeError:
            # Older/newer GradScaler signatures may not accept 'enabled'; fall back to default
            self.scaler = GradScaler("cuda")

        # Helper for printing losses (keeps original behavior)
        self.loss_state = lossState(print_freq=cfg.print_freq)
        self.loss = nn.MSELoss()

        # Optional restore load (will be applied in on_fit_start so Lightning's device placement is done)
        self._restore_path = cfg.restore if hasattr(cfg, "restore") else None

        # Ensure output directories exist
        os.makedirs("output", exist_ok=True)
        os.makedirs("checkpoint", exist_ok=True)

    def forward(self, x):
        return self.G_model(x)

    def _maybe_backward_and_step(self, loss, optimizer):
        """
        Helper to perform backward and optimizer step that is safe whether
        GradScaler is enabled or not. Falls back to unscaled optimizer.step()
        if scaler.step raises due to missing internal scale.
        """
        # Backward + step with AMP scaler if enabled
        scaler_enabled = False
        try:
            scaler_enabled = bool(self.scaler.is_enabled())
        except Exception:
            # Older/newer scaler may not have is_enabled; try 'enabled' attribute
            scaler_enabled = bool(getattr(self.scaler, 'enabled', False))

        if scaler_enabled:
            # Note: expect optimizer.zero_grad() to have been called by caller
            self.scaler.scale(loss).backward(retain_graph=True)
            try:
                self.scaler.step(optimizer)
            except Exception as e:
                # If scaler failed (e.g. _scale is None), fallback to direct step
                optimizer.step()
        else:
            loss.backward(retain_graph=True)
            optimizer.step()

    def on_fit_start(self):
        # If a restore checkpoint path was provided, load state dicts into submodules
        if self._restore_path is not None and os.path.isfile(self._restore_path):
            ckpt = torch.load(self._restore_path, map_location=lambda storage, loc: storage)
            # ckpt might be a Lightning checkpoint or original dict; handle original dict structure from train.py
            # Expect keys like 'G_model', 'D_model3d', etc.
            # if all(k in ckpt for k in ("G_model", "D_model3d", "D_model2d_ix", "D_model2d_t")):
            if all(k in ckpt for k in ("G_model", "D_model3d", "D_model2d_ix")):
                self.G_model.load_state_dict(ckpt["G_model"])
                self.D_model3d.load_state_dict(ckpt["D_model3d"])
                self.D_model2d_ix.load_state_dict(ckpt["D_model2d_ix"])
                #self.D_model2d_t.load_state_dict(ckpt["D_model2d_t"])
                # Optimizer states are not restored here because Lightning handles optimizer checkpointing separately.
                self.print(f"Restored models from {self._restore_path}")
            else:
                # Try to load as Lightning checkpoint
                try:
                    self.print(f"Loading Lightning checkpoint {self._restore_path}")
                    loaded = torch.load(self._restore_path, map_location=lambda storage, loc: storage)
                    state_dict = loaded.get("state_dict", None)
                    if state_dict:
                        # state_dict keys for modules are prefixed by module name in Lightning; attempt to load
                        # Try to extract sub-keys for our submodules
                        # This is best-effort; otherwise skip
                        self.print("Loaded Lightning checkpoint; not attempting to map optimizer states.")
                except Exception as e:
                    self.print(f"Could not restore checkpoint: {e}")

    def configure_optimizers(self):
        cfg = self.cfg
        optm_G = torch.optim.Adam(self.G_model.parameters(), lr=cfg.G_lr, betas=cfg.Adam_beta)
        optm_D3D = torch.optim.Adam(self.D_model3d.parameters(), lr=cfg.D_lr, betas=cfg.Adam_beta)
        optm_D2Dix = torch.optim.Adam(self.D_model2d_ix.parameters(), lr=cfg.D_lr, betas=cfg.Adam_beta)
        # optm_D2Dt = torch.optim.Adam(self.D_model2d_t.parameters(), lr=cfg.D_lr, betas=cfg.Adam_beta)

        # return [optm_G, optm_D3D, optm_D2Dix, optm_D2Dt]
        return [optm_G, optm_D3D, optm_D2Dix]

    def training_step(self, batch, batch_idx):
        # Manual optimization to preserve original update order and grad scaling
        # optm_G, optm_D3D, optm_D2Dix, optm_D2Dt = self.optimizers()
        optm_G, optm_D3D, optm_D2Dix = self.optimizers()
        masks, gt_seis, _ = batch
        masks, gt_seis = masks.to(self.device), gt_seis.to(self.device)
        masked_seis = gt_seis * masks

        # ----------------- Train G -----------------
        with autocast("cuda",enabled=torch.cuda.is_available()):
            fake_seis = self.G_model(masked_seis)
            # gt_seis_slice_t, gt_seis_slice_ix, fake_seis_slice_t, fake_seis_slice_ix = get_2d_slice(gt_seis, fake_seis)
            _, gt_seis_slice_ix, _, fake_seis_slice_ix = get_2d_slice(gt_seis, fake_seis)

            g_fake3d = self.D_model3d(fake_seis)
            g_fake2d_ix = self.D_model2d_ix(fake_seis_slice_ix)
            # g_fake2d_t = self.D_model2d_t(fake_seis_slice_t)

            g_gan_loss_3d = self.advloss(g_fake3d, True, False)
            #g_gan_loss_2d = (self.advloss(g_fake2d_ix, True, False) + self.advloss(g_fake2d_t, True, False)) / 2
            g_gan_loss_2d = self.advloss(g_fake2d_ix, True, False)
            tce_loss = self.tce_loss(fake_seis, gt_seis)

            g_gan_loss_3d, g_gan_loss_2d, tce_loss = g_gan_loss_3d.mean(), g_gan_loss_2d.mean(), tce_loss.mean()
            g_loss = g_gan_loss_3d * 0.75 + g_gan_loss_2d * 0.25 + tce_loss * 40

        optm_G.zero_grad()
        # Use helper that handles scaler-enabled or not
        try:
            self.scaler.scale(g_loss).backward(retain_graph=True)
            try:
                self.scaler.step(optm_G)
            except Exception:
                optm_G.step()
        except Exception:
            # Fallback if scaler doesn't support scale/backward
            g_loss.backward(retain_graph=True)
            optm_G.step()

        # ----------------- Train 3D D -----------------
        with autocast("cuda", enabled=torch.cuda.is_available()):
            d_real3d = self.D_model3d(gt_seis.detach())
            d_fake3d = self.D_model3d(fake_seis.detach())
            d_loss_3d = (self.advloss(d_real3d, True, True) + self.advloss(d_fake3d, False, True)).mean() / 2
        optm_D3D.zero_grad()
        try:
            self.scaler.scale(d_loss_3d).backward(retain_graph=True)
            try:
                self.scaler.step(optm_D3D)
            except Exception:
                optm_D3D.step()
        except Exception:
            d_loss_3d.backward(retain_graph=True)
            optm_D3D.step()

        # ----------------- Train 2D tline D -----------------
        # with autocast("cuda",enabled=torch.cuda.is_available()):
        #     d_real2d_t = self.D_model2d_t(gt_seis_slice_t.detach())
        #     d_fake2d_t = self.D_model2d_t(fake_seis_slice_t.detach())
        #     d_loss_2d_t = (self.advloss(d_real2d_t, True, True) + self.advloss(d_fake2d_t, False, True)).mean() / 2
            
        # optm_D2Dt.zero_grad()
        # try:
        #     self.scaler.scale(d_loss_2d_t).backward(retain_graph=True)
        #     try:
        #         self.scaler.step(optm_D2Dt)
        #     except Exception:
        #         optm_D2Dt.step()
        # except Exception:
        #     d_loss_2d_t.backward(retain_graph=True)
        #     optm_D2Dt.step()

        # ----------------- Train 2D iline/xline D -----------------
        with autocast("cuda",enabled=torch.cuda.is_available()):
            d_real2d_ix = self.D_model2d_ix(gt_seis_slice_ix.detach())
            d_fake2d_ix = self.D_model2d_ix(fake_seis_slice_ix.detach())
            d_loss_2d_ix = (self.advloss(d_real2d_ix, True, True) + self.advloss(d_fake2d_ix, False, True)).mean() / 2
        optm_D2Dix.zero_grad()
        try:
            self.scaler.scale(d_loss_2d_ix).backward()
            try:
                self.scaler.step(optm_D2Dix)
            except Exception:
                optm_D2Dix.step()
        except Exception:
            d_loss_2d_ix.backward()
            optm_D2Dix.step()

        # scaler update
        self.scaler.update()

        # Update print/logging state (mirrors original)
        step_index = (self.global_step or 0) + 1
        # self.loss_state.update(g_gan_loss_3d.item(), d_loss_3d.item(), tce_loss.item(), g_gan_loss_2d.item(),
        #                        d_loss_2d_t.item(), d_loss_2d_ix.item(), step_index)
        self.loss_state.update(g_gan_loss_3d.item(), d_loss_3d.item(), tce_loss.item(), g_gan_loss_2d.item(),
                                d_loss_2d_ix.item(), step_index)

        # Save images every 100 steps (mirrors original)
        # if step_index % 100 == 0:
        #     comp_img = fake_seis * (1 - masks) + gt_seis * masks
        #     try:
        #         save_img((gt_seis + 1) / 2, (fake_seis + 1) / 2, (comp_img + 1) / 2, masks,
        #                  f'output/{str(step_index).zfill(8)}.png')
        #     except Exception as e:
        #         # don't crash training if image saving fails
        #         self.print(f"Failed to save image at step {step_index}: {e}")

        # Save state every 1000 steps (mirrors original)
        # if step_index % 1000 == 0:
        #     state = {'G_model': self.G_model.state_dict(),
        #              'D_model3d': self.D_model3d.state_dict(),
        #              'D_model2d_ix': self.D_model2d_ix.state_dict(),
        #              'D_model2d_t': self.D_model2d_t.state_dict(),
        #              'optm_G': optm_G.state_dict(),
        #              'optm_D3D': optm_D3D.state_dict(),
        #              'optm_D2Dix': optm_D2Dix.state_dict(),
        #              'optm_D2Dt': optm_D2Dt.state_dict()
        #              }
        #     torch.save(state, f'checkpoint/MDA_{step_index}.pth')

        # Optionally log values to Lightning logger
        self.log("g_gan_loss_3d", g_gan_loss_3d, on_step=True, prog_bar=False, logger=True)
        self.log("d_loss_3d", d_loss_3d, on_step=True, prog_bar=False, logger=True)
        self.log("tce_loss", tce_loss, on_step=True, prog_bar=False, logger=True)
        self.log("g_gan_loss_2d", g_gan_loss_2d, on_step=True, prog_bar=False, logger=True)
        #self.log("d_loss_2d_t", d_loss_2d_t, on_step=True, prog_bar=False, logger=True)
        self.log("d_loss_2d_ix", d_loss_2d_ix, on_step=True, prog_bar=False, logger=True)

        # return a scalar for Trainer to track if desired
        return {"loss": g_loss.detach()}
    

    def validation_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> dict:
        """
        Perform a validation step with visualization.

        Parameters
        ----------
        batch : tuple[torch.Tensor, torch.Tensor]
            The input (mask, seismic) and target (mask, seismic) tensors for the batch.
        batch_idx : int
            The index of the batch.

        Returns
        -------
        dict
            A dictionary with the loss for the step.
        """
        mask, seis, gt_seis = batch  # Note: your dataset returns (mask, seis)
        mask, seis, gt_seis = mask.to(self.device), seis.to(self.device), gt_seis.to(self.device)
        
        # Create masked seismic data for input
        masked_seis = mask * seis

        
        
        # Get prediction - this should preserve gradients
        prediction = self(masked_seis)
        
            
        # For visualization, create composed image with denormalized data
        with torch.no_grad():
            pred_denorm = self._denormalize_for_plotting(prediction)
            comp_img_denorm = pred_denorm * (1 - mask) + gt_seis * mask
            if self.current_epoch % 20 == 0:
                plot_composed_image(comp_img_denorm, self.current_epoch)
    
        loss = self.loss(prediction, seis)
        
        # Log the main validation loss
        self.log("val_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        
        # Always plot validation results (starting from epoch 0)
        self._plot_validation_results(gt_seis, masked_seis, prediction, mask, batch_idx)

        return loss
    
    def _plot_validation_results(self, ground_truth, masked_seis, prediction, mask, batch_idx=0):
        """
        Plot validation results for monitoring training progress
        Enhanced version with proper denormalization and comprehensive visualization
        """
        
        #import numpy as np
        
        # Denormalize data for proper visualization if transformer is available
        if hasattr(self, 'transformer') and self.transformer is not None:
            try:
                # Show original normalized data ranges
                print(f"🔍 BEFORE denormalization:")
                #print(f"   Ground Truth (normalized): [{ground_truth.min():.4f}, {ground_truth.max():.4f}]")
                print(f"   Prediction (normalized): [{prediction.min():.4f}, {prediction.max():.4f}]")
                print(f"   Masked Input (normalized): [{masked_seis.min():.4f}, {masked_seis.max():.4f}]")
                print(f"   Transformer scaler fitted: {self.transformer.scaler_fitted}")
                
                # Perform denormalization
                #gt_denorm = self._denormalize_for_plotting(ground_truth)
                gt_denorm = ground_truth.detach().clone()  # Ground truth is already in original scale
                masked_denorm = self._denormalize_for_plotting(masked_seis)
                pred_denorm = self._denormalize_for_plotting(prediction)
                
                # Show denormalized data ranges
                print(f"🔍 AFTER denormalization:")
                print(f"   Ground Truth: [{gt_denorm.min():.4f}, {gt_denorm.max():.4f}]")
                print(f"   Prediction (denormalized): [{pred_denorm.min():.4f}, {pred_denorm.max():.4f}]")
                print(f"   Masked Input (denormalized): [{masked_denorm.min():.4f}, {masked_denorm.max():.4f}]")
                
                # Check if denormalization actually changed the values
                #gt_changed = not torch.allclose(ground_truth, gt_denorm, atol=1e-6)
                pred_changed = not torch.allclose(prediction, pred_denorm, atol=1e-6)
                masked_changed = not torch.allclose(masked_seis, masked_denorm, atol=1e-6)
                
                print(f"🔍 Value changes check:")
                #print(f"   Ground Truth changed: {gt_changed}")
                print(f"   Prediction changed: {pred_changed}")
                print(f"   Masked Input changed: {masked_changed}")
                
                # Convert to numpy for plotting (denormalized values)
                gt = gt_denorm[0, 0].detach().cpu().numpy()  # [channels, height, width]
                masked = masked_denorm[0, 0].detach().cpu().numpy()
                pred = pred_denorm[0, 0].detach().cpu().numpy()
                mask_data = mask[0, 0].detach().cpu().numpy()
                
                if pred_changed or masked_changed:
                    print("✅ Using denormalized data for visualization (values changed)")
                else:
                    print("⚠️  Using denormalized data but values didn't change - check normalization method")
                
            except Exception as e:
                print(f"⚠️  Could not denormalize for plotting: {e}")
                print(f"   Error type: {type(e).__name__}")
                # Fallback to normalized data
                gt = ground_truth[0, 0].detach().cpu().numpy()
                masked = masked_seis[0, 0].detach().cpu().numpy()
                pred = prediction[0, 0].detach().cpu().numpy()
                mask_data = mask[0, 0].detach().cpu().numpy()
                print("⚠️  Using normalized data for visualization")
        else:
            # Use normalized data if no transformer
            gt = ground_truth[0, 0].detach().cpu().numpy()
            masked = masked_seis[0, 0].detach().cpu().numpy()
            pred = prediction[0, 0].detach().cpu().numpy()
            mask_data = mask[0, 0].detach().cpu().numpy()
            print("ℹ️  No transformer found - using normalized data")
        if self.current_epoch % 20 == 0:
            plot_validation_results(gt, masked, pred, mask_data, batch_idx, self.current_epoch)
       
            
        

    def set_transformer(self, transformer):
        """
        Set the transformer for denormalization during validation plotting.
        
        Parameters
        ----------
        transformer : transform_seis
            The transformer instance used for normalization/denormalization
        """
        self.transformer = transformer
    
    def _denormalize_for_plotting(self, normalized_tensor):
        """
        Denormalize tensor for plotting if transformer is available.
        
        Parameters
        ----------
        normalized_tensor : torch.Tensor
            Normalized tensor to denormalize
            
        Returns
        -------
        torch.Tensor
            Denormalized tensor or original if transformer not available
        """
        if hasattr(self, 'transformer') and self.transformer is not None:
            try:
                # Check if scaler is fitted
                if not self.transformer.scaler_fitted:
                    print(f"⚠️  Transformer scaler not fitted - cannot denormalize")
                    return normalized_tensor
                
                # Check scaler attributes
                if not hasattr(self.transformer.scaler, 'data_min_') or not hasattr(self.transformer.scaler, 'data_max_'):
                    print(f"⚠️  Scaler not properly fitted (missing data_min_/data_max_)")
                    return normalized_tensor
                
                print(f"🔧 Denormalizing with scaler range: [{self.transformer.scaler.data_min_[0]:.3f}, {self.transformer.scaler.data_max_[0]:.3f}]")
                
                # Perform denormalization
                denormalized = self.transformer.denormalize(normalized_tensor)
                
                return denormalized
                    
            except Exception as e:
                print(f"⚠️  Could not denormalize data for plotting: {e}")
                print(f"   Transformer type: {type(self.transformer)}")
                print(f"   Scaler fitted: {getattr(self.transformer, 'scaler_fitted', 'N/A')}")
                return normalized_tensor
        return normalized_tensor



# def main():
#     # Instantiate LightningModule
#     model = MDA_GAN_PL()

#     # Build Trainer - you can customize gpus, precision, distributed_backend etc.
#     # If you want native AMP managed by Trainer, you could remove manual scaler and set precision=16.
#     trainer = pl.Trainer(
#         #max_steps=getattr(args, "max_steps", None),
#         max_epochs=getattr(args, "max_epochs", None),
#         gpus=args.gpus if hasattr(args, "gpus") else None,
#         accelerator="ddp" if getattr(args, "gpus", 1) > 1 else None,
#         precision=32,  # set to 16 if you want Trainer-managed AMP and remove manual scaler
#         log_every_n_steps=50,
#         default_root_dir=".",
#     )

#     trainer.fit(model)


# if __name__ == "__main__":
#     main()