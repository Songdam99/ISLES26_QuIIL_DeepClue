import numpy as np
import pydoc
from typing import Tuple, Union, List    
from time import time, sleep
import torch
from torch import autocast, nn
from torch import nn
from torch import distributed as dist
from batchgenerators.utilities.file_and_folder_operations import join

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.loss.compound_losses import (
    DC_and_CE_loss,
    DC_and_BCE_loss,
    DC_and_CE_for_shallow_loss,
    CE_and_FocalTversky_for_shallow_loss,
    CenterCubeDiceLoss,
)
from nnunetv2.training.loss.dice import get_tp_fp_fn_tn, MemoryEfficientSoftDiceLoss
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.utilities.collate_outputs import collate_outputs
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager, ConfigurationManager
from nnunetv2.utilities.helpers import empty_cache, dummy_context
from nnunetv2.utilities.isles_eval_utils import compute_dice_f1_instance_difference

from nnunetv2.model_architecture.custom_shallownet.base import PlainConvUNetwShallow


class nnUNetTrainerwShallow(nnUNetTrainer):
    
    @staticmethod
    def build_network_architecture(plans_manager: PlansManager,
                                   configuration_manager: ConfigurationManager,
                                   num_input_channels: int,
                                   num_output_channels: int,
                                   enable_deep_supervision: bool = True) -> nn.Module:
        arch_class_name = configuration_manager.network_arch_class_name
        arch_kwargs = configuration_manager.network_arch_init_kwargs
        arch_kwargs_req_import = configuration_manager.network_arch_init_kwargs_req_import
        input_channels = num_input_channels
        output_channels = num_output_channels
        allow_init = True
        deep_supervision = enable_deep_supervision

        architecture_kwargs = dict(**arch_kwargs)
        for ri in arch_kwargs_req_import:
            if architecture_kwargs[ri] is not None:
                architecture_kwargs[ri] = pydoc.locate(architecture_kwargs[ri])
        if deep_supervision is not None:
            architecture_kwargs['deep_supervision'] = deep_supervision
        architecture_kwargs['n_shared_encoder'] = 3
        network = PlainConvUNetwShallow(
            input_channels=input_channels,
            num_classes=output_channels,
            **architecture_kwargs
        )
        if hasattr(network, 'initialize') and allow_init:
            network.apply(network.initialize)
        return network
    

    def _build_loss(self):

        if self.label_manager.has_regions:
            loss = DC_and_BCE_loss({},
                                   {'batch_dice': self.configuration_manager.batch_dice,
                                    'do_bg': True, 'smooth': 1e-5, 'ddp': self.is_ddp},
                                   use_ignore_label=self.label_manager.ignore_label is not None,
                                   dice_class=MemoryEfficientSoftDiceLoss)
        else:
            loss = DC_and_CE_loss({'batch_dice': self.configuration_manager.batch_dice,
                                   'smooth': 1e-5, 'do_bg': False, 'ddp': self.is_ddp}, {}, weight_ce=1, weight_dice=1,
                                  ignore_label=self.label_manager.ignore_label, dice_class=MemoryEfficientSoftDiceLoss) # type: ignore

            loss_shallow = DC_and_CE_for_shallow_loss({'batch_dice': self.configuration_manager.batch_dice,
                                   'smooth': 1e-5, 'do_bg': False, 'ddp': self.is_ddp}, {}, weight_ce=1, weight_dice=1,
                                  ignore_label=self.label_manager.ignore_label, dice_class=MemoryEfficientSoftDiceLoss) # type: ignore

        if self._do_i_compile():
            loss.dc = torch.compile(loss.dc)

        # we give each output a weight which decreases exponentially (division by 2) as the resolution decreases
        # this gives higher resolution outputs more weight in the loss

        if self.enable_deep_supervision:
            deep_supervision_scales = self._get_deep_supervision_scales()
            weights = np.array([1 / (2 ** i) for i in range(len(deep_supervision_scales))]) # type: ignore
            if self.is_ddp and not self._do_i_compile():
                # very strange and stupid interaction. DDP crashes and complains about unused parameters due to
                # weights[-1] = 0. Interestingly this crash doesn't happen with torch.compile enabled. Strange stuff.
                # Anywho, the simple fix is to set a very low weight to this.
                weights[-1] = 1e-6
            else:
                weights[-1] = 0

            # we don't use the lowest 2 outputs. Normalize weights so that they sum to 1
            weights = weights / weights.sum()
            # now wrap the loss
            loss_deep = DeepSupervisionWrapper(loss, weights)
        
        self.loss_deep = loss_deep
        self.loss_shallow = loss_shallow
        return loss
    

    def train_step(self, batch: dict) -> dict:
        data = batch['data']
        target = batch['target']

        data = data.to(self.device, non_blocking=True)
        if isinstance(target, list):
            target = [i.to(self.device, non_blocking=True) for i in target]
        else:
            target = target.to(self.device, non_blocking=True)

        self.optimizer.zero_grad(set_to_none=True)

        with autocast(self.device.type, enabled=True) if self.device.type == 'cuda' else dummy_context():
            output = self.network(data)
            l = self.loss(output['final_output'], target[0]) \
                + 0.3 * self.loss_deep(output['deep_decoder_outputs'], target) \
                + 0.1 * self.loss_shallow(output['shallow_decoder_outputs'][0], target[0])
            
        if self.grad_scaler is not None:
            self.grad_scaler.scale(l).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            l.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()
        return {'loss': l.detach().cpu().numpy()}
    


    def validation_step(self, batch: dict) -> dict:
        data = batch['data']
        target = batch['target']

        data = data.to(self.device, non_blocking=True)
        if isinstance(target, list):
            target = [i.to(self.device, non_blocking=True) for i in target]
        else:
            target = target.to(self.device, non_blocking=True)

        # Autocast can be annoying
        # If the device_type is 'cpu' then it's slow as heck and needs to be disabled.
        # If the device_type is 'mps' then it will complain that mps is not implemented, even if enabled=False is set. Whyyyyyyy. (this is why we don't make use of enabled=False)
        # So autocast will only be active if we have a cuda device.
        with autocast(self.device.type, enabled=True) if self.device.type == 'cuda' else dummy_context():
            output = self.network(data)
            del data
            
            l_deep = self.loss_deep(output['deep_decoder_outputs'], target)
            l_shallow = self.loss_shallow(output['shallow_decoder_outputs'][0], target[0])
            l_final = self.loss(output['final_output'], target[0])
            l = l_final + 0.3 * l_deep + 0.1 * l_shallow

        # we only need the output with the highest output resolution (if DS enabled)
        if self.enable_deep_supervision:
            output = output['final_output']
            target = target[0]

        # the following is needed for online evaluation. Fake dice (green line)
        axes = [0] + list(range(2, output.ndim))

        # output: [B 2 D H W]
        if self.label_manager.has_regions:
            predicted_segmentation_onehot = (torch.sigmoid(output) > 0.5).long()
        else:
            # no need for softmax
            output_seg = output.argmax(1)[:, None]
            predicted_segmentation_onehot = torch.zeros(output.shape, device=output.device, dtype=torch.float16)
            predicted_segmentation_onehot.scatter_(1, output_seg, 1)
            del output_seg

        if self.label_manager.has_ignore_label:
            if not self.label_manager.has_regions:
                mask = (target != self.label_manager.ignore_label).float()
                # CAREFUL that you don't rely on target after this line!
                target[target == self.label_manager.ignore_label] = 0
            else:
                if target.dtype == torch.bool:
                    mask = ~target[:, -1:]
                else:
                    mask = 1 - target[:, -1:]
                # CAREFUL that you don't rely on target after this line!
                target = target[:, :-1]
        else:
            mask = None

        tp, fp, fn, _ = get_tp_fp_fn_tn(predicted_segmentation_onehot, target, axes=axes, mask=mask)

        tp_hard = tp.detach().cpu().numpy()
        fp_hard = fp.detach().cpu().numpy()
        fn_hard = fn.detach().cpu().numpy()

        batch_f1, batch_lcd = [], []
        pred_numpy = predicted_segmentation_onehot.detach().cpu().numpy()
        target_numpy = target.detach().cpu().numpy()

        for b in range(pred_numpy.shape[0]):
            f1, lcd, _ = compute_dice_f1_instance_difference(target_numpy[b, 0], pred_numpy[b, 1])
            batch_f1.append(f1)
            batch_lcd.append(lcd)
        
        if not self.label_manager.has_regions:
            # if we train with regions all segmentation heads predict some kind of foreground. In conventional
            # (softmax training) there needs tobe one output for the background. We are not interested in the
            # background Dice
            # [1:] in order to remove background
            tp_hard = tp_hard[1:]
            fp_hard = fp_hard[1:]
            fn_hard = fn_hard[1:]

        return {
            'loss': l.detach().cpu().numpy(), 'tp_hard': tp_hard, 'fp_hard': fp_hard, 'fn_hard': fn_hard,
            'loss_deep': l_deep.detach().cpu().numpy(),
            'loss_shallow': l_shallow.detach().cpu().numpy(),
            'loss_final': l_final.detach().cpu().numpy(),
            'f1': batch_f1,
            'absolute_instance_count_difference': batch_lcd,
        }


    def on_validation_epoch_end(self, val_outputs: List[dict]):
        outputs_collated = collate_outputs(val_outputs)
        tp = np.sum(outputs_collated['tp_hard'], 0)
        fp = np.sum(outputs_collated['fp_hard'], 0)
        fn = np.sum(outputs_collated['fn_hard'], 0)
        mean_f1 = np.mean(outputs_collated['f1'])
        mean_aicd = np.mean(outputs_collated['absolute_instance_count_difference'])
        loss_deep = np.mean(outputs_collated['loss_deep'])
        loss_shallow = np.mean(outputs_collated['loss_shallow'])
        loss_final = np.mean(outputs_collated['loss_final'])
        
        if self.is_ddp:
            world_size = dist.get_world_size()

            tps = [None for _ in range(world_size)]
            dist.all_gather_object(tps, tp)
            tp = np.vstack([i[None] for i in tps]).sum(0)

            fps = [None for _ in range(world_size)]
            dist.all_gather_object(fps, fp)
            fp = np.vstack([i[None] for i in fps]).sum(0)

            fns = [None for _ in range(world_size)]
            dist.all_gather_object(fns, fn)
            fn = np.vstack([i[None] for i in fns]).sum(0)

            losses_val = [None for _ in range(world_size)]
            dist.all_gather_object(losses_val, outputs_collated['loss'])
            loss_here = np.vstack(losses_val).mean()
        else:
            loss_here = np.mean(outputs_collated['loss'])

        global_dc_per_class = [i for i in [2 * i / (2 * i + j + k) for i, j, k in zip(tp, fp, fn)]]
        mean_fg_dice = np.nanmean(global_dc_per_class)
        self.logger.log('mean_fg_dice', mean_fg_dice, self.current_epoch)
        self.logger.log('dice_per_class_or_region', global_dc_per_class, self.current_epoch)
        self.logger.log('val_losses', loss_here, self.current_epoch)
        self.logger.log('val_loss_deep', loss_deep, self.current_epoch)
        self.logger.log('val_loss_shallow', loss_shallow, self.current_epoch)
        self.logger.log('val_loss_final', loss_final, self.current_epoch)
        self.logger.log('f1_per_class_or_region', [mean_f1], self.current_epoch)
        self.logger.log('absolute_instance_count_difference_aicd', [mean_aicd], self.current_epoch)


    def on_epoch_end(self):
        self.logger.log('epoch_end_timestamps', time(), self.current_epoch)

        self.print_to_log_file('train_loss', np.round(self.logger.get_value('train_losses', step=-1), decimals=4))
        self.print_to_log_file('val_loss', np.round(self.logger.get_value('val_losses', step=-1), decimals=4))
        self.print_to_log_file(f'\t- val_loss (deep)', np.round(self.logger.get_value('val_loss_deep', step=-1), decimals=4))
        self.print_to_log_file(f'\t- val_loss (shallow)', np.round(self.logger.get_value('val_loss_shallow', step=-1), decimals=4))
        self.print_to_log_file(f'\t- val_loss (final)', np.round(self.logger.get_value('val_loss_final', step=-1), decimals=4))
        self.print_to_log_file('[M1] Pseudo dice', [np.round(i, decimals=4) for i in
                                               self.logger.get_value('dice_per_class_or_region', step=-1)])
        self.print_to_log_file('[M2] F1_Score', [
            np.round(i, decimals=4) for i in self.logger.get_value('f1_per_class_or_region', step=-1)
        ])
        self.print_to_log_file('[M3] Absolute Instance Count Difference (AICD)', [
            np.round(i, decimals=4) for i in self.logger.get_value('absolute_instance_count_difference_aicd', step=-1)
        ])
        
        self.print_to_log_file(
            f"Epoch time: {np.round(self.logger.get_value('epoch_end_timestamps', step=-1) - self.logger.get_value('epoch_start_timestamps', step=-1), decimals=2)} s")

        # handling periodic checkpointing
        current_epoch = self.current_epoch
        if (current_epoch + 1) % self.save_every == 0 and current_epoch != (self.num_epochs - 1):
            self.save_checkpoint(join(self.output_folder, 'checkpoint_latest.pth'))

        # handle 'best' checkpointing. ema_fg_dice is computed by the logger and can be accessed like this
        if self._best_ema is None or self.logger.get_value('ema_fg_dice', step=-1) > self._best_ema:
            self._best_ema = self.logger.get_value('ema_fg_dice', step=-1)
            self.print_to_log_file(f"Yayy! New best EMA pseudo Dice: {np.round(self._best_ema, decimals=4)}")
            self.save_checkpoint(join(self.output_folder, 'checkpoint_best.pth'))

        if self.local_rank == 0:
            self.logger.plot_progress_png(self.output_folder)

        self.current_epoch += 1


class nnUNetTrainerwShallowCEnFT(nnUNetTrainerwShallow):
    """
        Original nnUNetTrainerwShallow behavior is preserved.
        Only the shallow branch loss is changed to CE + FocalTversky with alpha=0.3.
    """

    def _build_loss(self):
        loss_shallow_cfg = self.configuration_manager.loss_shallow
        weight_ce = loss_shallow_cfg.get('weight_ce', 1)
        weight_ft = loss_shallow_cfg.get('weight_ft', 0.5)
        alpha = loss_shallow_cfg.get('alpha', 0.3)

        if self.label_manager.has_regions:
            loss = DC_and_BCE_loss(
                {},
                {
                    'batch_dice': self.configuration_manager.batch_dice,
                    'do_bg': True,
                    'smooth': 1e-5,
                    'ddp': self.is_ddp,
                },
                use_ignore_label=self.label_manager.ignore_label is not None,
                dice_class=MemoryEfficientSoftDiceLoss,
            )
        else:
            loss = DC_and_CE_loss(
                {
                    'batch_dice': self.configuration_manager.batch_dice,
                    'smooth': 1e-5,
                    'do_bg': False,
                    'ddp': self.is_ddp,
                },
                {},
                weight_ce=1,
                weight_dice=1,
                ignore_label=self.label_manager.ignore_label,
                dice_class=MemoryEfficientSoftDiceLoss,
            )

            loss_shallow = CE_and_FocalTversky_for_shallow_loss(
                ce_kwargs={},
                ft_kwargs={'alpha': alpha},
                weight_ce=weight_ce,
                weight_ft=weight_ft,
                ignore_label=self.label_manager.ignore_label,
            )

        if self._do_i_compile():
            loss.dc = torch.compile(loss.dc)

        if self.enable_deep_supervision:
            deep_supervision_scales = self._get_deep_supervision_scales()
            weights = np.array([1 / (2 ** i) for i in range(len(deep_supervision_scales))])
            if self.is_ddp and not self._do_i_compile():
                weights[-1] = 1e-6
            else:
                weights[-1] = 0
            weights = weights / weights.sum()
            loss_deep = DeepSupervisionWrapper(loss, weights)
        else:
            loss_deep = None

        self.loss_deep = loss_deep
        self.loss_shallow = loss_shallow
        return loss
