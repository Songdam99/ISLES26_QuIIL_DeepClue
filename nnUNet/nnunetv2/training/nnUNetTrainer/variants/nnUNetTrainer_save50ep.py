import torch
from time import time, sleep
from batchgenerators.utilities.file_and_folder_operations import join, load_json, isfile, save_json, maybe_mkdir_p
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
import numpy as np


class nnUNetTrainerSave50ep(nnUNetTrainer):

    def on_epoch_end(self):
        self.logger.log('epoch_end_timestamps', time(), self.current_epoch)

        self.print_to_log_file('train_loss', np.round(self.logger.get_value('train_losses', step=-1), decimals=4))
        self.print_to_log_file('val_loss', np.round(self.logger.get_value('val_losses', step=-1), decimals=4))
        self.print_to_log_file('[M1] Pseudo dice', [np.round(i, decimals=4) for i in
                                               self.logger.get_value('dice_per_class_or_region', step=-1)])
        # NEW
        # print('>>>>>>>>>>>>>>>>>>>>>>>>>[Dice]', self.logger.get_value('dice_per_class_or_region', step=-1))
        # print('>>>>>>>>>>>>>>>>>>>>>>>>>[F1] ', self.logger.get_value('f1_per_class_or_region', step=-1))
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
            # Save the periodic checkpoint.
            self.save_checkpoint(join(self.output_folder, 'checkpoint_latest_{:03d}.pth'.format(current_epoch)))

        # handle 'best' checkpointing. ema_fg_dice is computed by the logger and can be accessed like this
        if self._best_ema is None or self.logger.get_value('ema_fg_dice', step=-1) > self._best_ema:
            self._best_ema = self.logger.get_value('ema_fg_dice', step=-1)
            self.print_to_log_file(f"Yayy! New best EMA pseudo Dice: {np.round(self._best_ema, decimals=4)}")
            self.save_checkpoint(join(self.output_folder, 'checkpoint_best.pth'))

        if self.local_rank == 0:
            self.logger.plot_progress_png(self.output_folder)

        self.current_epoch += 1
