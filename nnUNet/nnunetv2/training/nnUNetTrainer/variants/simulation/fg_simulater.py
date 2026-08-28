
import torch
from torch import distributed as dist
import numpy as np
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
import cc3d
from tqdm import tqdm
from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
from nnunetv2.training.dataloading.data_loader_simulator import nnUNetDataLoader_Simulator
from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA
from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter
from batchgenerators.dataloading.multi_threaded_augmenter import MultiThreadedAugmenter
from batchgenerators.dataloading.nondet_multi_threaded_augmenter import NonDetMultiThreadedAugmenter

def count_instances_cc3d(gt: torch.Tensor):
    gt_np = gt.detach().cpu().numpy().squeeze(1) # [b, 160, 160, 160]
    
    instance_counts = []
    
    for i in range(gt_np.shape[0]):
        labels, count = cc3d.connected_components(gt_np[i], connectivity=26, return_N=True)
        instance_counts.append(count)
        
    return instance_counts

class simulator(nnUNetTrainer):
    
    def get_dataloaders(self):
        if self.dataset_class is None:
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)

        # we use the patch size to determine whether we need 2D or 3D dataloaders. We also use it to determine whether
        # we need to use dummy 2D augmentation (in case of 3D training) and what our initial patch size should be
        patch_size = self.configuration_manager.patch_size

        # needed for deep supervision: how much do we need to downscale the segmentation targets for the different
        # outputs?
        deep_supervision_scales = self._get_deep_supervision_scales()

        (
            rotation_for_DA,
            do_dummy_2d_data_aug,
            initial_patch_size,
            mirror_axes,
        ) = self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()

        # training pipeline
        tr_transforms = self.get_training_transforms(
            patch_size, rotation_for_DA, deep_supervision_scales, mirror_axes, do_dummy_2d_data_aug,
            use_mask_for_norm=self.configuration_manager.use_mask_for_norm,
            is_cascaded=self.is_cascaded, foreground_labels=self.label_manager.foreground_labels,
            regions=self.label_manager.foreground_regions if self.label_manager.has_regions else None,
            ignore_label=self.label_manager.ignore_label)

        # validation pipeline
        val_transforms = self.get_validation_transforms(deep_supervision_scales,
                                                        is_cascaded=self.is_cascaded,
                                                        foreground_labels=self.label_manager.foreground_labels,
                                                        regions=self.label_manager.foreground_regions if
                                                        self.label_manager.has_regions else None,
                                                        ignore_label=self.label_manager.ignore_label)

        dataset_tr, dataset_val = self.get_tr_and_val_datasets()
        dl_tr = nnUNetDataLoader_Simulator(dataset_tr, self.batch_size,
                                 initial_patch_size,
                                 self.configuration_manager.patch_size,
                                 self.label_manager,
                                 oversample_foreground_percent=self.oversample_foreground_percent,
                                 sampling_probabilities=None, pad_sides=None, transforms=tr_transforms,
                                 probabilistic_oversampling=self.probabilistic_oversampling)
        dl_val = nnUNetDataLoader_Simulator(dataset_val, self.batch_size,
                                  self.configuration_manager.patch_size,
                                  self.configuration_manager.patch_size,
                                  self.label_manager,
                                  oversample_foreground_percent=self.oversample_foreground_percent,
                                  sampling_probabilities=None, pad_sides=None, transforms=val_transforms,
                                  probabilistic_oversampling=self.probabilistic_oversampling)

        allowed_num_processes = get_allowed_n_proc_DA()
        if allowed_num_processes == 0:
            mt_gen_train = SingleThreadedAugmenter(dl_tr, None)
            mt_gen_val = SingleThreadedAugmenter(dl_val, None)
        else:
            mt_gen_train = NonDetMultiThreadedAugmenter(data_loader=dl_tr, transform=None,
                                                        num_processes=allowed_num_processes,
                                                        num_cached=max(6, allowed_num_processes // 2), seeds=None,
                                                        pin_memory=self.device.type == 'cuda', wait_time=0.002)
            mt_gen_val = NonDetMultiThreadedAugmenter(data_loader=dl_val,
                                                      transform=None, num_processes=max(1, allowed_num_processes // 2),
                                                      num_cached=max(3, allowed_num_processes // 4), seeds=None,
                                                      pin_memory=self.device.type == 'cuda',
                                                      wait_time=0.002)
        # # let's get this party started
        _ = next(mt_gen_train)
        _ = next(mt_gen_val)
        return mt_gen_train, mt_gen_val

    def train_step(self, batch: dict) -> dict:
        data = batch['data']
        target = batch['target']
        lesion_cut = batch['lesion_cut']
        num_instances = batch['num_instances']
        

        # data = data.to(self.device, non_blocking=True)
        # if isinstance(target, list):
        #     target = [i.to(self.device, non_blocking=True) for i in target]
        # else:
        #     target = target.to(self.device, non_blocking=True)
        
        # last_t = target[0]
        # Count instances in each batch.
        # instance_counts = count_instances_cc3d(last_t)
        # print(f"lesion_cut: {lesion_cut}, num_instances: {num_instances}, [{instance_counts}]")
        return np.array(lesion_cut).tolist(), np.array(num_instances).tolist()

    def run_training(self):
        self.num_epochs = 20
        self.on_train_start()

        num_of_instances_in_patch_all = []
        lesion_cut_in_patch_all = []
        for epoch in range(self.current_epoch, self.num_epochs):
            self.on_epoch_start()

            self.on_train_epoch_start()
            num_of_instances_in_patch = []
            lesion_cut_in_patch = []
            for batch_id in tqdm(range(self.num_iterations_per_epoch), ncols=100):
                lesion_cut, num_instances = self.train_step(next(self.dataloader_train))
                num_of_instances_in_patch += num_instances
                lesion_cut_in_patch += lesion_cut

            # Average across the batch.
            print(f"num_of_instances_in_patch: {num_of_instances_in_patch}")
            print(f"mean: {np.mean(num_of_instances_in_patch)}", end =' | ')
            print(f"median: {np.median(num_of_instances_in_patch)}", end =' | ')
            print(f"std: {np.std(num_of_instances_in_patch)}", end =' | ')
            print(f'min: {np.min(num_of_instances_in_patch)}', end =' | ')
            print(f'max: {np.max(num_of_instances_in_patch)}')

            print(f"lesion_cut_in_patch: {sum(np.array(lesion_cut_in_patch).astype(np.uint8))/len(lesion_cut_in_patch)}")

            self.current_epoch += 1
            num_of_instances_in_patch_all += num_of_instances_in_patch
            lesion_cut_in_patch_all += lesion_cut_in_patch
        
        print(f"num_of_instances_in_patch_all: {num_of_instances_in_patch_all}")
        print(f"mean: {np.mean(num_of_instances_in_patch_all)}", end =' | ')
        print(f"median: {np.median(num_of_instances_in_patch_all)}", end =' | ')
        print(f"std: {np.std(num_of_instances_in_patch_all)}", end =' | ')
        print(f'min: {np.min(num_of_instances_in_patch_all)}', end =' | ')
        print(f'max: {np.max(num_of_instances_in_patch_all)}')

        print(f"lesion_cut_in_patch_all: {sum(np.array(lesion_cut_in_patch_all).astype(np.uint8))/len(lesion_cut_in_patch_all)}")
        # save
        np.save('num_of_instances_in_patch_all.npy', np.array(num_of_instances_in_patch_all))
        np.save('lesion_cut_in_patch_all.npy', np.array(lesion_cut_in_patch_all))
