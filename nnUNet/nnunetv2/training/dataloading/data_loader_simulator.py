import os
import warnings
from typing import Union, Tuple, List

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.paths import nnUNet_preprocessed
from nnunetv2.training.dataloading.nnunet_dataset import nnUNetBaseDataset
from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDatasetBlosc2
from nnunetv2.utilities.label_handling.label_handling import LabelManager
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
from acvl_utils.cropping_and_padding.bounding_boxes import crop_and_pad_nd
from scipy.ndimage import label, generate_binary_structure

def check_lesion_cut_by_bbox(
    seg: np.ndarray,
    bbox_lbs: List[int],
    bbox_ubs: List[int],
    ignore_label: int = -1,
) -> Tuple[bool, int]:
    """
    bbox 내부에 포함된 병변이 잘렸는지 확인하고,
    cropped patch 내부의 instance 개수를 반환한다.

    Returns
    -------
    lesion_was_cut : bool
        bbox 내부에 들어온 원본 병변 instance 중 하나 이상이
        bbox 바깥까지 이어지는 경우 True.

    num_instances_in_patch : int
        bbox 내부 cropped segmentation에서 관찰되는
        connected component(instance)의 개수.
    """

    if seg.ndim == len(bbox_lbs) + 1:
        if seg.shape[0] != 1:
            raise ValueError(
                f"Expected single-channel segmentation, got {seg.shape}"
            )
        seg_map = seg[0]
    elif seg.ndim == len(bbox_lbs):
        seg_map = seg
    else:
        raise ValueError(
            f"Unexpected segmentation shape {seg.shape}"
        )

    spatial_shape = np.asarray(seg_map.shape, dtype=int)

    # bbox가 영상 밖으로 나가는 경우 실제 유효 범위로 제한
    valid_lbs = np.maximum(
        np.asarray(bbox_lbs, dtype=int),
        0,
    )
    valid_ubs = np.minimum(
        np.asarray(bbox_ubs, dtype=int),
        spatial_shape,
    )

    if np.any(valid_lbs >= valid_ubs):
        return False, 0

    bbox_slices = tuple(
        slice(int(lb), int(ub))
        for lb, ub in zip(valid_lbs, valid_ubs)
    )

    # 3D: 26-connectivity, 2D: 8-connectivity
    connectivity = generate_binary_structure(
        rank=seg_map.ndim,
        connectivity=seg_map.ndim,
    )

    class_values = np.unique(seg_map)
    class_values = class_values[
        (class_values != 0)
        & (class_values != ignore_label)
    ]

    lesion_was_cut = False
    num_instances_in_patch = 0

    for class_value in class_values:
        class_mask = seg_map == class_value

        # 원본 volume에서 instance labeling
        cc_map, num_components = label(
            class_mask,
            structure=connectivity,
        )

        if num_components == 0:
            continue

        total_counts = np.bincount(
            cc_map.ravel(),
            minlength=num_components + 1,
        )

        inside_cc = cc_map[bbox_slices]

        inside_counts = np.bincount(
            inside_cc.ravel(),
            minlength=num_components + 1,
        )

        for component_id in range(1, num_components + 1):
            # 해당 원본 instance가 patch 내부에 존재함
            if inside_counts[component_id] > 0:
                num_instances_in_patch += 1

                # 원본 instance의 일부만 patch에 들어온 경우
                if inside_counts[component_id] < total_counts[component_id]:
                    lesion_was_cut = True

    return lesion_was_cut, num_instances_in_patch



class nnUNetDataLoader_Simulator(nnUNetDataLoader):

    def generate_train_batch(self):
        selected_keys = self.get_indices()
        # print(selected_keys)
        # exit()
        # preallocate output tensors in final patch size and write transformed samples directly
        data_all = None
        seg_all = None
        lesion_cut_all, num_instances_all  = [], []

        with torch.no_grad():
            with threadpool_limits(limits=1, user_api=None):
                for j, i in enumerate(selected_keys):
                    # oversampling foreground will improve stability of model training, especially if many patches are empty
                    # (Lung for example)
                    force_fg = self.get_do_oversample(j)

                    data, seg, seg_prev, properties = self._data.load_case(i)

                    # If we are doing the cascade then the segmentation from the previous stage will already have been loaded by
                    # self._data.load_case(i) (see nnUNetDataset.load_case)
                    shape = data.shape[1:]

                    bbox_lbs, bbox_ubs = self.get_bbox(shape, force_fg, properties['class_locations'])      ## bbox_lbs: 시작점, bbox_ubs: 끝점
                    
                    # print(f"bbox_lbs: {bbox_lbs}, bbox_ubs: {bbox_ubs}")
                    # print(f"seg.shape: {seg.shape}")
                    # exit()
                    bbox = [[i, j] for i, j in zip(bbox_lbs, bbox_ubs)]
                    lesion_was_cut, num_instances_in_patch = check_lesion_cut_by_bbox(
                        seg=seg,
                        bbox_lbs=bbox_lbs,
                        bbox_ubs=bbox_ubs,
                        ignore_label=-1,
                    )
                    lesion_cut_all.append(lesion_was_cut)
                    num_instances_all.append(num_instances_in_patch)

                    data_cropped = torch.from_numpy(crop_and_pad_nd(data, bbox, 0)).float()
                    seg_cropped = torch.from_numpy(crop_and_pad_nd(seg, bbox, -1, cast_cropped_to=np.int16)).to(torch.int16)
                    if seg_prev is not None:
                        seg_prev_cropped = torch.from_numpy(crop_and_pad_nd(seg_prev, bbox, -1, cast_cropped_to=np.int16)).to(torch.int16)
                        seg_cropped = torch.cat((seg_cropped, seg_prev_cropped[None]), dim=0)

                    if self.patch_size_was_2d:
                        data_cropped = data_cropped[:, 0]
                        seg_cropped = seg_cropped[:, 0]

                    if self.transforms is not None:
                        transformed = self.transforms(**{'image': data_cropped, 'segmentation': seg_cropped})
                        data_sample = transformed['image']
                        seg_sample = transformed['segmentation']
                    else:
                        data_sample = data_cropped
                        seg_sample = seg_cropped

                    if data_all is None:
                        data_all = torch.empty((self.batch_size, *data_sample.shape), dtype=torch.float32)
                    data_all[j] = data_sample

                    if isinstance(seg_sample, list):
                        if seg_all is None:
                            seg_all = [torch.empty((self.batch_size, *s.shape), dtype=s.dtype) for s in seg_sample]
                        for s_idx, s in enumerate(seg_sample):
                            seg_all[s_idx][j] = s
                    else:
                        if seg_all is None:
                            seg_all = torch.empty((self.batch_size, *seg_sample.shape), dtype=seg_sample.dtype)
                        seg_all[j] = seg_sample
        
        # seg_all = 5개의 리스트 - [(b, 1, p,p,p), (b, 1, p/2,p/2,p/2), (b, 1, p/4,p/4,p/4), (b, 1, p/8,p/8,p/8), (b, 1, p/16,p/16,p/16)]
        return {'data': data_all, 'target': seg_all, 'keys': selected_keys, 
                'lesion_cut': torch.as_tensor(lesion_cut_all), 'num_instances': torch.as_tensor(num_instances_all)}

