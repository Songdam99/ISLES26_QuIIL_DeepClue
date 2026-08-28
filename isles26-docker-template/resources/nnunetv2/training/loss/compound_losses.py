import numpy as np
import torch
from scipy import ndimage
from nnunetv2.training.loss.dice import SoftDiceLoss, MemoryEfficientSoftDiceLoss
from nnunetv2.training.loss.robust_ce_loss import RobustCrossEntropyLoss, TopKLoss
from nnunetv2.utilities.helpers import softmax_helper_dim1
from torch import nn, Tensor
import torch.nn.functional as F

class DC_and_CE_loss(nn.Module):
    def __init__(self, soft_dice_kwargs, ce_kwargs, weight_ce=1, weight_dice=1, ignore_label=None,
                 dice_class=SoftDiceLoss):
        """
        Weights for CE and Dice do not need to sum to one. You can set whatever you want.
        :param soft_dice_kwargs:
        :param ce_kwargs:
        :param aggregate:
        :param square_dice:
        :param weight_ce:
        :param weight_dice:
        """
        super(DC_and_CE_loss, self).__init__()
        if ignore_label is not None:
            ce_kwargs['ignore_index'] = ignore_label

        self.weight_dice = weight_dice
        self.weight_ce = weight_ce
        self.ignore_label = ignore_label

        self.ce = RobustCrossEntropyLoss(**ce_kwargs)
        self.dc = dice_class(apply_nonlin=softmax_helper_dim1, **soft_dice_kwargs)

    def forward(self, net_output: torch.Tensor, target: torch.Tensor):
        """
        target must be b, c, x, y(, z) with c=1
        :param net_output:
        :param target:
        :return:
        """
        if self.ignore_label is not None:
            assert target.shape[1] == 1, 'ignore label is not implemented for one hot encoded target variables ' \
                                         '(DC_and_CE_loss)'
            mask = target != self.ignore_label
            # remove ignore label from target, replace with one of the known labels. It doesn't matter because we
            # ignore gradients in those areas anyway
            target_dice = torch.where(mask, target, 0)
            num_fg = mask.sum()
        else:
            target_dice = target
            mask = None

        dc_loss = self.dc(net_output, target_dice, loss_mask=mask) \
            if self.weight_dice != 0 else 0
        ce_loss = self.ce(net_output, target[:, 0]) \
            if self.weight_ce != 0 and (self.ignore_label is None or num_fg > 0) else 0

        result = self.weight_ce * ce_loss + self.weight_dice * dc_loss
        return result


class DC_and_BCE_loss(nn.Module):
    def __init__(self, bce_kwargs, soft_dice_kwargs, weight_ce=1, weight_dice=1, use_ignore_label: bool = False,
                 dice_class=MemoryEfficientSoftDiceLoss):
        """
        DO NOT APPLY NONLINEARITY IN YOUR NETWORK!

        target mut be one hot encoded
        IMPORTANT: We assume use_ignore_label is located in target[:, -1]!!!

        :param soft_dice_kwargs:
        :param bce_kwargs:
        :param aggregate:
        """
        super(DC_and_BCE_loss, self).__init__()
        if use_ignore_label:
            bce_kwargs['reduction'] = 'none'

        self.weight_dice = weight_dice
        self.weight_ce = weight_ce
        self.use_ignore_label = use_ignore_label

        self.ce = nn.BCEWithLogitsLoss(**bce_kwargs)
        self.dc = dice_class(apply_nonlin=torch.sigmoid, **soft_dice_kwargs)

    def forward(self, net_output: torch.Tensor, target: torch.Tensor):
        if self.use_ignore_label:
            # target is one hot encoded here. invert it so that it is True wherever we can compute the loss
            if target.dtype == torch.bool:
                mask = ~target[:, -1:]
            else:
                mask = (1 - target[:, -1:]).bool()
            # remove ignore channel now that we have the mask
            # why did we use clone in the past? Should have documented that...
            # target_regions = torch.clone(target[:, :-1])
            target_regions = target[:, :-1]
        else:
            target_regions = target
            mask = None

        dc_loss = self.dc(net_output, target_regions, loss_mask=mask)
        target_regions = target_regions.float()
        if mask is not None:
            ce_loss = (self.ce(net_output, target_regions) * mask).sum() / torch.clip(mask.sum(), min=1e-8)
        else:
            ce_loss = self.ce(net_output, target_regions)
        result = self.weight_ce * ce_loss + self.weight_dice * dc_loss
        return result


class DC_and_topk_loss(nn.Module):
    def __init__(self, soft_dice_kwargs, ce_kwargs, weight_ce=1, weight_dice=1, ignore_label=None):
        """
        Weights for CE and Dice do not need to sum to one. You can set whatever you want.
        :param soft_dice_kwargs:
        :param ce_kwargs:
        :param aggregate:
        :param square_dice:
        :param weight_ce:
        :param weight_dice:
        """
        super().__init__()
        if ignore_label is not None:
            ce_kwargs['ignore_index'] = ignore_label

        self.weight_dice = weight_dice
        self.weight_ce = weight_ce
        self.ignore_label = ignore_label

        self.ce = TopKLoss(**ce_kwargs)
        self.dc = SoftDiceLoss(apply_nonlin=softmax_helper_dim1, **soft_dice_kwargs)

    def forward(self, net_output: torch.Tensor, target: torch.Tensor):
        """
        target must be b, c, x, y(, z) with c=1
        :param net_output:
        :param target:
        :param loss_mask: optional voxel mask, shape b, 1, x, y(, z). 1 = include, 0 = exclude
        :return:
        """
        if self.ignore_label is not None:
            assert target.shape[1] == 1, 'ignore label is not implemented for one hot encoded target variables ' \
                                         '(DC_and_CE_loss)'
            mask = (target != self.ignore_label).bool()
            # remove ignore label from target, replace with one of the known labels. It doesn't matter because we
            # ignore gradients in those areas anyway
            target_dice = torch.clone(target)
            target_dice[target == self.ignore_label] = 0
            num_fg = mask.sum()
        else:
            target_dice = target
            mask = None

        dc_loss = self.dc(net_output, target_dice, loss_mask=mask) \
            if self.weight_dice != 0 else 0
        ce_loss = self.ce(net_output, target) \
            if self.weight_ce != 0 and (self.ignore_label is None or num_fg > 0) else 0

        result = self.weight_ce * ce_loss + self.weight_dice * dc_loss
        return result


class RobustFocalLoss(nn.Module):
    """
    Focal-loss counterpart of nnU-Net's RobustCrossEntropyLoss.
 
        FL(p_t) = - alpha_t * (1 - p_t) ** gamma * log(p_t)
 
    Same conventions as RobustCrossEntropyLoss:
      * `input`  : raw logits, shape (B, C, *spatial)  -- NOT probabilities
      * `target` : (B, *spatial) or (B, 1, *spatial); float is fine, it is cast to long
 
    Behaviour notes:
      * gamma = 0 and alpha = None  ->  numerically identical to CrossEntropyLoss
      * binary lesion seg: gamma=2.0, alpha=0.25..0.5 is a sensible start
        (alpha weights the foreground, 1 - alpha the background)
      * multi-class: pass `alpha` as a per-class weight vector of length C
      * class weight is applied as `alpha`, NOT through F.cross_entropy's `weight`,
        so that the identity  p_t = exp(-CE)  stays exact.
    """
 
    def __init__(self,
                 gamma: float = 2.0,
                 alpha=None,                 # None | float (foreground weight) | per-class 1D tensor/list
                 ignore_index: int = -100,
                 reduction: str = "mean"):
        super().__init__()
        self.gamma = float(gamma)
        self.ignore_index = ignore_index
        self.reduction = reduction
 
        if alpha is None or isinstance(alpha, (float, int)):
            self.alpha = None if alpha is None else float(alpha)
            self._alpha_is_vector = False
        else:
            self.register_buffer("alpha_vec", torch.as_tensor(alpha, dtype=torch.float32))
            self._alpha_is_vector = True
 
    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        # ---- target handling (identical to RobustCrossEntropyLoss) ----
        if target.ndim == input.ndim:
            assert target.shape[1] == 1
            target = target[:, 0]
        target = target.long()
 
        # ---- per-voxel cross entropy (no reduction, no class weight) ----
        # weight is intentionally None so that p_t = exp(-ce) holds exactly.
        ce = F.cross_entropy(
            input, target,
            weight=None,
            ignore_index=self.ignore_index,
            reduction="none",
        )                                    # (B, *spatial)
 
        # ---- focal modulation ----
        pt = torch.exp(-ce)                  # softmax prob of the true class
        loss = (1.0 - pt) ** self.gamma * ce
 
        # ---- alpha weighting ----
        if self._alpha_is_vector:
            alpha_vec = self.alpha_vec.to(device=input.device, dtype=loss.dtype)
            safe_target = target.clamp_min(0)            # ignore_index -> 0 (masked out below)
            loss = loss * alpha_vec[safe_target]
        elif self.alpha is not None:
            # binary convention: alpha for foreground (class != 0), 1 - alpha for background
            fg = torch.as_tensor(self.alpha, dtype=loss.dtype, device=loss.device)
            bg = torch.as_tensor(1.0 - self.alpha, dtype=loss.dtype, device=loss.device)
            loss = loss * torch.where(target == 0, bg, fg)
 
        # ---- masked reduction (divide by #valid voxels, like CE with ignore_index) ----
        valid = (target != self.ignore_index)
        loss = loss * valid
        if self.reduction == "mean":
            return loss.sum() / valid.sum().clamp_min(1)
        elif self.reduction == "sum":
            return loss.sum()
        return loss                           # 'none'
 


class FocalTverskyLoss(nn.Module):
    def __init__(self, alpha=0.7, gamma=1.33, smooth=1e-6, include_bg=False):
        super().__init__()
        self.alpha = alpha
        self.beta = 1 - alpha
        self.gamma = gamma
        self.smooth = smooth
        self.include_bg = include_bg

    def forward(self, pred, target, weight_map=None):
        # pred: [B,2,D,H,W], target: [B,1,D,H,W]
        if pred.shape[1] == 2:
            pred = torch.softmax(pred, dim=1)[:, 1:2]
        elif pred.shape[1] == 1:
            pred = torch.sigmoid(pred)
        else:
            raise ValueError(f"Expected pred channel 1 or 2, got {pred.shape}")

        target = target.float()

        pred = pred.contiguous().view(-1)   # B*1*D*H*W
        target = target.contiguous().view(-1)   # B*1*D*H*W

        if weight_map is None:
            TP = (pred * target).sum()
            FP = ((1 - target) * pred).sum()
            FN = (target * (1 - pred)).sum()
        else:
            weight_map = weight_map.contiguous().view(-1)
            TP = (weight_map * pred * target).sum()
            FP = (weight_map * pred * (1 - target)).sum()
            FN = (weight_map * (1 - pred) * target).sum()

        tversky_index = (TP + self.smooth) / (TP + self.alpha * FP + self.beta * FN + self.smooth)
        loss = (1 - tversky_index) ** self.gamma
        return loss
    


class DC_and_CE_for_shallow_loss(nn.Module):
    def __init__(self, soft_dice_kwargs, ce_kwargs, weight_ce=1, weight_dice=1, weight_focal=0.5, ignore_label=None,
                 dice_class=SoftDiceLoss):
        """
        Weights for CE and Dice do not need to sum to one. You can set whatever you want.
        :param soft_dice_kwargs:
        :param ce_kwargs:
        :param aggregate:
        :param square_dice:
        :param weight_ce:
        :param weight_dice:
        """
        super(DC_and_CE_for_shallow_loss, self).__init__()
        if ignore_label is not None:
            ce_kwargs['ignore_index'] = ignore_label

        self.weight_dice = weight_dice
        self.weight_ce = weight_ce
        self.weight_focal = weight_focal
        self.ignore_label = ignore_label

        self.ce = RobustCrossEntropyLoss(**ce_kwargs)
        self.dc = dice_class(apply_nonlin=softmax_helper_dim1, **soft_dice_kwargs)
        self.focal = RobustFocalLoss(**ce_kwargs)

    def forward(self, net_output: torch.Tensor, target: torch.Tensor):
        """
        target must be b, c, x, y(, z) with c=1
        :param net_output:
        :param target:
        :return:
        """
        if self.ignore_label is not None:
            assert target.shape[1] == 1, 'ignore label is not implemented for one hot encoded target variables ' \
                                         '(DC_and_CE_loss)'
            mask = target != self.ignore_label
            # remove ignore label from target, replace with one of the known labels. It doesn't matter because we
            # ignore gradients in those areas anyway
            target_dice = torch.where(mask, target, 0)
            num_fg = mask.sum()
        else:
            target_dice = target
            mask = None

        dc_loss = self.dc(net_output, target_dice, loss_mask=mask) \
            if self.weight_dice != 0 else 0
        ce_loss = self.ce(net_output, target[:, 0]) \
            if self.weight_ce != 0 and (self.ignore_label is None or num_fg > 0) else 0
        focal_loss = self.focal(net_output, target[:, 0])\
            if self.weight_focal != 0 and (self.ignore_label is None or num_fg > 0) else 0

        result = self.weight_ce * ce_loss + self.weight_dice * dc_loss + self.weight_focal * focal_loss
        return result
    


class CE_and_FocalTversky_for_shallow_loss(nn.Module):
    def __init__(self, ce_kwargs, ft_kwargs, weight_ce=1, weight_ft=0.5, ignore_label=None):
        """
        Weights for CE and Focal Tversky do not need to sum to one. You can set whatever you want.
        :param ce_kwargs:
        :param ft_kwargs:
        :param weight_ce:
        :param weight_ft:
        """
        super(CE_and_FocalTversky_for_shallow_loss, self).__init__()
        if ignore_label is not None:
            ce_kwargs['ignore_index'] = ignore_label

        self.weight_ce = weight_ce
        self.weight_ft = weight_ft
        self.ignore_label = ignore_label

        self.ce = RobustCrossEntropyLoss(**ce_kwargs)
        self.ft = FocalTverskyLoss(**ft_kwargs)

    def forward(self, net_output: torch.Tensor, target: torch.Tensor, loss_mask: torch.Tensor = None):
        """
        target must be b, c, x, y(, z) with c=1
        :param net_output:
        :param target:
        :return:
        """
        if self.ignore_label is not None:
            assert target.shape[1] == 1, 'ignore label is not implemented for one hot encoded target variables ' \
                                         '(DC_and_CE_loss)'
            mask = target != self.ignore_label
            # remove ignore label from target, replace with one of the known labels. It doesn't matter because we
            # ignore gradients in those areas anyway
            num_fg = mask.sum()
        else:
            mask = None

        can_compute_loss = self.ignore_label is None or num_fg > 0

        if loss_mask is not None:
            if loss_mask.ndim == net_output.ndim - 1:
                loss_mask = loss_mask[:, None]
            loss_mask = loss_mask.to(device=net_output.device, dtype=net_output.dtype)
            if mask is not None:
                loss_mask = loss_mask * mask.to(device=net_output.device, dtype=net_output.dtype)

        if self.weight_ce != 0 and can_compute_loss:
            if loss_mask is None:
                ce_loss = self.ce(net_output, target[:, 0])
            else:
                target_ce = target[:, 0].long()
                ignore_index = self.ignore_label if self.ignore_label is not None else -100
                ce_map = F.cross_entropy(net_output, target_ce, ignore_index=ignore_index, reduction='none')
                ce_mask = loss_mask[:, 0]
                ce_loss = (ce_map * ce_mask).sum() / ce_mask.sum().clamp_min(1)
        else:
            ce_loss = 0

        if self.weight_ft != 0 and can_compute_loss:
            if mask is not None:
                target_ft = torch.where(mask, target, 0)
            else:
                target_ft = target
            ft_loss = self.ft(net_output, target_ft[:, 0], weight_map=loss_mask)
        else:
            ft_loss = 0

        result = self.weight_ce * ce_loss + self.weight_ft * ft_loss
        return result


class CenterCubeDiceLoss(nn.Module):
    def __init__(self, cube_size: int = 9, smooth: float = 1e-5, ignore_label=None):
        super().__init__()
        if cube_size < 1 or cube_size % 2 == 0:
            raise ValueError(f"cube_size must be a positive odd integer, got {cube_size}")
        self.cube_size = int(cube_size)
        self.smooth = float(smooth)
        self.ignore_label = ignore_label

    def forward(self, net_output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target_cube = self._target_to_center_cubes(target)
        pred_fg = torch.softmax(net_output, dim=1)[:, 1:2]

        if self.ignore_label is not None:
            valid_mask = (target != self.ignore_label).to(dtype=pred_fg.dtype, device=pred_fg.device)
            target_cube = target_cube * valid_mask
            pred_fg = pred_fg * valid_mask

        axes = tuple(range(2, pred_fg.ndim))
        intersect = (pred_fg * target_cube).sum(dim=axes)
        denom = pred_fg.sum(dim=axes) + target_cube.sum(dim=axes)
        dice = (2 * intersect + self.smooth) / (denom + self.smooth)
        return 1 - dice.mean()

    def _target_to_center_cubes(self, target: torch.Tensor) -> torch.Tensor:
        target_cpu = target.detach().cpu().numpy()
        cube_cpu = np.zeros(target_cpu.shape, dtype=np.float32)
        radius = self.cube_size // 2

        for b in range(target_cpu.shape[0]):
            foreground = target_cpu[b, 0] > 0
            labeled, n_components = ndimage.label(foreground)
            for component_id in range(1, n_components + 1):
                coords = np.argwhere(labeled == component_id)
                if coords.size == 0:
                    continue
                center = np.rint(coords.mean(axis=0)).astype(int)
                starts = np.maximum(center - radius, 0)
                ends = np.minimum(center + radius + 1, foreground.shape)
                cube_cpu[b, 0, starts[0]:ends[0], starts[1]:ends[1], starts[2]:ends[2]] = 1.0

        return torch.from_numpy(cube_cpu).to(device=target.device, dtype=torch.float32)