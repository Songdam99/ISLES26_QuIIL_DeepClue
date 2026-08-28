from dynamic_network_architectures.building_blocks.helper import get_matching_batchnorm
from torch import nn

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager, ConfigurationManager
from nnunetv2.utilities.get_network_from_plans import get_network_from_plans

class nnUNetTrainerStage5(nnUNetTrainer):
    @staticmethod
    def build_network_architecture(plans_manager: PlansManager,
                                   configuration_manager: ConfigurationManager,
                                   num_input_channels: int,
                                   num_output_channels: int,
                                   enable_deep_supervision: bool = True) -> nn.Module:
        
        configuration_manager.network_arch_init_kwargs['n_stages'] = 5
        configuration_manager.network_arch_init_kwargs['features_per_stage'] = [32, 64, 128, 256, 320]
        configuration_manager.network_arch_init_kwargs['kernel_sizes'] = [[3,3,3], [3,3,3], [3,3,3], [3,3,3], [3,3,3]]
        configuration_manager.network_arch_init_kwargs['strides'] = [[1,1,1], [2,2,2], [2,2,2], [2,2,2], [2,2,2]]
        configuration_manager.network_arch_init_kwargs['n_conv_per_stage'] = [2,2,2,2,2]
        configuration_manager.network_arch_init_kwargs['n_conv_per_stage_decoder'] = [2,2,2,2]
        
        return get_network_from_plans(
            configuration_manager.network_arch_class_name,
            configuration_manager.network_arch_init_kwargs,
            configuration_manager.network_arch_init_kwargs_req_import,
            num_input_channels,
            num_output_channels,
            allow_init=True,
            deep_supervision=enable_deep_supervision
        )