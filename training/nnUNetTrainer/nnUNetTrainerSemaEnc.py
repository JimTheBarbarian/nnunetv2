from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager, PlansManager
from torch import nn
#from nnunetv2.nets.SemaNet import get_sema_bot_3d_from_plans
from nnunetv2.nets.SemaNet_Enc_2d import get_sema_enc_2d_from_plans
import numpy as np

class nnUNetTrainerSemaEnc(nnUNetTrainer):
    '''
    def _get_deep_supervision_scales(self):
        if self.enable_deep_supervision:
            # Get strides from the correct location in the configuration
            strides = self.configuration_manager.configuration['architecture']['arch_kwargs']['strides']
            
            # Calculate scales based on cumulative product of strides
            scales = []
            current_scale = np.array([1.0, 1.0])  # Start with scale of 1 for both dimensions
            
            for stride in strides[1:]:  # Skip first stride (usually [1,1])
                # Update current scale by multiplying with stride
                current_scale = current_scale * np.array(stride)
                # Create scale as 1/current_scale
                scale = (1.0 / current_scale).tolist()
                scales.append(scale)
            
            # Remove the last scale (this matches nnU-Net convention)
            if len(scales) > 0:
                scales = scales[:-1]
            
            return scales
        else:
            return None
    '''

    @staticmethod
    def build_network_architecture(plans_manager: PlansManager, dataset_json, configuration_manager:ConfigurationManager, num_input_channels,
                                   enable_deep_supervision: bool = True) -> nn.Module:
        if len(configuration_manager.patch_size) == 2:
            model = get_sema_enc_2d_from_plans(plans_manager, dataset_json, configuration_manager,num_input_channels,enable_deep_supervision)

        elif len(configuration_manager.patch_size) == 3:
            model = get_sema_bot_3d_from_plans(plans_manager, dataset_json, configuration_manager,num_input_channels,enable_deep_supervision)
            # TODO actually implement 3d sema bot

        else:
            raise NotImplementedError("Cannot handle data that is not 2D or 3D")
        

        #print("semabot: {}".format(model))
        return model
    
    
