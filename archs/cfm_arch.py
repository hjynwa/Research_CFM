"""BasicSR architecture registration for CFM."""
import torch.nn as nn

from basicsr.utils.registry import ARCH_REGISTRY
from archs.conditioning import LQConditionEncoder
from archs.dit import DisplacementDiT


@ARCH_REGISTRY.register()
class CFMNet(nn.Module):
    def __init__(self, code_dim, encoder_config, input_range, hidden_size=512,
                 depth=8, num_heads=8, mlp_ratio=4., time_embed_dim=256, dropout=0.):
        super().__init__()
        self.conditioner = LQConditionEncoder(encoder_config, code_dim, hidden_size, input_range)
        self.dit = DisplacementDiT(code_dim, hidden_size, depth, num_heads,
                                   mlp_ratio, time_embed_dim, dropout)

    def initialize_condition_from_stage1(self, stage1):
        stage1.copy_condition_encoder_weights(self.conditioner)

    def encode_condition(self, lq, grid_hw):
        return self.conditioner(lq, grid_hw)

    def predict_displacement(self, current, source, condition, t, grid_hw):
        return self.dit(current, source, condition, t, grid_hw)

    def forward(self, lq, current, source, t, grid_hw):
        condition = self.encode_condition(lq, grid_hw)
        return self.predict_displacement(current, source, condition, t, grid_hw)
