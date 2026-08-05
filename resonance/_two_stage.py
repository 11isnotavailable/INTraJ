"""
@Author: Conghao Wong
@Date: 2026-03-24 00:00:00
@LastEditors: GitHub Copilot
@LastEditTime: 2026-03-24 00:00:00
@Description: Two-stage plugin for Resonance
"""

import torch

from qpid.args import Args
from qpid.model import layers

from .__args import ResonanceArgs


class TwoStagePlugin(torch.nn.Module):
    def __init__(self, Args: Args,
                 traj_dim: int,
                 diff_feature_dim: int,
                 social_feature_dim: int,
                 *args, **kwargs) -> None:

        super().__init__(*args, **kwargs)

        self.args = Args
        self.re_args = self.args.register_subargs(ResonanceArgs, 're_args')

        self.traj_dim = traj_dim
        self.pred_frames = self.args.pred_frames
        self.diff_feature_dim = diff_feature_dim
        self.social_feature_dim = social_feature_dim

        context_dim = self.diff_feature_dim + self.social_feature_dim
        gate_context_dim = context_dim + self.traj_dim
        hidden_dim = self.args.feature_dim
        self.mode_feature_dim = hidden_dim

        self.ego_seed_fc1 = layers.Dense(self.diff_feature_dim,
                 hidden_dim,
                 torch.nn.ReLU)
        self.ego_seed_fc2 = layers.Dense(hidden_dim, hidden_dim)

        self.mode_fc1 = layers.Dense(1,
             hidden_dim,
             torch.nn.ReLU)
        self.mode_fc2 = layers.Dense(hidden_dim, self.mode_feature_dim)

        self.social_shape_fc1 = layers.Dense(hidden_dim + self.social_feature_dim + self.mode_feature_dim,
                     hidden_dim,
                     torch.nn.ReLU)
        self.social_shape_fc2 = layers.Dense(hidden_dim,
                     self.pred_frames * self.traj_dim)

        self.gate_fc1 = layers.Dense(gate_context_dim,
                 hidden_dim,
                 torch.nn.ReLU)
        self.gate_fc2 = layers.Dense(hidden_dim, self.pred_frames)

        # Attention pooling layers
        self.plan_attn = torch.nn.MultiheadAttention(self.diff_feature_dim, num_heads=1, batch_first=True)
        self.social_attn = torch.nn.MultiheadAttention(self.social_feature_dim, num_heads=1, batch_first=True)
        self.residual_attn = torch.nn.MultiheadAttention(self.traj_dim, num_heads=1, batch_first=True)

    def forward(self,
                base_prediction: torch.Tensor,
                self_bias: torch.Tensor,
                full_prediction: torch.Tensor,
                f_diff: torch.Tensor,
                re_matrix: torch.Tensor | None = None,
                *args, **kwargs) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        batch_size = full_prediction.shape[0]
        modal_count = full_prediction.shape[-3]


        # Attention pooling for plan_context
        # f_diff: [B, T, D] or [B, N, T, D] (assume [B, T, D])
        # Query: learnable or mean, here use mean as query
        plan_query = f_diff.mean(dim=-2, keepdim=True)  # [B, 1, D]
        plan_context, _ = self.plan_attn(plan_query, f_diff, f_diff)
        plan_context = plan_context.squeeze(-2)  # [B, D]
        ego_seed = self.ego_seed_fc2(self.ego_seed_fc1(plan_context))


        if re_matrix is None:
            social_context = torch.zeros(batch_size,
                                         self.social_feature_dim,
                                         device=full_prediction.device,
                                         dtype=full_prediction.dtype)
        else:
            # Attention pooling for social_context
            social_query = re_matrix.mean(dim=-2, keepdim=True)  # [B, 1, D]
            social_context, _ = self.social_attn(social_query, re_matrix, re_matrix)
            social_context = social_context.squeeze(-2)  # [B, D]

        context = torch.concat([plan_context, social_context], dim=-1)
        mode_context = torch.repeat_interleave(context[:, None, :],
                               repeats=modal_count,
                               dim=1)

        mode_ids = torch.arange(modal_count,
                    device=full_prediction.device,
                    dtype=full_prediction.dtype)
        mode_ids = mode_ids / max(modal_count, 1)
        mode_ids = mode_ids[None, :, None].repeat(batch_size, 1, 1)
        mode_feature = self.mode_fc2(self.mode_fc1(mode_ids))

        ego_seed = torch.repeat_interleave(ego_seed[:, None, :],
                           repeats=modal_count,
                           dim=1)
        social_context = torch.repeat_interleave(social_context[:, None, :],
                             repeats=modal_count,
                             dim=1)
        social_shaped_seed = torch.concat([ego_seed,
                           social_context,
                           mode_feature], dim=-1)
        plan_delta = self.social_shape_fc2(self.social_shape_fc1(social_shaped_seed))
        plan_delta = torch.reshape(plan_delta,
                       [batch_size, modal_count,
                                    self.pred_frames,
                                    self.traj_dim])

        # The planning reference first comes from an ego-only seed and is then
        # socially shaped by neighbor context and a mode token so each mode
        # owns an independent planning hypothesis.
        planning_reference = base_prediction + self_bias + plan_delta
        reactive_residual = full_prediction - planning_reference

        # Mode-specific residual summaries let the gate respond differently
        # to each candidate trajectory while keeping the shared planning context.

        # Attention pooling for residual_context
        # reactive_residual: [B, M, T, D] -> merge B*M as batch
        B, M, T, D = reactive_residual.shape
        residual_in = reactive_residual.reshape(B*M, T, D)
        residual_query = residual_in.mean(dim=1, keepdim=True)  # [B*M, 1, D]
        residual_context, _ = self.residual_attn(residual_query, residual_in, residual_in)
        residual_context = residual_context.squeeze(1).reshape(B, M, D)  # [B, M, D]
        gate_context = torch.concat([mode_context, residual_context], dim=-1)

        gate = self.gate_fc2(self.gate_fc1(gate_context))
        gate = torch.sigmoid(gate)
        gate = torch.reshape(gate, [batch_size,
                                    modal_count,
                                    self.pred_frames,
                                    1])

        final_prediction = planning_reference + gate * reactive_residual

        return final_prediction, planning_reference, gate