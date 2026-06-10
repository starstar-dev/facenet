"""
FACENet full implementation with PseudoCenterFCE integration

Modifications:
- Added PseudoCenterFCE residual repair module with conf-weighted pseudo center.
- Warmup/alpha schedule for PseudoCenterFCE:
    start_epoch=20, warmup_epoch=35, max_alpha=0.28
- Integration with FCEMambaPatchRepair if enabled
- Compatible with N-branch TemporalCLSRepair
- Retains F2 baseline modules (FCE + Mamba + Temporal + PatchLoss)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .backbones.resnet import ResNet, Bottleneck
import copy
from .backbones.vit_pytorch import (
    vit_base_patch16_224_TransReID,
    vit_small_patch16_224_TransReID,
    deit_small_patch16_224_TransReID
)
from .backbones.vim.vim_adapter import vim_tiny_patch16_224_TransReID
from loss.metric_learning import Arcface, Cosface, AMSoftmax, CircleLoss
import pdb
import numpy as np
try:
    from mamba_ssm import Mamba
except ImportError:
    Mamba = None

def shuffle_unit(features, shift, group, begin=1):

    batchsize = features.size(0)
    dim = features.size(-1)
    # Shift Operation
    feature_random = torch.cat([features[:, begin-1+shift:], features[:, begin:begin-1+shift]], dim=1)
    x = feature_random
    # Patch Shuffle Operation
    try:
        x = x.view(batchsize, group, -1, dim)
    except:
        x = torch.cat([x, x[:, -2:-1, :]], dim=1)
        x = x.view(batchsize, group, -1, dim)

    x = torch.transpose(x, 1, 2).contiguous()
    x = x.view(batchsize, -1, dim)

    return x

def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_out')
        nn.init.constant_(m.bias, 0.0)

    elif classname.find('Conv') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif classname.find('BatchNorm') != -1:
        if m.affine:
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)

def weights_init_classifier(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.normal_(m.weight, std=0.001)
        if m.bias:
            nn.init.constant_(m.bias, 0.0)





def default(val, d):
    return val if val is not None else d

class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        self.inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.dim_head = dim_head

        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

        self.query_proj = nn.Linear(dim, self.inner_dim, bias=False)
        self.key_proj = nn.Linear(dim, self.inner_dim, bias=False)
        self.value_proj = nn.Linear(dim, self.inner_dim, bias=False)
        self.out_proj = nn.Linear(self.inner_dim, dim)

        self.dropout = nn.Dropout(dropout)

        self.to_out = nn.Sequential(
            nn.Linear(self.inner_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, context = None, kv_include_self = False):
        # pdb.set_trace()
        b, n, _, h = *x.shape, self.heads

        x = self.norm(x)
        context = default(context, x)

        # Project query, key, and value vectors.
        query = self.query_proj(x)
        key = self.key_proj(context)
        value = self.value_proj(context)

        # Split query, key, and value vectors into heads.
        # (b, n, h, dim_head)
        # (b, h, n, dim_head)

        query = query.view(-1,  self.heads, query.shape[1], self.dim_head)
        key = key.view(-1, self.heads, key.shape[1], self.dim_head)
        value = value.view(-1,  self.heads, value.shape[1], self.dim_head)

        attention_scores = torch.einsum('b h i d, b h j d -> b h i j', query, key) * self.scale

        attention_weights = torch.softmax(attention_scores, dim=-1)

        attention_output = torch.einsum('bhij, bhjd -> bhid', attention_weights, value)
        # pdb.set_trace()
        attention_output = attention_output.view(-1, attention_output.shape[2], self.heads * self.dim_head)
        out = self.out_proj(attention_output)

        # Apply dropout to output.
        out = self.dropout(out)
        return out
        
    
# PreNorm class for layer normalization before passing the input to another function (fn)
class PreNorm(nn.Module):    
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn
    def forward(self, x, *args,**kwargs):
        # pdb.set_trace()
        x = self.norm(x)
        x = self.fn(x, *args,**kwargs)
        return x
    
# projecting CLS tokens, if the dimensions don't match, use a linear layer to project it in the right dimension
class ProjectInOut(nn.Module):
    """
    Adapter class that embeds a callable (layer) and handles mismatching dimensions
    """
    def __init__(self, dim_outer, dim_inner, fn):
        """Args:
            dim_outer (int): Input (and output) dimension.
            dim_inner (int): Intermediate dimension (expected by fn).
            fn (callable): A callable object (like a layer).
        """
        super().__init__()
        self.fn = fn

        need_projection = dim_outer != dim_inner

        self.project_in = nn.Linear(dim_outer, dim_inner) if need_projection else nn.Identity()
        self.project_out = nn.Linear(dim_inner, dim_outer) if need_projection else nn.Identity()

    def forward(self, x, *args, **kwargs):
        """
        Args:
            *args, **kwargs: to be passed on to fn

        Notes:
            - after calling fn, the tensor has to be projected back into it's original shape   
            - fn(W_in) * W_out
        """
        x = self.project_in(x)
        x = self.fn(x, *args,**kwargs) + x
        x = self.project_out(x)
        
        return x

class CrossAttentionModuleViT(nn.Module):
    def __init__(self, dim=768):
        super(CrossAttentionModuleViT, self).__init__()

        heads = 8 if dim < 512 else 12
        while dim % heads != 0 and heads > 1:
            heads -= 1
        dim_head = dim // heads

        att = Attention(dim=dim, heads=heads, dim_head=dim_head, dropout=0.5)
        norm = PreNorm(dim=dim, fn=att)
        self.cross_att = ProjectInOut(dim_outer=dim, dim_inner=dim, fn=norm)
        self.cross_att1 = copy.deepcopy(self.cross_att)


    def forward(self, feat1, feat2):
        return self.cross_att(feat1, feat2),self.cross_att1(feat2, feat1)

class MambaRefiner(nn.Module):
    """
    CLS-guided Gated Mamba refiner for ReID.
    - protect CLS token
    - refine patch tokens with Mamba
    - use CLS-guided soft gate to suppress harmful token updates
    - weak residual scaling at init
    """
    def __init__(
        self,
        dim,
        d_state=16,
        d_conv=4,
        expand=2,
        dropout=0.05,
        init_scale=0.01,
        zero_mean=True,
        gate_hidden_ratio=0.25,
        gate_bias=-2.0
    ):
        super().__init__()
        if Mamba is None:
            raise ImportError("mamba_ssm is not installed, cannot use MambaRefiner")

        self.norm = nn.LayerNorm(dim)
        self.mamba = Mamba(
            d_model=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand
        )
        self.dropout = nn.Dropout(dropout)

        # weak residual scale
        self.gamma = nn.Parameter(torch.ones(1) * init_scale)
        self.zero_mean = zero_mean

        # CLS-guided gate
        gate_hidden = max(int(dim * gate_hidden_ratio), 32)
        self.gate_norm = nn.LayerNorm(dim * 2)
        self.gate_mlp = nn.Sequential(
            nn.Linear(dim * 2, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, 1)
        )

        # make gate small at the beginning => model starts near baseline
        nn.init.constant_(self.gate_mlp[-1].bias, gate_bias)

    def forward(self, x):
        """
        x: [B, N, C], x[:, 0] is CLS, x[:, 1:] are patch tokens
        """
        if x.dim() != 3:
            raise ValueError(f"MambaRefiner expects [B, N, C], but got {x.shape}")

        cls_token = x[:, :1, :]      # [B, 1, C]
        patch_tokens = x[:, 1:, :]   # [B, N-1, C]

        if patch_tokens.size(1) == 0:
            return x

        # Mamba delta on patch tokens
        delta = self.mamba(self.norm(patch_tokens))
        delta = self.dropout(delta)

        if self.zero_mean:
            delta = delta - delta.mean(dim=1, keepdim=True)

        # CLS-guided token gate
        cls_context = cls_token.expand(-1, patch_tokens.size(1), -1)   # [B, N-1, C]
        gate_input = torch.cat([patch_tokens, cls_context], dim=-1)    # [B, N-1, 2C]
        gate_input = self.gate_norm(gate_input)
        gate = torch.sigmoid(self.gate_mlp(gate_input))                # [B, N-1, 1]

        # gated residual update
        patch_tokens = patch_tokens + self.gamma * gate * delta
        if self.training and torch.rand(1).item() < 0.001:
            print("gate mean:", gate.mean().item(), "gate max:", gate.max().item(), "gamma:", self.gamma.item())

        out = torch.cat([cls_token, patch_tokens], dim=1)

        return out



class TemporalCLSRepair(nn.Module):
    """
    Temporal Error-Guided CLS Repair (TEG-CLS)

    核心思想：
    - 用 Mamba 建模 RGB/NI 的 CLS 时序状态 h_main
    - 用 Mamba 建模 TI 的 CLS 引导状态 h_guide
    - 显式构造 temporal state error: h_guide - h_main
    - 用 state_error + TI guide 生成 flare-aware gate
    - 只在 flare_label == 1 的样本上修复当前帧 CLS
    """
    def __init__(
        self,
        dim,
        d_state=16,
        d_conv=4,
        expand=2,
        dropout=0.05,
        init_scale=0.01,
        gate_hidden_ratio=0.25,
        gate_bias=-2.0
    ):
        super().__init__()
        if Mamba is None:
            raise ImportError("mamba_ssm is not installed, cannot use TemporalCLSRepair")

        self.norm_main = nn.LayerNorm(dim)
        self.norm_guide = nn.LayerNorm(dim)
        self.norm_error = nn.LayerNorm(dim)

        self.mamba_main = Mamba(
            d_model=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand
        )
        self.mamba_guide = Mamba(
            d_model=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand
        )

        self.dropout = nn.Dropout(dropout)

        hidden = max(int(dim * gate_hidden_ratio), 32)

        # [TEG-CLS] flare-aware repair gate:
        # 根据当前 CLS、TI 状态和 temporal state error 判断是否需要修复。
        self.gate = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Linear(dim * 3, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1)
        )
        nn.init.constant_(self.gate[-1].bias, gate_bias)

        # [TEG-CLS] error confidence:
        # state_error 越可信，修复强度越大；初始化偏保守，避免训练早期过修复。
        self.error_conf = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1)
        )
        nn.init.constant_(self.error_conf[-1].bias, gate_bias)

        # [TEG-CLS] delta head:
        # 显式融合 cur_main / h_main / h_guide / state_error，学习修复方向。
        self.fuse = nn.Sequential(
            nn.LayerNorm(dim * 4),
            nn.Linear(dim * 4, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim)
        )

        # weak residual scale，建议 TEMPORAL_INIT_SCALE 先用 0.01
        self.gamma = nn.Parameter(torch.ones(1) * init_scale)

    def forward(self, cls_seq_main, cls_seq_guide, flare_label=None):
        """
        cls_seq_main:  [B, T, C]，RGB/NI 的 CLS 序列
        cls_seq_guide: [B, T, C]，TI 的 CLS 序列
        flare_label:   [B]，只在 flare 样本上启用修复
        """
        if cls_seq_main.dim() != 3 or cls_seq_guide.dim() != 3:
            raise ValueError(
                f"TemporalCLSRepair expects [B,T,C], got {cls_seq_main.shape} and {cls_seq_guide.shape}"
            )

        dtype_backup = cls_seq_main.dtype
        cls_seq_main = cls_seq_main.float()
        cls_seq_guide = cls_seq_guide.float()

        cur_main = cls_seq_main[:, -1, :]  # 当前帧 CLS

        # Mamba temporal state
        h_main = self.mamba_main(self.norm_main(cls_seq_main))[:, -1, :]
        h_guide = self.mamba_guide(self.norm_guide(cls_seq_guide))[:, -1, :]

        # 稳定训练：限制极端状态值，避免 Mamba 早期输出过大。
        h_main = torch.clamp(h_main, min=-5.0, max=5.0)
        h_guide = torch.clamp(h_guide, min=-5.0, max=5.0)

        # [TEG-CLS] temporal state error
        state_error = self.norm_error(h_guide - h_main)

        # 修复方向：由主状态、TI 引导状态、状态误差共同决定。
        delta = self.fuse(
            torch.cat(
                [
                    cur_main,
                    h_main,
                    h_guide,
                    state_error
                ],
                dim=-1
            )
        )
        delta = self.dropout(delta)

        # flare-aware soft gate：由当前 CLS、TI 状态和 state_error 决定。
        gate = torch.sigmoid(
            self.gate(
                torch.cat(
                    [
                        cur_main,
                        h_guide,
                        state_error
                    ],
                    dim=-1
                )
            )
        )

        # error confidence：防止 state_error 噪声过大时过修复。
        err_conf = torch.sigmoid(self.error_conf(torch.abs(state_error)))

        repair_weight = gate * err_conf

        repaired = cur_main + self.gamma * repair_weight * delta

        # 只在 flare 样本上启用修复；非 flare 样本严格保持原 CLS。
        if flare_label is not None:
            mask = flare_label.float().view(-1, 1).to(cur_main.device)
            repaired = cur_main * (1.0 - mask) + repaired * mask

        if self.training and torch.rand(1).item() < 0.001:
            print(
                "[TEG-CLS]",
                "gate:", gate.mean().item(),
                "err_conf:", err_conf.mean().item(),
                "gamma:", self.gamma.item(),
                "delta_norm:", delta.norm(dim=1).mean().item()
            )

        return repaired.to(dtype_backup)



# ===== 新增 N-branch TemporalCLSRepair =====
class TemporalCLSRepairNBranch(nn.Module):
    def __init__(self, cfg, n_branch=2):
        super().__init__()
        self.n_branch = n_branch
        self.branches = nn.ModuleList([
            TemporalCLSRepair(cfg) for _ in range(n_branch)
        ])

    def forward(self, x_history, x_current):
        branch_outs = []
        for branch in self.branches:
            # 每个 branch 独立处理历史特征
            out = branch(x_history, x_current)
            branch_outs.append(out)
        # fuse 为平均输出
        fused_out = sum(branch_outs) / self.n_branch
        return fused_out

class PatchConfidenceEstimator(nn.Module):
    def __init__(self, dim, d_state=16, d_conv=4, expand=2, dropout=0.05):
        super().__init__()
        if Mamba is None:
            raise ImportError("mamba_ssm is not installed")

        self.norm = nn.LayerNorm(dim)
        self.mamba = Mamba(
            d_model=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand
        )

        self.head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, max(dim // 4, 32)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(max(dim // 4, 32), 1)
        )

    def forward(self, patch):
        h = self.mamba(self.norm(patch))
        return torch.sigmoid(self.head(h))


class FCEMambaPatchRepair(nn.Module):
    def __init__(
        self,
        dim,
        d_state=16,
        d_conv=4,
        expand=2,
        dropout=0.05,
        init_scale=0.005,
        history_alpha=0.2,
        use_conf=True,
        use_history=True
    ):
        super().__init__()
        if Mamba is None:
            raise ImportError("mamba_ssm is not installed")

        self.history_alpha = history_alpha
        self.use_conf = use_conf
        self.use_history = use_history

        self.conf_r = PatchConfidenceEstimator(dim, d_state, d_conv, expand, dropout)
        self.conf_n = PatchConfidenceEstimator(dim, d_state, d_conv, expand, dropout)
        self.conf_t = PatchConfidenceEstimator(dim, d_state, d_conv, expand, dropout)

        self.norm_r = nn.LayerNorm(dim)
        self.norm_n = nn.LayerNorm(dim)

        self.mamba_r = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)
        self.mamba_n = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)

        self.fuse_r = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Linear(dim * 3, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim)
        )

        self.fuse_n = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Linear(dim * 3, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim)
        )

        self.gate_r = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Linear(dim * 2, max(dim // 4, 32)),
            nn.GELU(),
            nn.Linear(max(dim // 4, 32), 1)
        )

        self.gate_n = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Linear(dim * 2, max(dim // 4, 32)),
            nn.GELU(),
            nn.Linear(max(dim // 4, 32), 1)
        )

        # ================================
        # 新增：adaptive voting
        # 用 patch / TI patch / 差异 来决定更信 guide_weight 还是 gate
        # ================================
        self.vote_r = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Linear(dim * 3, max(dim // 4, 32)),
            nn.GELU(),
            nn.Linear(max(dim // 4, 32), 1)
        )

        self.vote_n = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Linear(dim * 3, max(dim // 4, 32)),
            nn.GELU(),
            nn.Linear(max(dim // 4, 32), 1)
        )

        # ================================
        # 新增：Mamba 后接轻量 attention
        # ================================
        self.attn_r = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=8,
            dropout=dropout,
            batch_first=True
        )

        self.attn_n = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=8,
            dropout=dropout,
            batch_first=True
        )

        self.dropout = nn.Dropout(dropout)
        self.gamma_r = nn.Parameter(torch.ones(1) * init_scale)
        self.gamma_n = nn.Parameter(torch.ones(1) * init_scale)

    def _part_context(self, patch):
        """
        patch: [B, P, C]
        256x128, patch16 => P=16*8=128
        这里构造上下半身局部上下文，增强局部可区分性。
        """
        B, P, C = patch.shape

        H = 16
        if P % H != 0:
            return patch.mean(dim=1, keepdim=True).expand(-1, P, -1)

        W = P // H

        if H * W != P:
            return patch.mean(dim=1, keepdim=True).expand(-1, P, -1)

        x = patch.view(B, H, W, C)

        upper = x[:, :H // 2].mean(dim=(1, 2), keepdim=True)
        lower = x[:, H // 2:].mean(dim=(1, 2), keepdim=True)

        upper = upper.expand(-1, H // 2, W, -1).reshape(B, -1, C)
        lower = lower.expand(-1, H - H // 2, W, -1).reshape(B, -1, C)

        return torch.cat([upper, lower], dim=1)

    def _history_patch(self, feat_list):
        if feat_list is None or len(feat_list) <= 1:
            return None

        hist = torch.stack(
            [f.detach()[:, 1:, :] for f in feat_list[:-1]],
            dim=1
        )

        return hist.mean(dim=1)

    def _repair_branch(
        self,
        feat_main,
        feat_t,
        hist_patch,
        conf_main,
        conf_t,
        flare_label,
        branch="R"
    ):
        token = feat_main[:, :1, :]
        patch = feat_main[:, 1:, :]
        patch_t = feat_t[:, 1:, :].detach()

        if hist_patch is None:
            hist_patch = patch.detach()

        # ================================
        # 新增：part-level context
        # ================================
        part_ctx = self._part_context(patch)

        if self.use_history:
            hist_comp = patch + self.history_alpha * hist_patch + 0.1 * part_ctx
        else:
            hist_comp = patch + 0.1 * part_ctx

        if branch == "R":
            base = self.mamba_r(self.norm_r(patch))

            # Mamba + light attention
            attn_out, _ = self.attn_r(base, base, base)
            base = base + 0.1 * attn_out

            delta = self.fuse_r(torch.cat([base, patch_t, hist_comp], dim=-1))
            gate = torch.sigmoid(self.gate_r(torch.cat([patch, patch_t], dim=-1)))

            vote = torch.sigmoid(
                self.vote_r(
                    torch.cat([patch, patch_t, torch.abs(patch - patch_t)], dim=-1)
                )
            )

            gamma = self.gamma_r
        else:
            base = self.mamba_n(self.norm_n(patch))

            # Mamba + light attention
            attn_out, _ = self.attn_n(base, base, base)
            base = base + 0.1 * attn_out

            delta = self.fuse_n(torch.cat([base, patch_t, hist_comp], dim=-1))
            gate = torch.sigmoid(self.gate_n(torch.cat([patch, patch_t], dim=-1)))

            vote = torch.sigmoid(
                self.vote_n(
                    torch.cat([patch, patch_t, torch.abs(patch - patch_t)], dim=-1)
                )
            )

            gamma = self.gamma_n
        delta = self.dropout(delta)

        if self.use_conf:
            guide_weight = conf_t / (conf_main + conf_t + 1e-6)
            guide_weight = guide_weight * (1.0 - conf_main)
        else:
            guide_weight = torch.ones_like(gate)

        if flare_label is not None:
            flare_mask = flare_label.float().view(-1, 1, 1).to(patch.device)
        else:
            flare_mask = torch.ones_like(gate)

        # ================================
        # adaptive voting，不再固定 0.7 / 0.3
        # ================================
        repair_weight = flare_mask * (
            vote * guide_weight + (1.0 - vote) * gate
        )

        repair_weight = torch.clamp(repair_weight, 0.0, 1.0)

        repaired_patch = patch + gamma * repair_weight * delta

        # ================================
        # 关键：patch-to-CLS feedback
        # 你的 process_branch 只取 CLS，所以必须把 patch 修复反馈给 CLS
        # ================================
        cls_delta = repaired_patch.mean(dim=1, keepdim=True) - patch.mean(dim=1, keepdim=True)

        token = token + 0.08 * cls_delta

        out = torch.cat([token, repaired_patch], dim=1)

        return out

        

    def forward(
        self,
        featR,
        featN,
        featT,
        featR_hist_list=None,
        featN_hist_list=None,
        flare_label=None
    ):
        patch_conf_r = self.conf_r(featR[:, 1:, :])
        patch_conf_n = self.conf_n(featN[:, 1:, :])
        patch_conf_t = self.conf_t(featT[:, 1:, :])

        hist_r = self._history_patch(featR_hist_list)
        hist_n = self._history_patch(featN_hist_list)

        featR = self._repair_branch(
            feat_main=featR,
            feat_t=featT,
            hist_patch=hist_r,
            conf_main=patch_conf_r,
            conf_t=patch_conf_t,
            flare_label=flare_label,
            branch="R"
        )

        featN = self._repair_branch(
            feat_main=featN,
            feat_t=featT,
            hist_patch=hist_n,
            conf_main=patch_conf_n,
            conf_t=patch_conf_t,
            flare_label=flare_label,
            branch="N"
        )

        return featR, featN

class PseudoCenterCLS(nn.Module):
    """
    PseudoCenterCLS:
    - patch 不直接被修改；
    - 三模态 patch 生成可靠 pseudo center；
    - pseudo center 聚合成 CLS 级别 residual；
    - 只修复 RGB / NI 的 CLS token；
    - 更适合 ReID，因为最终主要使用 CLS/global feature。
    """

    def __init__(self, dim, dropout=0.05, init_scale=0.004, gate_bias=-4.2):
        super().__init__()
        hidden = max(dim // 4, 64)

        self.score = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Linear(dim * 3, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 3)
        )

        self.patch_gate = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Linear(dim * 3, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1)
        )

        self.cls_delta_r = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Linear(dim * 3, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim)
        )

        self.cls_delta_n = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Linear(dim * 3, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim)
        )

        self.cls_gate_r = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Linear(dim * 3, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1)
        )

        self.cls_gate_n = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Linear(dim * 3, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1)
        )

        self.cls_patch_reliability = nn.Sequential(
            nn.LayerNorm(dim * 4),
            nn.Linear(dim * 4, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1)
        )

        nn.init.constant_(self.cls_patch_reliability[-1].bias, gate_bias)

        nn.init.zeros_(self.cls_delta_r[-1].weight)
        nn.init.zeros_(self.cls_delta_r[-1].bias)
        nn.init.zeros_(self.cls_delta_n[-1].weight)
        nn.init.zeros_(self.cls_delta_n[-1].bias)

        nn.init.constant_(self.cls_gate_r[-1].bias, gate_bias)
        nn.init.constant_(self.cls_gate_n[-1].bias, gate_bias)
        nn.init.constant_(self.patch_gate[-1].bias, gate_bias)

        self.gamma_r = nn.Parameter(torch.ones(1) * init_scale)
        self.gamma_n = nn.Parameter(torch.ones(1) * init_scale)

    def forward(
        self,
        featR,
        featN,
        featT,
        confR=None,
        confN=None,
        confT=None,
        flare_label=None
    ):
        tokenR = featR[:, 0:1, :]
        tokenN = featN[:, 0:1, :]

        patchR = featR[:, 1:, :]
        patchN = featN[:, 1:, :]
        patchT = featT[:, 1:, :].detach()

        B, P, C = patchR.shape

        if confR is None:
            confR = torch.ones(B, P, 1, device=patchR.device, dtype=patchR.dtype)
        if confN is None:
            confN = torch.ones(B, P, 1, device=patchR.device, dtype=patchR.dtype)
        if confT is None:
            confT = torch.ones(B, P, 1, device=patchR.device, dtype=patchR.dtype)

        tri_patch = torch.cat([patchR, patchN, patchT], dim=-1)

        modal_score = self.score(tri_patch)

        modal_score = torch.cat([
            modal_score[..., 0:1] * confR.detach(),
            modal_score[..., 1:2] * confN.detach(),
            modal_score[..., 2:3] * confT.detach()
        ], dim=-1)

        modal_weight = torch.softmax(modal_score, dim=-1)

        pseudo_patch = (
            modal_weight[..., 0:1] * patchR +
            modal_weight[..., 1:2] * patchN +
            modal_weight[..., 2:3] * patchT
        )

        cls_context = 0.5 * (tokenR + tokenN)
        cls_context = cls_context.expand(-1, P, -1)

        reliability_input = torch.cat(
            [
                patchR,
                patchN,
                patchT,
                torch.abs(pseudo_patch - cls_context)
            ],
            dim=-1
        )

        patch_reliability = torch.sigmoid(
            self.cls_patch_reliability(reliability_input)
        )
        if flare_label is not None:
            flare_mask = flare_label.float().view(-1, 1, 1).to(patchR.device)
            patch_reliability = patch_reliability * flare_mask

        patch_reliability = torch.clamp(patch_reliability, 0.0, 1.0)

        denom = patch_reliability.sum(dim=1, keepdim=True).clamp(min=1e-6)
        pseudo_cls = (pseudo_patch * patch_reliability).sum(dim=1, keepdim=True) / denom

        deltaR = self.cls_delta_r(
            torch.cat([tokenR, pseudo_cls, pseudo_cls - tokenR], dim=-1)
        )
        deltaN = self.cls_delta_n(
            torch.cat([tokenN, pseudo_cls, pseudo_cls - tokenN], dim=-1)
        )

        deltaR = torch.clamp(deltaR, -2.0, 2.0)
        deltaN = torch.clamp(deltaN, -2.0, 2.0)

        gateR = torch.sigmoid(
            self.cls_gate_r(
                torch.cat([tokenR, pseudo_cls, torch.abs(pseudo_cls - tokenR)], dim=-1)
            )
        )

        gateN = torch.sigmoid(
            self.cls_gate_n(
                torch.cat([tokenN, pseudo_cls, torch.abs(pseudo_cls - tokenN)], dim=-1)
            )
        )

        if flare_label is not None:
            flare_mask = flare_label.float().view(-1, 1, 1).to(tokenR.device)
            gateR = gateR * flare_mask
            gateN = gateN * flare_mask

        gateR = torch.clamp(gateR, 0.0, 1.0)
        gateN = torch.clamp(gateN, 0.0, 1.0)

        tokenR_new = tokenR + self.gamma_r * gateR * deltaR
        tokenN_new = tokenN + self.gamma_n * gateN * deltaN

        featR_new = torch.cat([tokenR_new, patchR], dim=1)
        featN_new = torch.cat([tokenN_new, patchN], dim=1)

        return featR_new, featN_new

class PseudoCenterFCE(nn.Module):
    def __init__(self, dim, dropout=0.05, init_scale=0.005, gate_bias=-4.0, cls_feedback=0.0):
        super().__init__()
        hidden = max(dim // 4, 64)
        self.cls_feedback = cls_feedback

        self.score = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Linear(dim * 3, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 3)
        )

        self.repair_r = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Linear(dim * 3, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim)
        )

        self.repair_n = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Linear(dim * 3, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim)
        )

        self.gate_r = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Linear(dim * 3, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1)
        )

        self.gate_n = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Linear(dim * 3, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1)
        )

        # 关键1：gate 初始很小
        nn.init.constant_(self.gate_r[-1].bias, gate_bias)
        nn.init.constant_(self.gate_n[-1].bias, gate_bias)

        # 关键2：repair 最后一层置零，初始等价于不修改特征
        nn.init.zeros_(self.repair_r[-1].weight)
        nn.init.zeros_(self.repair_r[-1].bias)
        nn.init.zeros_(self.repair_n[-1].weight)
        nn.init.zeros_(self.repair_n[-1].bias)

        self.gamma_r = nn.Parameter(torch.ones(1) * init_scale)
        self.gamma_n = nn.Parameter(torch.ones(1) * init_scale)

    def forward(self, featR, featN, featT, featRforlabel=None, featNforlabel=None, flare_label=None, threshold=None):
        tokenR = featR[:, :1, :]
        tokenN = featN[:, :1, :]

        patchR = featR[:, 1:, :]
        patchN = featN[:, 1:, :]
        patchT = featT[:, 1:, :].detach()

        # 三模态伪中心
        score = self.score(torch.cat([patchR, patchN, patchT], dim=-1))
        weight = torch.softmax(score, dim=-1)

        wr = weight[..., 0:1]
        wn = weight[..., 1:2]
        wt = weight[..., 2:3]

        pseudo = wr * patchR + wn * patchN + wt * patchT

        deltaR = self.repair_r(torch.cat([patchR, pseudo, pseudo - patchR], dim=-1))
        deltaN = self.repair_n(torch.cat([patchN, pseudo, pseudo - patchN], dim=-1))

        gateR = torch.sigmoid(
            self.gate_r(torch.cat([patchR, pseudo, torch.abs(pseudo - patchR)], dim=-1))
        )
        gateN = torch.sigmoid(
            self.gate_n(torch.cat([patchN, pseudo, torch.abs(pseudo - patchN)], dim=-1))
        )

        # 关键3：MFMP mask 从 [B,P,C] 压成 [B,P,1]，避免逐通道乱修
        if featRforlabel is not None and featNforlabel is not None and threshold is not None:
            labelR = featRforlabel[:, 1:, :]
            labelN = featNforlabel[:, 1:, :]

            maskR = (labelR > threshold).float().mean(dim=-1, keepdim=True)
            maskN = (labelN > threshold).float().mean(dim=-1, keepdim=True)

            maskR = (maskR > 0.3).float()
            maskN = (maskN > 0.3).float()

            gateR = gateR * maskR
            gateN = gateN * maskN

        if flare_label is not None:
            flare_mask = flare_label.float().view(-1, 1, 1).to(patchR.device)
            gateR = gateR * flare_mask
            gateN = gateN * flare_mask

        patchR_new = patchR + self.gamma_r * gateR * deltaR
        patchN_new = patchN + self.gamma_n * gateN * deltaN

        tokenR_new = tokenR + self.cls_feedback * (
            patchR_new.mean(dim=1, keepdim=True) - patchR.mean(dim=1, keepdim=True)
        )
        tokenN_new = tokenN + self.cls_feedback * (
            patchN_new.mean(dim=1, keepdim=True) - patchN.mean(dim=1, keepdim=True)
        )

        return torch.cat([tokenR_new, patchR_new], dim=1), torch.cat([tokenN_new, patchN_new], dim=1)

class ModalityMoECLSAdapter(nn.Module):
    def __init__(self, dim=768, num_experts=4, hidden_ratio=0.25, alpha=0.005, dropout=0.05):
        super().__init__()
        hidden = max(int(dim * hidden_ratio), 64)

        self.modal_embed = nn.Embedding(3, dim)

        self.router = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, num_experts)
        )

        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, dim)
            )
            for _ in range(num_experts)
        ])

        self.alpha = nn.Parameter(torch.ones(1) * alpha)

        # 初始不破坏原模型
        for expert in self.experts:
            nn.init.zeros_(expert[-1].weight)
            if expert[-1].bias is not None:
                nn.init.zeros_(expert[-1].bias)

    def _forward_one(self, feat, modal_id):
        cls = feat[:, 0, :]
        patch = feat[:, 1:, :]

        B = cls.size(0)
        modal_ids = torch.full((B,), modal_id, dtype=torch.long, device=cls.device)

        route_input = cls + self.modal_embed(modal_ids)
        route_weight = torch.softmax(self.router(route_input), dim=-1)

        expert_outs = torch.stack([expert(cls) for expert in self.experts], dim=1)
        delta = (route_weight.unsqueeze(-1) * expert_outs).sum(dim=1)

        cls = cls + self.alpha * delta
        return torch.cat([cls.unsqueeze(1), patch], dim=1)

    def forward(self, featR, featN, featT):
        featR = self._forward_one(featR, 0)
        featN = self._forward_one(featN, 1)
        featT = self._forward_one(featT, 2)
        return featR, featN, featT

class Backbone(nn.Module):

    def __init__(self, num_classes, camera_num, view_num, cfg, factory):
        super(Backbone, self).__init__()

        model_path = cfg.MODEL.PRETRAIN_PATH
        pretrain_choice = cfg.MODEL.PRETRAIN_CHOICE
        self.cos_layer = cfg.MODEL.COS_LAYER
        self.neck = cfg.MODEL.NECK
        self.neck_feat = cfg.TEST.NECK_FEAT
        #self.in_planes = 768
        
        print('using Transformer_type: {} as a backbone'.format(cfg.MODEL.TRANSFORMER_TYPE))

        if cfg.MODEL.SIE_CAMERA:
            camera_num = camera_num
        else:
            camera_num = 0

        if cfg.MODEL.SIE_VIEW:
            view_num = view_num
        else:
            view_num = 0

        self.base = factory[cfg.MODEL.TRANSFORMER_TYPE](img_size=cfg.INPUT.SIZE_TRAIN, sie_xishu=cfg.MODEL.SIE_COE, local_feature=cfg.MODEL.JPM, camera=camera_num, view=view_num, stride_size=cfg.MODEL.STRIDE_SIZE, drop_path_rate=cfg.MODEL.DROP_PATH)
        self.in_planes = self.base.num_features
        self.direct_token_backbone = getattr(self.base, 'returns_final_tokens', False)
        
        if pretrain_choice == 'imagenet':
            self.base.load_param(model_path)
            print('Loading pretrained ImageNet model......from {}'.format(model_path))

        self.base1 = copy.deepcopy(self.base)
        self.base2 = copy.deepcopy(self.base)

        if not self.direct_token_backbone:
            block = self.base.blocks[-1]
            layer_norm = self.base.norm
            self.b1 = nn.Sequential(
                copy.deepcopy(block),
                copy.deepcopy(layer_norm)
            )
            self.b1N = copy.deepcopy(self.b1)
            self.b1T = copy.deepcopy(self.b1)
        else:
            self.b1 = None
            self.b1N = None
            self.b1T = None

        self.num_classes = num_classes
        

        self.classifier = nn.Linear(self.in_planes, self.num_classes, bias=False)
        self.classifier.apply(weights_init_classifier)

        self.classifierN = nn.Linear(self.in_planes, self.num_classes, bias=False)
        self.classifierN.apply(weights_init_classifier)

        self.classifierT = nn.Linear(self.in_planes, self.num_classes, bias=False)
        self.classifierT.apply(weights_init_classifier)


        self.bottleneck = nn.BatchNorm1d(self.in_planes)
        self.bottleneck.bias.requires_grad_(False)
        self.bottleneck.apply(weights_init_kaiming)

        self.bottleneckN = nn.BatchNorm1d(self.in_planes)
        self.bottleneckN.bias.requires_grad_(False)
        self.bottleneckN.apply(weights_init_kaiming)


        self.bottleneckT = nn.BatchNorm1d(self.in_planes)
        self.bottleneckT.bias.requires_grad_(False)
        self.bottleneckT.apply(weights_init_kaiming)


        
        
        self.shuffle_groups = cfg.MODEL.SHUFFLE_GROUP
        print('using shuffle_groups size:{}'.format(self.shuffle_groups))
        self.shift_num = cfg.MODEL.SHIFT_NUM
        print('using shift_num size:{}'.format(self.shift_num))
        self.divide_length = cfg.MODEL.DEVIDE_LENGTH
        print('using divide_length size:{}'.format(self.divide_length))
        self.rearrange = cfg.MODEL.RE_ARRANGE
        self.use_mamba_enhance = getattr(cfg.MODEL, 'MAMBA_ENHANCE', False)

        if self.use_mamba_enhance:
            self.mamba_refiner = MambaRefiner(
                dim=self.in_planes,
                d_state=getattr(cfg.MODEL, 'MAMBA_D_STATE', 16),
                d_conv=getattr(cfg.MODEL, 'MAMBA_D_CONV', 4),
                expand=getattr(cfg.MODEL, 'MAMBA_EXPAND', 2),
                dropout=getattr(cfg.MODEL, 'MAMBA_DROPOUT', 0.05),
                init_scale=getattr(cfg.MODEL, 'MAMBA_INIT_SCALE', 0.01),
                zero_mean=getattr(cfg.MODEL, 'MAMBA_ZERO_MEAN', True),
                gate_hidden_ratio=getattr(cfg.MODEL, 'MAMBA_GATE_HIDDEN_RATIO', 0.25),
                gate_bias=getattr(cfg.MODEL, 'MAMBA_GATE_BIAS', -2.0)
            )
            
        else:
            self.mamba_refiner = None
            #self.mamba_refinerN = None
            #self.mamba_refinerT = None

    
    def forward_features(self, x1, x2, x3, label=None, cam_label=None, view_label=None):
        featR = self.base(x1, cam_label=cam_label, view_label=view_label)
        featN = self.base1(x2, cam_label=cam_label, view_label=view_label)
        featT = self.base2(x3, cam_label=cam_label, view_label=view_label)

        if self.use_mamba_enhance:
            featR = self.mamba_refiner(featR)
            #featN = self.mamba_refinerN(featN)
            #featT = self.mamba_refinerT(featT)

        return featR, featN, featT
    
    def process_branch_R(self, features):
        if self.direct_token_backbone:
            b1_feat = features
        else:
            b1_feat = self.b1(features)
        global_feat = b1_feat[:, 0]

        # JPM branch
        feature_length = features.size(1) - 1
        patch_length = feature_length // self.divide_length
        token = features[:, 0:1]

        if self.rearrange:
            x = shuffle_unit(features, self.shift_num, self.shuffle_groups)
        else:
            x = features[:, 1:]

        feat = self.bottleneck(global_feat)

        if self.training:
            cls_score = self.classifier(feat)
            return [cls_score
                        ], [global_feat]  # global feature for triplet loss
        else:
            if self.neck_feat == 'after':
                return torch.cat(
                    [feat], dim=1)
            else:
                return torch.cat(
                    [global_feat], dim=1)

    def process_branch_N(self, features):
        if self.direct_token_backbone:
            b1_feat = features
        else:
            b1_feat = self.b1N(features)
        global_feat = b1_feat[:, 0] # global_Feat 只取token做分类
        # pdb.set_trace()
        # JPM branch
        feature_length = features.size(1) - 1
        patch_length = feature_length // self.divide_length
        token = features[:, 0:1]

        if self.rearrange:
            x = shuffle_unit(features, self.shift_num, self.shuffle_groups)
        else:
            x = features[:, 1:]
        
    
        feat = self.bottleneckN(global_feat)

        if self.training:
            cls_score = self.classifierN(feat)
            return [cls_score
                        ], [global_feat]  # global feature for triplet loss
        else:
            if self.neck_feat == 'after':
                return torch.cat(
                    [feat], dim=1)
            else:
                return torch.cat(
                    [global_feat], dim=1)

    def process_branch_T(self, features):
        if self.direct_token_backbone:
            b1_feat = features
        else:
            b1_feat = self.b1T(features)
        global_feat = b1_feat[:, 0]

        # JPM branch
        feature_length = features.size(1) - 1
        patch_length = feature_length // self.divide_length
        token = features[:, 0:1]

        if self.rearrange:
            x = shuffle_unit(features, self.shift_num, self.shuffle_groups)
        else:
            x = features[:, 1:]
        
        feat = self.bottleneckT(global_feat)

        
        if self.training:
            cls_score = self.classifierT(feat)
            return [cls_score
                        ], [global_feat]  # global feature for triplet loss
        else:
            if self.neck_feat == 'after':
                return torch.cat(
                    [feat], dim=1)
            else:
                return torch.cat(
                    [global_feat], dim=1)

    def post_process(self, featR, featN, featT):

        resR = self.process_branch_R(featR)
        resN = self.process_branch_N(featN)
        resT = self.process_branch_T(featT)
        
        return resR, resN, resT
        
        
    def forward(self, x1,x2,x3, label, cam_label= None, view_label=None, flare_label = None):
        
        
       
        featR, featN, featT = self.forward_features(x1,x2,x3,label,cam_label,view_label)


        model1, model2, model3 = self.post_process(featR, featN, featT)


        
        if self.training:
            return model1, model2, model3,None,None,None,None
        else:
            return torch.cat([model1,model2,model3],dim=1)
    def load_param(self, trained_path):
        param_dict = torch.load(trained_path)
        if 'state_dict' in param_dict:
            param_dict = param_dict['state_dict']
        for i in param_dict:
            self.state_dict()[i].copy_(param_dict[i])
        print('Loading pretrained model from {}'.format(trained_path))

    def load_param_finetune(self, model_path):
        param_dict = torch.load(model_path)
        for i in param_dict:
            self.state_dict()[i].copy_(param_dict[i])
        print('Loading pretrained model for finetuning from {}'.format(model_path))

class CLSTriModalCrossAttention(nn.Module):
    """
    CLS-level Tri-modal CrossAttention for F3.

    输入:
        featR, featN, featT: [B, C]
    输出:
        enhanced_R, enhanced_N, enhanced_T: [B, C]

    设计原则:
    - 只作用在 CLS / global feature 上；
    - 不改 patch token；
    - 不破坏原三分支特征；
    - 只作为 LearnableReliabilityFusion 的输入增强。
    """
    def __init__(self, dim=768, num_heads=4, dropout=0.05, init_scale=0.02):
        super().__init__()

        self.norm = nn.LayerNorm(dim)

        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.dropout = nn.Dropout(dropout)

        self.ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim)
        )

        # 小残差系数，避免一开始破坏 F2
        self.alpha_attn = nn.Parameter(torch.ones(1) * init_scale)
        self.alpha_ffn = nn.Parameter(torch.ones(1) * init_scale)

        # FFN 最后一层置零，初始更接近 identity
        nn.init.zeros_(self.ffn[-1].weight)
        nn.init.zeros_(self.ffn[-1].bias)

    def forward(self, featR, featN, featT):
        """
        featR, featN, featT: [B, C]
        """
        x = torch.stack([featR, featN, featT], dim=1)  # [B, 3, C]

        x_norm = self.norm(x)
        attn_out, _ = self.attn(
            x_norm,
            x_norm,
            x_norm,
            need_weights=False
        )

        x = x + torch.tanh(self.alpha_attn) * self.dropout(attn_out)

        ffn_out = self.ffn(x)
        x = x + torch.tanh(self.alpha_ffn) * ffn_out

        return x[:, 0, :], x[:, 1, :], x[:, 2, :]

class LearnableReliabilityFusion(nn.Module):
    def __init__(self, dim, hidden_ratio=0.25):
        super().__init__()
        hidden = max(int(dim * hidden_ratio), 64)
        # 计算每个模态的可靠性得分
        self.score_r = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )
        self.score_n = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )
        self.score_t = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, model1, model2, model3):
        model1 = F.normalize(model1, dim=1)
        model2 = F.normalize(model2, dim=1)
        model3 = F.normalize(model3, dim=1)

        sr = self.score_r(model1)
        sn = self.score_n(model2)
        st = self.score_t(model3)

        weights = torch.softmax(torch.cat([sr, sn, st], dim=1), dim=1)
        w1, w2, w3 = weights[:, 0:1], weights[:, 1:2], weights[:, 2:3]

        feat = w1 * model1 + w2 * model2 + w3 * model3
        feat = F.normalize(feat, dim=1)
        return feat




class FACENet(nn.Module):

    def __init__(self, num_classes, camera_num, view_num, cfg, factory):
        super(FACENet, self).__init__()

        model_path = cfg.MODEL.PRETRAIN_PATH
        pretrain_choice = cfg.MODEL.PRETRAIN_CHOICE
        self.cos_layer = cfg.MODEL.COS_LAYER
        self.neck = cfg.MODEL.NECK
        self.neck_feat = cfg.TEST.NECK_FEAT
        #self.in_planes = 768

        print('using Transformer_type: {} as a backbone'.format(cfg.MODEL.TRANSFORMER_TYPE))

        if cfg.MODEL.SIE_CAMERA:
            camera_num = camera_num
        else:
            camera_num = 0

        if cfg.MODEL.SIE_VIEW:
            view_num = view_num
        else:
            view_num = 0

        self.base = factory[cfg.MODEL.TRANSFORMER_TYPE](img_size=cfg.INPUT.SIZE_TRAIN, sie_xishu=cfg.MODEL.SIE_COE, local_feature=cfg.MODEL.JPM, camera=camera_num, view=view_num, stride_size=cfg.MODEL.STRIDE_SIZE, drop_path_rate=cfg.MODEL.DROP_PATH)
        self.in_planes = self.base.num_features
        self.direct_token_backbone = getattr(self.base, 'returns_final_tokens', False)
        
        if pretrain_choice == 'imagenet':
            self.base.load_param(model_path)
            print('Loading pretrained ImageNet model......from {}'.format(model_path))

        self.base1 = copy.deepcopy(self.base)
        self.base2 = copy.deepcopy(self.base)

        if not self.direct_token_backbone:
            block = self.base.blocks[-1]
            layer_norm = self.base.norm
            self.b1 = nn.Sequential(
                copy.deepcopy(block),
                copy.deepcopy(layer_norm)
            )
            self.b2 = nn.Sequential(
                copy.deepcopy(block),
                copy.deepcopy(layer_norm)
            )

            self.b1N = copy.deepcopy(self.b1)
            self.b1T = copy.deepcopy(self.b1)
            self.b2N = copy.deepcopy(self.b2)
            self.b2T = copy.deepcopy(self.b2)
        else:
            self.b1 = None
            self.b2 = None
            self.b1N = None
            self.b1T = None
            self.b2N = None
            self.b2T = None

        self.num_classes = num_classes
        

        self.classifier = nn.Linear(self.in_planes, self.num_classes, bias=False)
        self.classifier.apply(weights_init_classifier)

        self.classifierN = nn.Linear(self.in_planes, self.num_classes, bias=False)
        self.classifierN.apply(weights_init_classifier)

        self.classifierT = nn.Linear(self.in_planes, self.num_classes, bias=False)
        self.classifierT.apply(weights_init_classifier)


        self.bottleneck = nn.BatchNorm1d(self.in_planes)
        self.bottleneck.bias.requires_grad_(False)
        self.bottleneck.apply(weights_init_kaiming)

        self.bottleneckN = nn.BatchNorm1d(self.in_planes)
        self.bottleneckN.bias.requires_grad_(False)
        self.bottleneckN.apply(weights_init_kaiming)


        self.bottleneckT = nn.BatchNorm1d(self.in_planes)
        self.bottleneckT.bias.requires_grad_(False)
        self.bottleneckT.apply(weights_init_kaiming)


        self.cross_att = CrossAttentionModuleViT(dim=self.in_planes)

        ## threshold
        self.threshold = torch.nn.Parameter(torch.zeros(1))
        ##
        
        ## cls for label
        self.bottleneck_R_label = nn.BatchNorm1d(self.in_planes)
        self.bottleneck_R_label.bias.requires_grad_(False)
        self.bottleneck_R_label.apply(weights_init_kaiming)

        self.bottleneck_N_label = nn.BatchNorm1d(self.in_planes)
        self.bottleneck_N_label.bias.requires_grad_(False)
        self.bottleneck_N_label.apply(weights_init_kaiming)

        self.classifier_R_label = nn.Linear(self.in_planes, 2, bias=False)
        # self.classifier_R_label = nn.Linear(self.in_planes, 2, bias=True)
        self.classifier_R_label.apply(weights_init_classifier)

        self.classifier_N_label = nn.Linear(self.in_planes, 2, bias=False)
        # self.classifier_N_label = nn.Linear(self.in_planes, 2, bias=True)
        self.classifier_N_label.apply(weights_init_classifier)

        # Bottleneck for label
        if not self.direct_token_backbone:
            block = self.base.blocks[-1]
            layer_norm = self.base.norm
            self.b_R_label = nn.Sequential(
                copy.deepcopy(block),
                copy.deepcopy(layer_norm)
            )
            self.b_N_label = copy.deepcopy(self.b_R_label)
        else:
            self.b_R_label = None
            self.b_N_label = None



        self.shuffle_groups = cfg.MODEL.SHUFFLE_GROUP
        print('using shuffle_groups size:{}'.format(self.shuffle_groups))
        self.shift_num = cfg.MODEL.SHIFT_NUM
        print('using shift_num size:{}'.format(self.shift_num))
        self.divide_length = cfg.MODEL.DEVIDE_LENGTH
        print('using divide_length size:{}'.format(self.divide_length))
        self.rearrange = cfg.MODEL.RE_ARRANGE

        self.use_fce = cfg.MODEL.FCE

        # ---- Soft FCE (闭环自适应增强) ----
        self.use_soft_fce = getattr(cfg.MODEL, 'SOFT_FCE', False)
        print('using soft fce (closed-loop): {}'.format(self.use_soft_fce))

        if self.use_soft_fce:
            soft_fce_tau = getattr(cfg.MODEL, 'SOFT_FCE_TAU', 0.1)
            self.soft_mask_head_R = SoftFlareMaskHead(
                dim=self.in_planes, tau=soft_fce_tau
            )
            self.soft_mask_head_N = SoftFlareMaskHead(
                dim=self.in_planes, tau=soft_fce_tau
            )

        self.use_mcloss = cfg.MODEL.MCLOSS
        self.use_mfmp = cfg.MODEL.MFMP
        self.use_fce_mamba = getattr(cfg.MODEL, 'FCE_MAMBA', False)
        self.use_pseudo_fce = getattr(cfg.MODEL, 'PSEUDO_FCE', False)
        print('using pseudo center fce: {}'.format(self.use_pseudo_fce))

        if self.use_pseudo_fce:
            self.pseudo_fce = PseudoCenterCLS(
                dim=self.in_planes,
                dropout=0.05,
                init_scale=0.004,
                gate_bias=-4.2
            )
        else:
            self.pseudo_fce = None
        # ===== PseudoFCE warmup schedule =====
        self.current_epoch = 0
        self.pseudo_fce_start_epoch = getattr(cfg.MODEL, 'PSEUDO_FCE_START_EPOCH', 15)
        self.pseudo_fce_warmup_epoch = getattr(cfg.MODEL, 'PSEUDO_FCE_WARMUP_EPOCH', 30)
        self.pseudo_fce_max_alpha = getattr(cfg.MODEL, 'PSEUDO_FCE_MAX_ALPHA', 0.5)

        print(
            'pseudo fce schedule: start_epoch={}, warmup_epoch={}, max_alpha={}'.format(
                self.pseudo_fce_start_epoch,
                self.pseudo_fce_warmup_epoch,
                self.pseudo_fce_max_alpha
            )
        )
        print('using fce mamba patch repair: {}'.format(self.use_fce_mamba))

        self.use_mamba_enhance = getattr(cfg.MODEL, 'MAMBA_ENHANCE', False)
        print('using mamba enhance: {}'.format(self.use_mamba_enhance))

        # 新增：时序修复开关
        self.use_temporal_repair = getattr(cfg.MODEL, 'TEMPORAL_REPAIR', True)
        self.temporal_len = getattr(cfg.MODEL, 'TEMPORAL_LEN', 3)
        print('using temporal repair: {}, temporal len: {}'.format(
            self.use_temporal_repair, self.temporal_len
        ))

        if self.use_mamba_enhance:
            print('mamba config: d_state={}, d_conv={}, expand={}, dropout={}, init_scale={}, gate_hidden_ratio={}, gate_bias={}'.format(
                getattr(cfg.MODEL, 'MAMBA_D_STATE', 16),
                getattr(cfg.MODEL, 'MAMBA_D_CONV', 4),
                getattr(cfg.MODEL, 'MAMBA_EXPAND', 2),
                getattr(cfg.MODEL, 'MAMBA_DROPOUT', 0.05),
                getattr(cfg.MODEL, 'MAMBA_INIT_SCALE', 0.01),
                getattr(cfg.MODEL, 'MAMBA_GATE_HIDDEN_RATIO', 0.25),
                getattr(cfg.MODEL, 'MAMBA_GATE_BIAS', -2.0),
            ))
            self.mamba_refiner = MambaRefiner(
                dim=self.in_planes,
                d_state=getattr(cfg.MODEL, 'MAMBA_D_STATE', 16),
                d_conv=getattr(cfg.MODEL, 'MAMBA_D_CONV', 4),
                expand=getattr(cfg.MODEL, 'MAMBA_EXPAND', 2),
                dropout=getattr(cfg.MODEL, 'MAMBA_DROPOUT', 0.05),
                init_scale=getattr(cfg.MODEL, 'MAMBA_INIT_SCALE', 0.01),
                zero_mean=getattr(cfg.MODEL, 'MAMBA_ZERO_MEAN', True),
                gate_hidden_ratio=getattr(cfg.MODEL, 'MAMBA_GATE_HIDDEN_RATIO', 0.25),
                gate_bias=getattr(cfg.MODEL, 'MAMBA_GATE_BIAS', -2.0)
            )
        else:
            self.mamba_refiner = None

        # 新增：分别给 R / N 分支做 CLS 级时序修复
        if self.use_temporal_repair:
            '''
            self.temporal_repair_R = TemporalCLSRepair(
                dim=self.in_planes,
                d_state=getattr(cfg.MODEL, 'TEMPORAL_D_STATE', 16),
                d_conv=getattr(cfg.MODEL, 'TEMPORAL_D_CONV', 4),
                expand=getattr(cfg.MODEL, 'TEMPORAL_EXPAND', 2),
                dropout=getattr(cfg.MODEL, 'TEMPORAL_DROPOUT', 0.05),
                init_scale=getattr(cfg.MODEL, 'TEMPORAL_INIT_SCALE', 0.01),
                gate_hidden_ratio=getattr(cfg.MODEL, 'TEMPORAL_GATE_HIDDEN_RATIO', 0.25),
                gate_bias=getattr(cfg.MODEL, 'TEMPORAL_GATE_BIAS', -2.0)
            )
            '''

            # 注释掉原单分支
            # self.temporal_repair_R = TemporalCLSRepair(...)

            # 新增 N-branch TemporalCLSRepair
            self.n_branch = 2  # 可以设置 2 或 3
            self.temporal_repair_R_NBranch = nn.ModuleList([
                TemporalCLSRepair(
                    dim=self.in_planes,
                    d_state=cfg.MODEL.TEMPORAL_D_STATE,
                    d_conv=cfg.MODEL.TEMPORAL_D_CONV,
                    expand=cfg.MODEL.TEMPORAL_EXPAND,
                    dropout=0.1,  # 增加 dropout
                    init_scale=cfg.MODEL.TEMPORAL_INIT_SCALE,
                    gate_hidden_ratio=cfg.MODEL.TEMPORAL_GATE_HIDDEN_RATIO,
                    gate_bias=cfg.MODEL.TEMPORAL_GATE_BIAS
                )
                for _ in range(self.n_branch)
            ])
            self.temporal_repair_N = TemporalCLSRepair(
                dim=self.in_planes,
                d_state=getattr(cfg.MODEL, 'TEMPORAL_D_STATE', 16),
                d_conv=getattr(cfg.MODEL, 'TEMPORAL_D_CONV', 4),
                expand=getattr(cfg.MODEL, 'TEMPORAL_EXPAND', 2),
                dropout=getattr(cfg.MODEL, 'TEMPORAL_DROPOUT', 0.05),
                init_scale=getattr(cfg.MODEL, 'TEMPORAL_INIT_SCALE', 0.01),
                gate_hidden_ratio=getattr(cfg.MODEL, 'TEMPORAL_GATE_HIDDEN_RATIO', 0.25),
                gate_bias=getattr(cfg.MODEL, 'TEMPORAL_GATE_BIAS', -2.0)
            )
        else:
            self.temporal_repair_R = None
            self.temporal_repair_N = None
        if self.use_fce and self.use_fce_mamba:
            self.fce_mamba_repair = FCEMambaPatchRepair(
                dim=self.in_planes,
                d_state=getattr(cfg.MODEL, 'FCE_MAMBA_D_STATE', 16),
                d_conv=getattr(cfg.MODEL, 'FCE_MAMBA_D_CONV', 4),
                expand=getattr(cfg.MODEL, 'FCE_MAMBA_EXPAND', 2),
                dropout=getattr(cfg.MODEL, 'FCE_MAMBA_DROPOUT', 0.05),
                init_scale=getattr(cfg.MODEL, 'FCE_MAMBA_INIT_SCALE', 0.005),
                history_alpha=getattr(cfg.MODEL, 'FCE_HISTORY_ALPHA', 0.2),
                use_conf=getattr(cfg.MODEL, 'FCE_USE_CONF', True),
                use_history=getattr(cfg.MODEL, 'FCE_USE_HISTORY', True)
            )
        else:
            self.fce_mamba_repair = None
        self.use_moe_cls = getattr(cfg.MODEL, 'MOE_CLS', False)
        print('using modality-aware cls moe adapter: {}'.format(self.use_moe_cls))

        if self.use_moe_cls:
            self.modality_moe = ModalityMoECLSAdapter(
                dim=self.in_planes,
                num_experts=getattr(cfg.MODEL, 'MOE_NUM_EXPERTS', 4),
                hidden_ratio=getattr(cfg.MODEL, 'MOE_HIDDEN_RATIO', 0.25),
                alpha=getattr(cfg.MODEL, 'MOE_ALPHA', 0.005),
                dropout=getattr(cfg.MODEL, 'MOE_DROPOUT', 0.05)
            )
        else:
            self.modality_moe = None  
        self.use_cls_cross_attention = getattr(cfg.MODEL, 'CLS_CROSS_ATTENTION', False)
        print('using cls-level cross attention before fusion: {}'.format(self.use_cls_cross_attention))

        if self.use_cls_cross_attention:
            self.cls_cross_attention = CLSTriModalCrossAttention(
                dim=self.in_planes,
                num_heads=getattr(cfg.MODEL, 'CLS_CROSS_HEADS', 4),
                dropout=getattr(cfg.MODEL, 'CLS_CROSS_DROPOUT', 0.05),
                init_scale=getattr(cfg.MODEL, 'CLS_CROSS_INIT_SCALE', 0.02)
            )
        else:
            self.cls_cross_attention = None


        self.use_learnable_fusion = getattr(cfg.MODEL, 'LEARNABLE_FUSION', False)
        if self.use_learnable_fusion:
            self.learnable_fusion = LearnableReliabilityFusion(dim=self.in_planes)

            self.bottleneckFusion = nn.BatchNorm1d(self.in_planes)
            self.bottleneckFusion.bias.requires_grad_(False)
            self.bottleneckFusion.apply(weights_init_kaiming)

            self.classifierFusion = nn.Linear(self.in_planes, self.num_classes, bias=False)
            self.classifierFusion.apply(weights_init_classifier)
        else:
            self.learnable_fusion = None

    def set_epoch(self, epoch):
        self.current_epoch = int(epoch)

    def _get_pseudo_fce_alpha(self):
        # 单独测试时，如果没有设置 epoch，则默认启用 PseudoFCE
        if (not self.training) and self.current_epoch == 0:
            return float(self.pseudo_fce_max_alpha)

        if self.current_epoch < self.pseudo_fce_start_epoch:
            return 0.0

        alpha = float(self.current_epoch - self.pseudo_fce_start_epoch) / float(
            max(1, self.pseudo_fce_warmup_epoch)
        )

        alpha = max(0.0, min(alpha, 1.0))
        alpha = alpha * float(self.pseudo_fce_max_alpha)

        return alpha

    def get_cls_feat(self, featR, featN):
            
        tokenR = featR[:, 0:1]
        tokenN = featN[:, 0:1]
        
        featR = featR[:, 1:]
        featN = featN[:, 1:]
       
        featR, featN= self.cross_att(featR, featN)

        CA_comR = torch.cat([tokenR, featR], dim=1)
        CA_comN = torch.cat([tokenN, featN], dim=1)
        
        return  CA_comR, CA_comN
        
    class SoftFlareMaskHead(nn.Module):
        """
        将 MFMP 的 C 维特征映射为 [0,1] 连续火焰破坏度。
        输入: [B, P, C]  输出: [B, P, 1] sigmoid
        """
        def __init__(self, dim, hidden_ratio=0.25, dropout=0.05, tau=0.1):
            super().__init__()
            hidden = max(int(dim * hidden_ratio), 64)
            self.tau = tau
            self.norm = nn.LayerNorm(dim)
            self.mlp = nn.Sequential(
                nn.Linear(dim, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, 1)
            )
            nn.init.normal_(self.mlp[-1].weight, std=0.001)
            nn.init.constant_(self.mlp[-1].bias, -2.0)  # 初始 α ≈ 0.12
            
        def forward(self, x):
            x = self.norm(x)
            return torch.sigmoid(self.mlp(x) / self.tau)

    def cross_modal_enhancement(self, featR, featN, featRforlabel, featNforlabel, flare_label, featT):
        tokenR = featR[:, 0:1]
        tokenN = featN[:, 0:1]
        threshold = self.threshold
        resnet_R, resnet_N, resnet_T, featRforlabel, featNforlabel = featR[:,1:,:], featN[:,1:,:], featT[:,1:,:], featRforlabel[:,1:,:], featNforlabel[:,1:,:]
       
        if flare_label is not None and (1 in flare_label):
            expo = flare_label
            expo = expo.view(expo.shape[0],1,1).cuda()
            # pdb.set_trace()
            Aid_R = (featRforlabel>threshold).float() * resnet_T
            Part_R_remain = resnet_R * (featNforlabel<=threshold).float()
           
            Aid_N = (featNforlabel>threshold).float() * resnet_T
            Part_N_remain = resnet_N * (featNforlabel<=threshold).float()

            resnet_R = Aid_R + Part_R_remain
            resnet_N = Aid_N + Part_N_remain
            
            resnet_R_flare = resnet_R*expo.float() # flare_sample_feat
            resnet_R_noflare = resnet_R*(expo==0).float() # not_flare_sample_feat
            resnet_R = resnet_R_flare + resnet_R_noflare

            resnet_N_flare = resnet_N*expo.float() # flare_sample_feat
            resnet_N_noflare = resnet_N*(expo==0).float() # not_flare_sample_feat
            resnet_N = resnet_N_flare + resnet_N_noflare

        return torch.cat([tokenR,resnet_R],dim=1), torch.cat([tokenN,resnet_N],dim=1)
    
    def soft_cross_modal_enhancement(self, featR, featN, featRforlabel, featNforlabel,
                                  flare_label, featT):
        """
        Soft FCE: α·TI + (1-α)·RGB 连续混合，替代 0/1 硬替换。
        """
        tokenR, tokenN = featR[:, 0:1, :], featN[:, 0:1, :]
        patchR = featR[:, 1:, :]           # [B, P, C]
        patchN = featN[:, 1:, :]
        patchT = featT[:, 1:, :].detach()  # TI 不传梯度
        
        # MFMP 特征 → 连续 α
        mfmpR = featRforlabel[:, 1:, :]
        mfmpN = featNforlabel[:, 1:, :]
        alpha_R = self.soft_mask_head_R(mfmpR)   # [B, P, 1]
        alpha_N = self.soft_mask_head_N(mfmpN)
        
        # 软混合
        patchR_new = alpha_R * patchT + (1.0 - alpha_R) * patchR
        patchN_new = alpha_N * patchT + (1.0 - alpha_N) * patchN
        
        # 非 flare 样本强制保留原始特征
        if flare_label is not None:
            fm = flare_label.float().view(-1, 1, 1).to(patchR.device)
            patchR_new = patchR_new * fm + patchR * (1.0 - fm)
            patchN_new = patchN_new * fm + patchN * (1.0 - fm)
            alpha_R, alpha_N = alpha_R * fm, alpha_N * fm
        
        return (torch.cat([tokenR, patchR_new], dim=1),
                torch.cat([tokenN, patchN_new], dim=1),
                alpha_R, alpha_N)

    def _encode_modality_sequence(self, backbone, x, cam_label=None, view_label=None):
        """
        支持两种输入:
        1) 单帧: [B, C, H, W]
        2) 序列: [B, T, C, H, W]
        返回:
        - feats_list: 长度为 T 的 list，每个元素 shape [B, N, C]
        """
        if x.dim() == 4:
            feat = backbone(x, cam_label=cam_label, view_label=view_label)
            return [feat]

        if x.dim() != 5:
            raise ValueError(f"Expected x dim 4 or 5, got {x.shape}")

        B, T, C, H, W = x.shape
        feats = []
        for t in range(T):
            feat_t = backbone(x[:, t], cam_label=cam_label, view_label=view_label)
            feats.append(feat_t)
        return feats
    '''
    def _apply_temporal_cls_repair(self, feat_list_main, feat_list_guide, flare_label, repair_module):
        """
        feat_list_main: 例如 RGB 或 NI 的 token list
        feat_list_guide: 例如 TI 的 token list
        返回修复后的“当前帧 token”
        """
        cur_feat = feat_list_main[-1]

        if len(feat_list_main) <= 1 or repair_module is None:
            return cur_feat

        cls_seq_main = torch.stack([f[:, 0, :] for f in feat_list_main], dim=1)   # [B,T,C]
        cls_seq_guide = torch.stack([f[:, 0, :] for f in feat_list_guide], dim=1) # [B,T,C]

        repaired_cls = repair_module(cls_seq_main, cls_seq_guide, flare_label)

        out = cur_feat.clone()
        out[:, 0, :] = repaired_cls
        return out


        # 在 FACENet 内新增方法
    '''
    def _apply_temporal_cls_repair(self, feat_list_main, feat_list_guide, flare_label, repair_modules):
        """
        支持 N-branch TemporalCLSRepair
        repair_modules: nn.ModuleList
        """
        cur_feat = feat_list_main[-1]
        if len(feat_list_main) <= 1 or repair_modules is None:
            return cur_feat

        cls_seq_main = torch.stack([f[:, 0, :] for f in feat_list_main], dim=1)
        cls_seq_guide = torch.stack([f[:, 0, :] for f in feat_list_guide], dim=1)

        # 多分支输出求平均
        repaired_list = []
        for repair in repair_modules:
            repaired_list.append(repair(cls_seq_main, cls_seq_guide, flare_label))

        repaired_cls = sum(repaired_list) / len(repaired_list)
        out = cur_feat.clone()
        out[:, 0, :] = repaired_cls
        return out
    def forward_features(self, x1, x2, x3, label=None, cam_label=None, view_label=None, flare_label=None):
        # RGB 走时序
        featR_list = self._encode_modality_sequence(
            self.base, x1, cam_label=cam_label, view_label=view_label
        )

        # NI / TI 只取当前帧
        if x2.dim() == 5:
            x2_cur = x2[:, -1]
        else:
            x2_cur = x2

        if x3.dim() == 5:
            x3_cur = x3[:, -1]
        else:
            x3_cur = x3

        featN = self.base1(x2_cur, cam_label=cam_label, view_label=view_label)
        featT = self.base2(x3_cur, cam_label=cam_label, view_label=view_label)

        # 当前帧 RGB token
        featR = featR_list[-1]

        # 只对 RGB 做时序 CLS 修复，且用当前 TI 引导
        '''
        if self.use_temporal_repair and self.temporal_repair_R is not None and len(featR_list) > 1:
            featT_list = [featT for _ in range(len(featR_list))]
            featR = self._apply_temporal_cls_repair(
                feat_list_main=featR_list,
                feat_list_guide=featT_list,
                flare_label=flare_label,
                repair_module=self.temporal_repair_R
            )
        '''

        # 使用 N-branch TemporalCLSRepair
        if self.use_temporal_repair and self.temporal_repair_R_NBranch is not None and len(featR_list) > 1:
            featT_list_dup = [featT for _ in range(len(featR_list))]
            featR = self._apply_temporal_cls_repair(
                feat_list_main=featR_list,
                feat_list_guide=featT_list_dup,
                flare_label=flare_label,
                repair_modules=self.temporal_repair_R_NBranch
            )
        
        # 原 token-level MambaRefiner 保留，用于 RGB patch 弱增强
        if self.use_mamba_enhance and self.mamba_refiner is not None:
            featR = self.mamba_refiner(featR)

        return featR, featN, featT, featR_list
    
    def process_branch_R(self, features):
        if self.direct_token_backbone:
            b1_feat = features
        else:
            b1_feat = self.b1(features)
        global_feat = b1_feat[:, 0]


        feat = self.bottleneck(global_feat)

        if self.training:
            cls_score = self.classifier(feat)
            return [cls_score
                        ], [global_feat]  # global feature for triplet loss
        else:
            if self.neck_feat == 'after':
                return torch.cat(
                    [feat], dim=1)
            else:
                return torch.cat(
                    [global_feat], dim=1)
    '''
    def process_branch_N(self, features):
        if self.direct_token_backbone:
            b1_feat = features
        else:
            b1_feat = self.b1N(features)
        global_feat = b1_feat[:, 0] # global_Feat
    
        feat = self.bottleneckN(global_feat)

        if self.training:
            cls_score = self.classifierN(feat)
            return [cls_score
                        ], [global_feat]  # global feature for triplet loss
        else:
            if self.neck_feat == 'after':
                return torch.cat(
                    [feat], dim=1)
            else:
                return torch.cat(
                    [global_feat], dim=1)
    '''

    def process_branch_N(self, features):
        if self.direct_token_backbone:
            b1_feat = features
        else:
            b1_feat = self.b1N(features)

        if not torch.isfinite(b1_feat).all():
            print("[NaN] b1_feat in N branch")
            print("b1_feat min/max:", b1_feat.nan_to_num().min().item(), b1_feat.nan_to_num().max().item())
            raise RuntimeError("N branch b1_feat has NaN/Inf")

        global_feat = b1_feat[:, 0]

        if not torch.isfinite(global_feat).all():
            print("[NaN] global_feat in N branch")
            print("global_feat min/max:", global_feat.nan_to_num().min().item(), global_feat.nan_to_num().max().item())
            raise RuntimeError("N branch global_feat has NaN/Inf")

        feat = self.bottleneckN(global_feat)

        if not torch.isfinite(feat).all():
            print("[NaN] feat after bottleneckN")
            print("feat min/max:", feat.nan_to_num().min().item(), feat.nan_to_num().max().item())
            raise RuntimeError("N branch feat has NaN/Inf")

        if self.training:
            cls_score = self.classifierN(feat)

            if not torch.isfinite(cls_score).all():
                print("[NaN] cls_score in N branch")
                print("cls_score min/max:", cls_score.nan_to_num().min().item(), cls_score.nan_to_num().max().item())
                raise RuntimeError("N branch cls_score has NaN/Inf")

            return [cls_score], [global_feat]
        else:
            if self.neck_feat == 'after':
                return torch.cat([feat], dim=1)
            else:
                return torch.cat([global_feat], dim=1)
    def process_branch_T(self, features):
        if self.direct_token_backbone:
            b1_feat = features
        else:
            b1_feat = self.b1T(features)
        global_feat = b1_feat[:, 0]
        
        feat = self.bottleneckT(global_feat)

        if self.training:
            cls_score = self.classifierT(feat)
            return [cls_score
                        ], [global_feat]  # global feature for triplet loss
        else:
            if self.neck_feat == 'after':
                return torch.cat(
                    [feat], dim=1)
            else:
                return torch.cat(
                    [global_feat], dim=1)

    def post_process(self, featR, featN, featT):

        resR = self.process_branch_R(featR)
        resN = self.process_branch_N(featN)
        resT = self.process_branch_T(featT)
        
        return resR, resN, resT

    def dynamic_reliability_fusion(self, model1, model2, model3):
        # model1/model2/model3 分别是 R/N/T 三个模态的测试特征 [B, C]

        model1 = F.normalize(model1, dim=1)
        model2 = F.normalize(model2, dim=1)
        model3 = F.normalize(model3, dim=1)

        # 计算模态之间的一致性，相似度越高，说明该模态越可靠
        sim12 = (model1 * model2).sum(dim=1, keepdim=True)
        sim13 = (model1 * model3).sum(dim=1, keepdim=True)
        sim23 = (model2 * model3).sum(dim=1, keepdim=True)

        r1 = sim12 + sim13
        r2 = sim12 + sim23
        r3 = sim13 + sim23

        weights = torch.softmax(torch.cat([r1, r2, r3], dim=1), dim=1)

        w1 = weights[:, 0:1]
        w2 = weights[:, 1:2]
        w3 = weights[:, 2:3]

        feat = w1 * model1 + w2 * model2 + w3 * model3
        feat = F.normalize(feat, dim=1)

        return feat  
        
    def forward(self, x1, x2, x3, label, cam_label=None, view_label=None, flare_label=None):

        featR, featN, featT, featR_list = self.forward_features(
            x1, x2, x3, label, cam_label, view_label, flare_label
        )

        if self.use_mamba_enhance:
            if not torch.isfinite(featR).all():
                print("[NaN] featR right after mamba_refiner")
                print("featR shape:", featR.shape)
                print("featR min/max:", featR.nan_to_num().min().item(), featR.nan_to_num().max().item())
                raise RuntimeError("featR after mamba_refiner has NaN/Inf")

        if not torch.isfinite(featN).all():
            print("[NaN] featN right after backbone")
            print("featN shape:", featN.shape)
            print("featN min/max:", featN.nan_to_num().min().item(), featN.nan_to_num().max().item())
            raise RuntimeError("featN from backbone has NaN/Inf")

        # =====================================================
        # FCE-Mamba Patch Repair
        # 放在 MFMP / 原始 FCE 之前
        # =====================================================
        if self.use_fce and self.use_fce_mamba and self.fce_mamba_repair is not None:
            featR, featN = self.fce_mamba_repair(
                featR=featR,
                featN=featN,
                featT=featT,
                featR_hist_list=featR_list,
                featN_hist_list=None,
                flare_label=flare_label
            )

        feat1_forlabel, feat2_forlabel = featR, featN

        if self.use_mfmp:
            feat1_forlabel, feat2_forlabel = self.get_cls_feat(featR, featN)

        if self.use_fce:
            if self.use_soft_fce:
                # ---- 闭环 Soft-FCE ----
                featR, featN, alpha_R, alpha_N = self.soft_cross_modal_enhancement(
                    featR, featN, feat1_forlabel, feat2_forlabel, flare_label, featT
                )
                self._last_alpha_R = alpha_R  # 供训练脚本中 KL feedback 读取
                self._last_alpha_N = alpha_N
            else:
                # ---- 原版 Hard-FCE (兼容) ----
                featR, featN = self.cross_modal_enhancement(
                    featR, featN, feat1_forlabel, feat2_forlabel, flare_label, featT
                )

            if self.use_pseudo_fce and self.pseudo_fce is not None:
                alpha = self._get_pseudo_fce_alpha()

                # alpha=0 时完全使用原始 FCE，不计算 PseudoFCE，避免前期乱修
                if alpha <= 0.0:
                    featR, featN = featR_ori, featN_ori
                else:
                    featR_pseudo, featN_pseudo = self.pseudo_fce(
                        featR=featR,
                        featN=featN,
                        featT=featT,
                        flare_label=flare_label
                    )

                    featR = featR_ori * (1.0 - alpha) + featR_pseudo * alpha
                    featN = featN_ori * (1.0 - alpha) + featN_pseudo * alpha

                    if self.training and torch.rand(1).item() < 0.001:
                        print(
                            "[PseudoFCE alpha]",
                            "epoch:", self.current_epoch,
                            "alpha:", alpha
                        )
            else:
                featR, featN = featR_ori, featN_ori

        if self.use_moe_cls and self.modality_moe is not None:
            featR, featN, featT = self.modality_moe(featR, featN, featT)

        # 三个模态各自的 CLS 分类/Triplet 分支
        model1, model2, model3 = self.post_process(featR, featN, featT)

        # =====================================================
        # Learnable Reliability Fusion
        # 训练：生成 model_fusion，给 train.py 里的 loss_fn 使用
        # 测试：直接返回 fusion_feat 作为最终检索特征
        # =====================================================
        model_fusion = None
        fusion_feat = None

        if self.use_learnable_fusion and self.learnable_fusion is not None:
            if self.training:
                featR_global = model1[1][0]
                featN_global = model2[1][0]
                featT_global = model3[1][0]
            else:
                featR_global = model1
                featN_global = model2
                featT_global = model3

            # =====================================================
            # F3: CLS-level CrossAttention before Learnable Fusion
            # 只增强 fusion 分支，不改变原 model1/model2/model3
            # =====================================================
            if self.use_cls_cross_attention and self.cls_cross_attention is not None:
                featR_for_fusion, featN_for_fusion, featT_for_fusion = self.cls_cross_attention(
                    featR_global,
                    featN_global,
                    featT_global
                )
            else:
                featR_for_fusion = featR_global
                featN_for_fusion = featN_global
                featT_for_fusion = featT_global

            fusion_feat = self.learnable_fusion(
                featR_for_fusion,
                featN_for_fusion,
                featT_for_fusion
            )

            if self.training:
                fusion_feat_bn = self.bottleneckFusion(fusion_feat)
                fusion_score = self.classifierFusion(fusion_feat_bn)
                model_fusion = ([fusion_score], [fusion_feat])

        score_R_label = None
        score_N_label = None
        feat1_forlabel_token = None
        feat2_forlabel_token = None

        if self.training:
            if self.use_fce:
                if not self.direct_token_backbone:
                    feat1_forlabel = self.b_R_label(feat1_forlabel)
                feat1_forlabel_token = feat1_forlabel[:, 0]
                feat1_forlabel_token_bn = self.bottleneck_R_label(feat1_forlabel_token)
                score_R_label = self.classifier_R_label(feat1_forlabel_token_bn)

                if not self.direct_token_backbone:
                    feat2_forlabel = self.b_N_label(feat2_forlabel)
                feat2_forlabel_token = feat2_forlabel[:, 0]
                feat2_forlabel_token_bn = self.bottleneck_N_label(feat2_forlabel_token)
                score_N_label = self.classifier_N_label(feat2_forlabel_token_bn)

                return (
                    model1,
                    model2,
                    model3,
                    feat1_forlabel_token,   # FCE label token
                    score_R_label,
                    feat2_forlabel_token,   # FCE label token
                    score_N_label,
                    featR,                  # full token feature for patch loss
                    featN,                  # full token feature for patch loss
                    featT,                  # full token feature for patch loss
                    model_fusion            # learnable fusion branch, may be None
                )

            return (
                model1,
                model2,
                model3,
                None,
                None,
                None,
                None,
                featR,
                featN,
                featT,
                model_fusion
            )

        # 测试阶段：如果开启 Learnable Fusion，就用融合后的 CLS 作为最终检索特征
        if self.use_learnable_fusion and self.learnable_fusion is not None and fusion_feat is not None:
            return torch.cat([model1, model2, model3, fusion_feat], dim=1)
            #return fusion_feat
        return torch.cat([model1, model2, model3], dim=1)

    def load_param(self, trained_path):
        param_dict = torch.load(trained_path)
        if 'state_dict' in param_dict:
            param_dict = param_dict['state_dict']
        for i in param_dict:
            self.state_dict()[i].copy_(param_dict[i])
        print('Loading pretrained model from {}'.format(trained_path))

    def load_param_finetune(self, model_path):
        param_dict = torch.load(model_path)
        for i in param_dict:
            self.state_dict()[i].copy_(param_dict[i])
        print('Loading pretrained model for finetuning from {}'.format(model_path))
  
           
__factory_T_type = {
    'vit_base_patch16_224_TransReID': vit_base_patch16_224_TransReID,
    'deit_base_patch16_224_TransReID': vit_base_patch16_224_TransReID,
    'vit_small_patch16_224_TransReID': vit_small_patch16_224_TransReID,
    'deit_small_patch16_224_TransReID': deit_small_patch16_224_TransReID,
    'vim_tiny_patch16_224_TransReID': vim_tiny_patch16_224_TransReID
}

def make_model(cfg, num_class, camera_num, view_num):
    if cfg.MODEL.NAME == 'transformer':
        model = FACENet(num_class, camera_num, view_num, cfg, __factory_T_type)
        print('===========FACENet ===========')
        
    else:
        model = Backbone(num_class, cfg)
        print('===========Backbone===========')
    return model
