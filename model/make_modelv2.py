import torch
import torch.nn as nn
import torch.nn.functional as F
from .backbones.resnet import ResNet, Bottleneck
import copy
from .backbones.vit_pytorch import (
    vit_base_patch16_224_TransReID,
    vit_small_patch16_224_TransReID,
    deit_small_patch16_224_TransReID,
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
        if m.bias is not None:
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
        if m.bias is not None:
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

    def forward(self, x, *args, **kwargs):
        # pdb.set_trace()
        x = self.norm(x)
        x = self.fn(x, *args, **kwargs)
        return x

    # Projecting CLS tokens; if dimensions don't match, use a linear layer to project to the right dimension.

class ProjectInOut(nn.Module):
    """Adapter class that embeds a callable layer and handles mismatching dimensions."""

    def __init__(self, dim_outer, dim_inner, fn):
        """
        Args:
            dim_outer (int): Input/output dimension.
            dim_inner (int): Intermediate dimension expected by fn.
            fn (callable): A callable object, such as a layer.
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

    def __init__(self, dim, d_state=16, d_conv=4, expand=2, dropout=0.05, init_scale=0.01, zero_mean=True, gate_hidden_ratio=0.25, gate_bias=-2.0):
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
    """Temporal Error-Guided CLS Repair (TEG-CLS)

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
        self.branches = nn.ModuleList([TemporalCLSRepair(cfg) for _ in range(n_branch)])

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

        hidden = max(dim // 4, 32)

        # 1. 模态质量 head
        self.quality_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1)
        )

        # 2. 不确定性 head
        self.uncertainty_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1)
        )

        # 3. 融合 head
        self.fuse = nn.Sequential(
            nn.LayerNorm(4),
            nn.Linear(4, 16),
            nn.GELU(),
            nn.Linear(16, 1)
        )

    def forward(self, patch, guide_patch=None, hist_patch=None):
        h = self.mamba(self.norm(patch))

        # 单模态质量
        quality = torch.sigmoid(self.quality_head(h))

        # 不确定性 → 转为可信度
        uncertainty = torch.sigmoid(self.uncertainty_head(h))
        certainty = 1.0 - uncertainty

        # 跨模态一致性
        if guide_patch is not None:
            modal_sim = F.cosine_similarity(patch, guide_patch, dim=-1, eps=1e-6).unsqueeze(-1)
            modal_sim = (modal_sim + 1.0) / 2.0
        else:
            modal_sim = torch.ones_like(quality)

        # 历史一致性
        if hist_patch is not None:
            hist_sim = F.cosine_similarity(patch, hist_patch, dim=-1, eps=1e-6).unsqueeze(-1)
            hist_sim = (hist_sim + 1.0) / 2.0
        else:
            hist_sim = torch.ones_like(quality)

        evidence = torch.cat([quality, certainty, modal_sim, hist_sim], dim=-1)
        reliability = torch.sigmoid(self.fuse(evidence))
        return reliability

class FCEMambaPatchRepair(nn.Module):
    """CtrlFuse-inspired Flare-Aware Mamba Patch Repair.

    This module keeps the original FCE-Mamba design but adds a lightweight
    mask-prompt guided repair path.  It does not depend on SAM or extra mask
    labels.  Instead, it builds a soft prompt mask from three cues that already
    exist in the model:
        1) main-modality damage: 1 - confidence(main)
        2) cross-modal discrepancy: main patch vs TI patch
        3) optional temporal inconsistency: main patch vs history patch

    The soft prompt mask plays the role of CtrlFuse's Mask Prompt: it tells the
    repair block which patches should receive stronger TI/history/semantic repair
    and which patches should stay close to the original ViT token.
    """

    def __init__(
        self,
        dim,
        d_state=16,
        d_conv=4,
        expand=2,
        dropout=0.05,
        init_scale=0.0005,
        gamma_cap=0.0015,
        local_scale=0.25,
        ti_scale=0.7,
        hist_scale=0.8,
        history_alpha=0.2,
        use_conf=True,
        use_history=True,
        repair_start_epoch=0,
        repair_warmup_epochs=10,
        tau=0.1,
        soft_alpha=0.1,
        prompt_alpha=0.1,
        use_prompt=True,
    ):
        super().__init__()
        if Mamba is None:
            raise ImportError("mamba_ssm is not installed")

        self.history_alpha = history_alpha
        self.use_conf = use_conf
        self.use_history = use_history
        self.use_prompt = use_prompt

        self.gamma_cap = gamma_cap
        self.local_scale = local_scale
        self.ti_scale = ti_scale
        self.hist_scale = hist_scale
        self.prompt_alpha = prompt_alpha
        self.tau = max(float(tau), 1e-4)
        self.soft_alpha = float(soft_alpha)

        self.repair_start_epoch = repair_start_epoch
        self.repair_warmup_epochs = max(int(repair_warmup_epochs), 1)
        self.current_epoch = 0

        self.dropout = nn.Dropout(dropout)

        # -------------------------
        # confidence estimator
        # -------------------------
        self.conf_r = PatchConfidenceEstimator(dim, d_state, d_conv, expand, dropout)
        self.conf_n = PatchConfidenceEstimator(dim, d_state, d_conv, expand, dropout)
        self.conf_t = PatchConfidenceEstimator(dim, d_state, d_conv, expand, dropout)

        # -------------------------
        # patch context modeling by Mamba
        # -------------------------
        self.norm_main_r = nn.LayerNorm(dim)
        self.norm_main_n = nn.LayerNorm(dim)
        self.norm_t = nn.LayerNorm(dim)
        self.norm_hist = nn.LayerNorm(dim)

        self.mamba_main_r = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)
        self.mamba_main_n = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)
        self.mamba_t = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)
        self.mamba_hist = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)

        # learnable residual scales
        self.gamma_r = nn.Parameter(torch.ones(1) * init_scale)
        self.gamma_n = nn.Parameter(torch.ones(1) * init_scale)

        hidden = max(dim // 4, 64)
        local_hidden = max(dim // 4, 32)

        # -------------------------
        # patch-level router
        # route: keep / ti / hist / mix / local
        # -------------------------
        self.router_r = nn.Sequential(
            nn.LayerNorm(dim * 2 + 1),
            nn.Linear(dim * 2 + 1, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 5),
        )
        self.router_n = nn.Sequential(
            nn.LayerNorm(dim * 2 + 1),
            nn.Linear(dim * 2 + 1, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 5),
        )

        # -------------------------
        # mix expert
        # -------------------------
        self.mix_fuse_r = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Linear(dim * 3, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )
        self.mix_fuse_n = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Linear(dim * 3, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

        # -------------------------
        # local expert
        # -------------------------
        self.local_proj_r = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, local_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(local_hidden, dim),
        )
        self.local_proj_n = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, local_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(local_hidden, dim),
        )

        # -------------------------
        # CtrlFuse-style lightweight prompt path
        # -------------------------
        self.prompt_q_r = nn.Linear(dim, dim, bias=False)
        self.prompt_q_n = nn.Linear(dim, dim, bias=False)
        self.prompt_k = nn.Linear(dim, dim, bias=False)
        self.prompt_norm = nn.LayerNorm(dim)
        self.prompt_delta_r = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Linear(dim * 3, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )
        self.prompt_delta_n = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Linear(dim * 3, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )
        self.prompt_gate_bias = nn.Parameter(torch.ones(1) * -2.0)

        # conservative init: start almost identical to the original model.
        for layer in [
            self.mix_fuse_r[-1],
            self.mix_fuse_n[-1],
            self.local_proj_r[-1],
            self.local_proj_n[-1],
            self.prompt_delta_r[-1],
            self.prompt_delta_n[-1],
        ]:
            nn.init.zeros_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

        nn.init.constant_(self.router_r[-1].bias, 0.0)
        nn.init.constant_(self.router_n[-1].bias, 0.0)
        with torch.no_grad():
            self.router_r[-1].bias[0] = 2.0   # keep
            self.router_n[-1].bias[0] = 2.0
            self.router_r[-1].bias[3] = -1.0  # mix
            self.router_n[-1].bias[3] = -1.0
            self.router_r[-1].bias[4] = -2.0  # local weaker
            self.router_n[-1].bias[4] = -2.0

    def set_epoch(self, epoch):
        self.current_epoch = int(epoch)

    def _get_repair_ratio(self):
        if self.current_epoch < self.repair_start_epoch:
            return 0.0
        progress = (self.current_epoch - self.repair_start_epoch) / float(self.repair_warmup_epochs)
        return max(0.0, min(1.0, progress))

    def _history_patch(self, feat_list):
        if feat_list is None or len(feat_list) <= 1:
            return None
        hist = torch.stack([f.detach()[:, 1:, :] for f in feat_list[:-1]], dim=1)
        return hist.mean(dim=1)

    def _window_context(self, patch):
        B, P, C = patch.shape
        H = 16
        if P % H != 0:
            return patch
        W = P // H
        if H * W != P:
            return patch
        x = patch.transpose(1, 2).contiguous().view(B, C, H, W)
        x_pad = F.pad(x, pad=(1, 1, 1, 1), mode="replicate")
        ctx = F.avg_pool2d(x_pad, kernel_size=3, stride=1, padding=0)
        ctx = ctx.view(B, C, P).transpose(1, 2).contiguous()
        return ctx

    def _smooth_scalar_prompt(self, prompt):
        """Smooth a [B, P, 1] prompt on the ViT patch grid when possible."""
        if prompt.dim() != 3 or prompt.size(-1) != 1:
            return prompt
        B, P, _ = prompt.shape
        H = 16
        if P % H != 0:
            return prompt
        W = P // H
        if H * W != P:
            return prompt
        x = prompt.transpose(1, 2).contiguous().view(B, 1, H, W)
        x_pad = F.pad(x, pad=(1, 1, 1, 1), mode="replicate")
        x = F.avg_pool2d(x_pad, kernel_size=3, stride=1, padding=0)
        return x.view(B, 1, P).transpose(1, 2).contiguous()

    def _encode_patch_context(self, patch, patch_t, hist_patch, branch="R"):
        if branch == "R":
            ctx_main = self.mamba_main_r(self.norm_main_r(patch))
        else:
            ctx_main = self.mamba_main_n(self.norm_main_n(patch))
        ctx_t = self.mamba_t(self.norm_t(patch_t))
        if hist_patch is not None and self.use_history:
            ctx_hist = self.mamba_hist(self.norm_hist(hist_patch))
        else:
            ctx_hist = ctx_main.detach()
        return ctx_main, ctx_t, ctx_hist

    def _build_soft_prompt_mask(self, patch, patch_t, hist_patch, conf_main, conf_t, hist_available):
        """Build a CtrlFuse-like soft Mask Prompt from model-internal evidence."""
        if conf_main is None:
            conf_main = torch.ones(patch.size(0), patch.size(1), 1, device=patch.device, dtype=patch.dtype)
        if conf_t is None:
            conf_t = torch.ones(patch.size(0), patch.size(1), 1, device=patch.device, dtype=patch.dtype)

        damage = 1.0 - conf_main.clamp(0.0, 1.0)
        modal_sim = F.cosine_similarity(patch, patch_t, dim=-1, eps=1e-6).unsqueeze(-1)
        modal_gap = ((1.0 - modal_sim) * 0.5).clamp(0.0, 1.0)

        if hist_available and hist_patch is not None:
            hist_sim = F.cosine_similarity(patch, hist_patch, dim=-1, eps=1e-6).unsqueeze(-1)
            hist_gap = ((1.0 - hist_sim) * 0.5).clamp(0.0, 1.0)
        else:
            hist_gap = torch.zeros_like(damage)

        # Areas that look damaged in RGB/NI, disagree with TI, and have reliable TI evidence
        # receive stronger prompt weights.
        raw_prompt = damage + conf_t.clamp(0.0, 1.0) * modal_gap + 0.5 * hist_gap
        raw_prompt = raw_prompt / 2.5
        raw_prompt = raw_prompt.clamp(0.0, 1.0)

        # Sample-wise standardization keeps prompt selection adaptive across easy/hard images.
        center = raw_prompt.mean(dim=1, keepdim=True)
        spread = raw_prompt.std(dim=1, keepdim=True).clamp_min(1e-6)
        prompt = torch.sigmoid((raw_prompt - center) / (self.tau * (spread + 1e-6)))
        prompt = self._smooth_scalar_prompt(prompt)

        # Keep a small residual of the raw score to avoid all-or-nothing saturation.
        prompt = (1.0 - self.soft_alpha) * prompt + self.soft_alpha * raw_prompt
        return prompt.clamp(0.0, 1.0), raw_prompt, modal_gap, hist_gap

    def _prompt_guided_delta(self, ctx_main, ctx_t, patch, patch_t, prompt_mask, branch="R"):
        """Reference-prompt encoding + semantic delta injection."""
        eps = 1e-6
        weight = prompt_mask / (prompt_mask.sum(dim=1, keepdim=True) + eps)
        reference = 0.5 * ctx_t + 0.5 * ctx_main
        prompt_token = (weight * reference).sum(dim=1, keepdim=True)  # [B, 1, C]
        prompt_token = self.prompt_norm(prompt_token)

        if branch == "R":
            q = self.prompt_q_r(ctx_main)
            delta_head = self.prompt_delta_r
        else:
            q = self.prompt_q_n(ctx_main)
            delta_head = self.prompt_delta_n

        k = self.prompt_k(prompt_token)
        attn_score = (q * k).sum(dim=-1, keepdim=True) * (ctx_main.size(-1) ** -0.5)
        semantic_gate = torch.sigmoid(attn_score + self.prompt_gate_bias)
        prompt_gate = (semantic_gate * prompt_mask).clamp(0.0, 1.0)

        prompt_expand = prompt_token.expand(-1, patch.size(1), -1)
        prompt_delta = delta_head(torch.cat([patch, patch_t, prompt_expand], dim=-1))
        prompt_delta = self.dropout(prompt_delta)
        return prompt_delta, prompt_gate, semantic_gate, prompt_token

    def _repair_branch(
        self,
        feat_main,
        feat_t,
        hist_patch=None,
        conf_main=None,
        conf_t=None,
        flare_label=None,
        branch="R",
        return_debug=False,
    ):
        token = feat_main[:, :1, :]
        patch = feat_main[:, 1:, :]
        patch_t = feat_t[:, 1:, :]

        if hist_patch is None or (not self.use_history):
            hist_patch = patch.detach()
            hist_available = False
        else:
            hist_available = True

        if branch == "R":
            gamma = self.gamma_r
            router = self.router_r
            mix_fuse = self.mix_fuse_r
            local_proj = self.local_proj_r
        else:
            gamma = self.gamma_n
            router = self.router_n
            mix_fuse = self.mix_fuse_n
            local_proj = self.local_proj_n

        ctx_main, ctx_t, ctx_hist = self._encode_patch_context(patch, patch_t, hist_patch, branch=branch)

        delta_ti = patch_t - patch
        delta_hist = hist_patch - patch if hist_available else torch.zeros_like(patch)
        delta_mix = mix_fuse(torch.cat([ctx_main, ctx_t, ctx_hist], dim=-1))
        win_ctx = self._window_context(patch)
        delta_local = local_proj(win_ctx - patch)

        if conf_main is None:
            conf_main = torch.ones(patch.size(0), patch.size(1), 1, device=patch.device, dtype=patch.dtype)
        if conf_t is None:
            conf_t = torch.ones(patch.size(0), patch.size(1), 1, device=patch.device, dtype=patch.dtype)

        if hist_available:
            conf_hist = F.cosine_similarity(patch, hist_patch, dim=-1, eps=1e-6).unsqueeze(-1)
            conf_hist = (conf_hist + 1.0) / 2.0
        else:
            conf_hist = torch.zeros_like(conf_main)

        if self.use_conf:
            damage = 1.0 - conf_main
            repair_gate = damage * (0.5 + 0.5 * conf_t)
            if hist_available:
                repair_gate = repair_gate * (0.5 + 0.5 * conf_hist)
            repair_gate = repair_gate.clamp(0.0, 0.8)
        else:
            damage = torch.ones_like(conf_main)
            repair_gate = torch.ones_like(conf_main) * 0.5

        prompt_mask, raw_prompt, modal_gap, hist_gap = self._build_soft_prompt_mask(
            patch=patch,
            patch_t=patch_t,
            hist_patch=hist_patch,
            conf_main=conf_main,
            conf_t=conf_t,
            hist_available=hist_available,
        )

        if self.use_prompt:
            prompt_delta, prompt_gate, semantic_gate, _ = self._prompt_guided_delta(
                ctx_main=ctx_main,
                ctx_t=ctx_t,
                patch=patch,
                patch_t=patch_t,
                prompt_mask=prompt_mask,
                branch=branch,
            )
            repair_gate = (repair_gate * (1.0 + self.prompt_alpha * prompt_gate)).clamp(0.0, 0.95)
        else:
            prompt_delta = torch.zeros_like(patch)
            prompt_gate = torch.zeros_like(repair_gate)
            semantic_gate = torch.zeros_like(repair_gate)

        router_input = torch.cat([ctx_main, ctx_t, damage], dim=-1)
        route = torch.softmax(router(router_input), dim=-1)

        w_keep = route[..., 0:1]
        w_ti = route[..., 1:2]
        w_hist = route[..., 2:3]
        w_mix = route[..., 3:4]
        w_local = route[..., 4:5]

        if not hist_available:
            w_hist = torch.zeros_like(w_hist)
            route_sum = w_keep + w_ti + w_mix + w_local + 1e-6
            w_keep = w_keep / route_sum
            w_ti = w_ti / route_sum
            w_mix = w_mix / route_sum
            w_local = w_local / route_sum

        delta = (
            w_keep * torch.zeros_like(patch)
            + self.ti_scale * w_ti * delta_ti
            + self.hist_scale * self.history_alpha * w_hist * delta_hist
            + w_mix * delta_mix
            + self.local_scale * w_local * delta_local
            + self.prompt_alpha * prompt_gate * prompt_delta
        )

        gamma_eff = torch.clamp(gamma, 0.0, self.gamma_cap)
        repair_ratio = torch.tensor(self._get_repair_ratio(), device=patch.device, dtype=patch.dtype)
        repaired_patch = patch + repair_ratio * gamma_eff * repair_gate * delta

        if flare_label is not None:
            mask = flare_label.float().view(-1, 1, 1).to(patch.device)
            repaired_patch = patch * (1.0 - mask) + repaired_patch * mask

        out = torch.cat([token, repaired_patch], dim=1)

        if return_debug:
            debug_info = {
                "epoch": self.current_epoch,
                "repair_ratio": repair_ratio.detach(),
                "gamma_raw": gamma.detach(),
                "gamma_eff": gamma_eff.detach(),
                "damage_mean": damage.detach().mean(),
                "gate_mean": repair_gate.detach().mean(),
                "delta_norm": delta.detach().norm(dim=-1).mean(),
                "prompt_mask_mean": prompt_mask.detach().mean(),
                "prompt_gate_mean": prompt_gate.detach().mean(),
                "semantic_gate_mean": semantic_gate.detach().mean(),
                "modal_gap_mean": modal_gap.detach().mean(),
                "raw_prompt_mean": raw_prompt.detach().mean(),
                "w_keep_mean": w_keep.detach().mean(),
                "w_ti_mean": w_ti.detach().mean(),
                "w_hist_mean": w_hist.detach().mean(),
                "w_mix_mean": w_mix.detach().mean(),
                "w_local_mean": w_local.detach().mean(),
            }
            return out, debug_info

        return out

    def forward(
        self,
        featR,
        featN,
        featT,
        featR_hist_list=None,
        featN_hist_list=None,
        flare_label=None,
        return_debug=False,
    ):
        hist_r = self._history_patch(featR_hist_list)
        hist_n = self._history_patch(featN_hist_list)

        patch_r = featR[:, 1:, :]
        patch_n = featN[:, 1:, :]
        patch_t = featT[:, 1:, :]

        conf_r = self.conf_r(patch_r, guide_patch=patch_t, hist_patch=hist_r)
        conf_n = self.conf_n(patch_n, guide_patch=patch_t, hist_patch=hist_n)

        conf_t_r = self.conf_t(patch_t, guide_patch=patch_r.detach(), hist_patch=None)
        conf_t_n = self.conf_t(patch_t, guide_patch=patch_n.detach(), hist_patch=None)

        if return_debug:
            featR, debug_r = self._repair_branch(
                feat_main=featR,
                feat_t=featT,
                hist_patch=hist_r,
                conf_main=conf_r,
                conf_t=conf_t_r,
                flare_label=flare_label,
                branch="R",
                return_debug=True,
            )
            featN, debug_n = self._repair_branch(
                feat_main=featN,
                feat_t=featT,
                hist_patch=hist_n,
                conf_main=conf_n,
                conf_t=conf_t_n,
                flare_label=flare_label,
                branch="N",
                return_debug=True,
            )
            return featR, featN, {"R": debug_r, "N": debug_n}

        featR = self._repair_branch(
            feat_main=featR,
            feat_t=featT,
            hist_patch=hist_r,
            conf_main=conf_r,
            conf_t=conf_t_r,
            flare_label=flare_label,
            branch="R",
        )
        featN = self._repair_branch(
            feat_main=featN,
            feat_t=featT,
            hist_patch=hist_n,
            conf_main=conf_n,
            conf_t=conf_t_n,
            flare_label=flare_label,
            branch="N",
        )
        return featR, featN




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

class LearnableReliabilityFusion(nn.Module):
    def __init__(self, dim, hidden_ratio=0.25):
        super().__init__()
        hidden = max(int(dim * hidden_ratio), 64)
    # 计算每个模态的可靠性得分
        self.score_r = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.score_n = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.score_t = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))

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
        self.use_mcloss = cfg.MODEL.MCLOSS
        self.use_mfmp = cfg.MODEL.MFMP
        self.fce_soft_alpha = float(getattr(cfg.MODEL, 'FCE_SOFT_ALPHA', 0.10))
        self.fce_soft_tau = float(getattr(cfg.MODEL, 'FCE_SOFT_TAU', 0.10))
        self.fce_gate_cap = float(getattr(cfg.MODEL, 'FCE_GATE_CAP', 0.80))

        # ===== pseudo flare patch mask =====
        self.use_fce_patch_mask = bool(getattr(cfg.MODEL, 'FCE_USE_PATCH_MASK', False))
        self.fce_patch_size = int(getattr(cfg.MODEL, 'FCE_PATCH_SIZE', 16))

        self.fce_mask_bright_thr = float(getattr(cfg.MODEL, 'FCE_MASK_BRIGHT_THR', 0.85))
        self.fce_mask_bright_tau = float(getattr(cfg.MODEL, 'FCE_MASK_BRIGHT_TAU', 0.05))

        self.fce_mask_diff_k = float(getattr(cfg.MODEL, 'FCE_MASK_DIFF_K', 0.75))
        self.fce_mask_diff_tau = float(getattr(cfg.MODEL, 'FCE_MASK_DIFF_TAU', 0.05))

        self.fce_mask_gain = float(getattr(cfg.MODEL, 'FCE_MASK_GAIN', 2.0))

        print(
            'using fce patch mask: {}, patch_size={}, bright_thr={}, diff_k={}, gain={}'.format(
                self.use_fce_patch_mask,
                self.fce_patch_size,
                self.fce_mask_bright_thr,
                self.fce_mask_diff_k,
                self.fce_mask_gain
            )
        )
        print(
            'using soft fce: alpha={}, tau={}, gate cap={}'.format(
                self.fce_soft_alpha,
                self.fce_soft_tau,
                self.fce_gate_cap
            )
        )

        self.use_fce_mamba = getattr(cfg.MODEL, 'FCE_MAMBA', False)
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
                d_state=cfg.MODEL.FCE_MAMBA_D_STATE,
                d_conv=cfg.MODEL.FCE_MAMBA_D_CONV,
                expand=cfg.MODEL.FCE_MAMBA_EXPAND,
                dropout=cfg.MODEL.FCE_MAMBA_DROPOUT,
                init_scale=cfg.MODEL.FCE_MAMBA_INIT_SCALE,
                gamma_cap=cfg.MODEL.FCE_MAMBA_GAMMA_CAP,
                local_scale=cfg.MODEL.FCE_LOCAL_SCALE,
                ti_scale=cfg.MODEL.FCE_TI_SCALE,
                hist_scale=cfg.MODEL.FCE_HIST_SCALE,
                history_alpha=cfg.MODEL.FCE_HISTORY_ALPHA,
                use_conf=cfg.MODEL.FCE_USE_CONF,
                use_history=cfg.MODEL.FCE_USE_HISTORY,
                repair_start_epoch=cfg.MODEL.FCE_REPAIR_START_EPOCH,
                repair_warmup_epochs=cfg.MODEL.FCE_REPAIR_WARMUP_EPOCHS,
                tau=getattr(cfg.MODEL, 'FCE_TAU', 0.1),
                soft_alpha=getattr(cfg.MODEL, 'FCE_SOFT_ALPHA', 0.1),
                prompt_alpha=getattr(cfg.MODEL, 'FCE_PROMPT_ALPHA', 0.1),
                use_prompt=getattr(cfg.MODEL, 'FCE_USE_PROMPT', True)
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

    def get_cls_feat(self, featR, featN):

        tokenR = featR[:, 0:1]
        tokenN = featN[:, 0:1]

        featR = featR[:, 1:]
        featN = featN[:, 1:]

        featR, featN= self.cross_att(featR, featN)

        CA_comR = torch.cat([tokenR, featR], dim=1)
        CA_comN = torch.cat([tokenN, featN], dim=1)

        return  CA_comR, CA_comN


    def _select_current_frame(self, x):
        """
        支持:
        x: [B, C, H, W]
        x: [B, T, C, H, W]

        如果是序列输入，取最后一帧，与当前 featR / featN / featT 对齐。
        """
        if x.dim() == 5:
            return x[:, -1]
        return x


    def _resize_patch_mask_1d(self, patch_mask, target_patches):
        """
        patch_mask: [B, P, 1]
        target_patches: ViT patch token 数，例如 resnet_R.size(1)

        如果 patch 数不一致，用 1D interpolation 对齐，避免 shape 报错。
        """
        if patch_mask is None:
            return None

        if patch_mask.size(1) == target_patches:
            return patch_mask

        patch_mask = patch_mask.transpose(1, 2)  # [B, 1, P]
        patch_mask = F.interpolate(
            patch_mask,
            size=target_patches,
            mode='linear',
            align_corners=False
        )
        patch_mask = patch_mask.transpose(1, 2).contiguous()  # [B, target_patches, 1]
        return patch_mask


    def build_pseudo_flare_patch_mask(self, x_main, x_ti, flare_label=None):
        """
        伪 flare patch mask.

        x_main: RGB 或 NI, shape [B,C,H,W] 或 [B,T,C,H,W]
        x_ti:   TI,      shape [B,C,H,W] 或 [B,T,C,H,W]

        return:
            patch_mask: [B, P, 1], value in [0,1]

        思路:
        1. 主模态亮度过高区域更像 flare；
        2. 主模态和 TI 差异大的区域作为辅助证据；
        3. 只在 flare_label == 1 的样本上启用；
        4. 下采样到 ViT patch grid。
        """

        x_main = self._select_current_frame(x_main)
        x_ti = self._select_current_frame(x_ti)

        # 输入按照 mean/std=0.5 归一化时通常在 [-1,1]，
        # 这里还原到 [0,1]，即使不是严格 [-1,1]，clamp 后也能稳定。
        main = ((x_main + 1.0) * 0.5).clamp(0.0, 1.0)
        ti = ((x_ti + 1.0) * 0.5).clamp(0.0, 1.0)

        main_gray = main.mean(dim=1, keepdim=True)

        if ti.size(1) == 1:
            ti_gray = ti
        else:
            ti_gray = ti.mean(dim=1, keepdim=True)

        # 1. high brightness score
        bright_thr = float(getattr(self, "fce_mask_bright_thr", 0.85))
        bright_tau = max(float(getattr(self, "fce_mask_bright_tau", 0.05)), 1e-6)

        bright_score = torch.sigmoid((main_gray - bright_thr) / bright_tau)

        # 2. RGB/NI vs TI discrepancy score
        diff = torch.abs(main_gray - ti_gray)

        B = diff.size(0)
        diff_flat = diff.flatten(1)

        diff_mean = diff_flat.mean(dim=1).view(B, 1, 1, 1)
        diff_std = diff_flat.std(dim=1).view(B, 1, 1, 1).clamp_min(1e-6)

        diff_k = float(getattr(self, "fce_mask_diff_k", 0.75))
        diff_tau = max(float(getattr(self, "fce_mask_diff_tau", 0.05)), 1e-6)

        diff_thr = diff_mean + diff_k * diff_std
        diff_score = torch.sigmoid((diff - diff_thr) / diff_tau)

        # 3. combine
        # 第一版不要让 diff 单独决定 mask，否则 RGB/TI 天然模态差异会误伤。
        # 所以以 brightness 为主，diff 只增强 bright 区域。
        mask = bright_score * (0.5 + 0.5 * diff_score)

        # 4. Do NOT multiply flare_label here.
        # patch_mask only describes spatial corruption probability.
        # flare_label is applied later in cross_modal_enhancement().
        if flare_label is not None:
            flare_sum = flare_label.float().sum().detach()
        else:
            flare_sum = torch.tensor(-1.0, device=mask.device)

        # 5. image mask -> patch mask
        patch_size = int(getattr(self, "fce_patch_size", 16))

        patch_mask = F.avg_pool2d(
            mask,
            kernel_size=patch_size,
            stride=patch_size
        )

        patch_mask = patch_mask.flatten(2).transpose(1, 2).contiguous()  # [B,P,1]

        # 6. amplify patch-level soft mask
        gain = float(getattr(self, "fce_mask_gain", 2.0))
        patch_mask = (patch_mask * gain).clamp(0.0, 1.0)

        if self.training and torch.rand(1).item() < 0.005:
            if flare_label is not None:
                flare_sum_print = flare_label.float().sum().item()
                flare_mean_print = flare_label.float().mean().item()
            else:
                flare_sum_print = -1
                flare_mean_print = -1

            print(
                "[PseudoFlareMask]",
                "flare_sum:", flare_sum_print,
                "flare_mean:", flare_mean_print,
                "mean:", patch_mask.mean().item(),
                "max:", patch_mask.max().item(),
                "min:", patch_mask.min().item()
            )
        return patch_mask

    def cross_modal_enhancement(
        self,
        featR,
        featN,
        featRforlabel,
        featNforlabel,
        flare_label,
        featT,
        patch_mask_R=None,
        patch_mask_N=None,
    ):
        """
        Soft-FCE version for experiment C.

        原 hard FCE:
            raw / TI 二选一

        当前 Soft-FCE:
            raw + small gated TI residual

            R_new = R + alpha * gate_R * (T - R)
            N_new = N + alpha * gate_N * (T - N)

        注意：
        - 不使用 FCE-Mamba candidate
        - 不使用 SAM mask
        - 只对 flare_label == 1 的样本启用
        """

        tokenR = featR[:, 0:1]
        tokenN = featN[:, 0:1]

        threshold = self.threshold

        resnet_R = featR[:, 1:, :]
        resnet_N = featN[:, 1:, :]
        resnet_T = featT[:, 1:, :]

        featRforlabel = featRforlabel[:, 1:, :]
        featNforlabel = featNforlabel[:, 1:, :]

        # -----------------------------
        # 1. Soft damage gate
        # -----------------------------
        tau = float(getattr(self, "fce_soft_tau", 0.10))
        tau = max(tau, 1e-6)

        gate_cap = float(getattr(self, "fce_gate_cap", 0.80))
        gate_cap = max(0.0, min(1.0, gate_cap))

        alpha = float(getattr(self, "fce_soft_alpha", 0.10))
        alpha = max(0.0, min(1.0, alpha))

        # 原 hard mask: (feat > threshold).float()
        # 现在改成 soft gate，避免一刀切替换
        gate_R = torch.sigmoid((featRforlabel - threshold) / tau)
        gate_N = torch.sigmoid((featNforlabel - threshold) / tau)

        # -----------------------------
        # pseudo flare patch mask
        # -----------------------------
        if patch_mask_R is not None:
            patch_mask_R = patch_mask_R.to(device=gate_R.device, dtype=gate_R.dtype)
            patch_mask_R = self._resize_patch_mask_1d(
                patch_mask_R,
                target_patches=gate_R.size(1)
            )
            gate_R = gate_R * patch_mask_R

        if patch_mask_N is not None:
            patch_mask_N = patch_mask_N.to(device=gate_N.device, dtype=gate_N.dtype)
            patch_mask_N = self._resize_patch_mask_1d(
                patch_mask_N,
                target_patches=gate_N.size(1)
            )
            gate_N = gate_N * patch_mask_N

        gate_R = gate_R.clamp(0.0, gate_cap)
        gate_N = gate_N.clamp(0.0, gate_cap)

        # -----------------------------
        # 2. TI residual compensation
        # -----------------------------
        resnet_R_new = resnet_R + alpha * gate_R * (resnet_T - resnet_R)
        resnet_N_new = resnet_N + alpha * gate_N * (resnet_T - resnet_N)

        # -----------------------------
        # 3. Only apply to flare samples
        # -----------------------------
        if flare_label is not None:
            expo = flare_label.float().view(flare_label.shape[0], 1, 1).to(resnet_R.device)

            resnet_R = resnet_R_new * expo + resnet_R * (1.0 - expo)
            resnet_N = resnet_N_new * expo + resnet_N * (1.0 - expo)
        else:
            # 如果没有 flare_label，就默认全部启用。
            # 你的数据里一般有 flare_label，所以正常不会走这里。
            resnet_R = resnet_R_new
            resnet_N = resnet_N_new

        return torch.cat([tokenR, resnet_R], dim=1), torch.cat([tokenN, resnet_N], dim=1)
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
        '''
        # =====================================================
        # 第二创新点：FCE-Mamba Patch Repair
        # 放在 MFMP / 原始 FCE 之前
        # 先修 patch，再让后面的 FCE threshold / label branch 使用修复后的特征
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
        '''
        # =====================================================
        # 1. MFMP 先生成 FCE 判断特征
        # =====================================================
        feat1_forlabel, feat2_forlabel = featR, featN

        if self.use_mfmp:
            feat1_forlabel, feat2_forlabel = self.get_cls_feat(featR, featN)


        # =====================================================
        # 2. Soft-FCE: raw + small gated TI residual
        #    不再调用 FCE-Mamba candidate
        # =====================================================
        patch_mask_R = None
        patch_mask_N = None

        if self.use_fce_patch_mask:
            # RGB flare mask
            patch_mask_R = self.build_pseudo_flare_patch_mask(
                x_main=x1,
                x_ti=x3,
                flare_label=flare_label
            )

            # NI flare mask
            patch_mask_N = self.build_pseudo_flare_patch_mask(
                x_main=x2,
                x_ti=x3,
                flare_label=flare_label
            )

        if self.use_fce:
            featR, featN = self.cross_modal_enhancement(
                featR=featR,
                featN=featN,
                featRforlabel=feat1_forlabel,
                featNforlabel=feat2_forlabel,
                flare_label=flare_label,
                featT=featT,
                patch_mask_R=patch_mask_R,
                patch_mask_N=patch_mask_N,
            )
        if self.use_moe_cls and self.modality_moe is not None:
            featR, featN, featT = self.modality_moe(featR, featN, featT)
        model1, model2, model3 = self.post_process(featR, featN, featT)
        model_fusion = None

        if self.use_learnable_fusion:
            if self.training:
                featR_global = model1[1][0]
                featN_global = model2[1][0]
                featT_global = model3[1][0]
            else:
                featR_global = model1
                featN_global = model2
                featT_global = model3

            fusion_feat = self.learnable_fusion(
                featR_global,
                featN_global,
                featT_global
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


            if self.use_fce:
                return (
                    model1,
                    model2,
                    model3,
                    feat1_forlabel_token,   # FCE label token, keep it
                    score_R_label,
                    feat2_forlabel_token,   # FCE label token, keep it
                    score_N_label,
                    featR,                  # full token feature for patch loss
                    featN,                  # full token feature for patch loss
                    featT,                  # full token feature for patch loss
                    model_fusion
                )

            return model1, model2, model3, None, None, None, None, featR, featN, featT, model_fusion

        else:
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



__factory_T_type = {'vit_base_patch16_224_TransReID': vit_base_patch16_224_TransReID,'deit_base_patch16_224_TransReID': vit_base_patch16_224_TransReID,'vit_small_patch16_224_TransReID': vit_small_patch16_224_TransReID,'deit_small_patch16_224_TransReID': deit_small_patch16_224_TransReID,'vim_tiny_patch16_224_TransReID': vim_tiny_patch16_224_TransReID}

def make_model(cfg, num_class, camera_num, view_num):
    if cfg.MODEL.NAME == 'transformer':
        model = FACENet(num_class, camera_num, view_num, cfg, __factory_T_type)
        print('===========FACENet ===========')

    else:
        model = Backbone(num_class, camera_num, view_num, cfg, __factory_T_type)
        print('===========Backbone===========')
    return model
