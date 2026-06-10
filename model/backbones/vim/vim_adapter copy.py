# model/backbones/vim_adapter.py
import math
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import trunc_normal_

from .models_mamba import VisionMamba

try:
    from mamba_ssm.ops.triton.layer_norm import RMSNorm, layer_norm_fn, rms_norm_fn
except ImportError:
    RMSNorm = None
    layer_norm_fn = None
    rms_norm_fn = None


def resize_pos_embed_middle_cls(posemb, posemb_new, h_new, w_new):
    """
    Vim-tiny+ / Vim-small+ 官方更新权重使用 middle cls token。
    因此 resize 时要把中间那个 cls token 单独拿出来，再对 patch pos 做插值。
    """
    # posemb: [1, old_num_tokens, C]
    # posemb_new: [1, new_num_tokens, C]
    old_ntok = posemb.shape[1]
    new_ntok = posemb_new.shape[1]

    if old_ntok == new_ntok:
        return posemb

    old_grid_tokens = old_ntok - 1
    new_grid_tokens = new_ntok - 1

    old_mid = old_grid_tokens // 2
    new_mid = new_grid_tokens // 2

    posemb_cls = posemb[:, old_mid:old_mid + 1, :]
    posemb_grid = torch.cat([posemb[:, :old_mid, :], posemb[:, old_mid + 1:, :]], dim=1)

    gs_old = int(math.sqrt(posemb_grid.shape[1]))
    if gs_old * gs_old != posemb_grid.shape[1]:
        raise ValueError(f"Old posemb grid is not square: {posemb_grid.shape[1]}")

    posemb_grid = posemb_grid.reshape(1, gs_old, gs_old, -1).permute(0, 3, 1, 2)
    posemb_grid = F.interpolate(
        posemb_grid,
        size=(h_new, w_new),
        mode="bicubic",
        align_corners=False
    )
    posemb_grid = posemb_grid.permute(0, 2, 3, 1).reshape(1, h_new * w_new, -1)

    posemb = torch.cat(
        [posemb_grid[:, :new_mid, :], posemb_cls, posemb_grid[:, new_mid:, :]],
        dim=1
    )
    return posemb


class VimTinyForFACENet(VisionMamba):
    """
    适配 FACENet 的 Vim backbone：
    1. 使用官方 VisionMamba tiny 配置
    2. forward 返回 token 序列，而不是分类 head 输出
    3. 把 middle cls token 重排到第 0 位，兼容 FACENet 现有逻辑
    """

    def __init__(
    self,
    img_size=(256, 128),
    stride_size=16,
    camera=0,
    view=0,
    sie_xishu=1.5,
    local_feature=False,
    drop_path_rate=0.1,
    **kwargs
    ):
        if isinstance(stride_size, (list, tuple)):
            if len(stride_size) == 0:
                stride_size = 16
            else:
                stride_size = int(stride_size[0])
        else:
            stride_size = int(stride_size)

        super().__init__(
            img_size=img_size,
            patch_size=16,
            stride=stride_size,
            depth=24,
            embed_dim=192,
            rms_norm=True,
            residual_in_fp32=True,
            fused_add_norm=True,
            final_pool_type='mean',
            if_abs_pos_embed=True,
            if_rope=False,
            if_rope_residual=False,
            bimamba_type="v2",
            if_cls_token=True,
            if_divide_out=True,
            use_middle_cls_token=True,
            drop_path_rate=drop_path_rate,
            **kwargs
        )
        

        self.num_features = self.embed_dim
        self.returns_final_tokens = True

        @property
        def blocks(self):
            return self.layers

        @property
        def norm(self):
            return self.norm_f

        self.cam_num = camera
        self.view_num = view
        self.sie_xishu = sie_xishu

        if camera > 1 and view > 1:
            self.sie_embed = nn.Parameter(torch.zeros(camera * view, 1, self.embed_dim))
            trunc_normal_(self.sie_embed, std=.02)
        elif camera > 1:
            self.sie_embed = nn.Parameter(torch.zeros(camera, 1, self.embed_dim))
            trunc_normal_(self.sie_embed, std=.02)
        elif view > 1:
            self.sie_embed = nn.Parameter(torch.zeros(view, 1, self.embed_dim))
            trunc_normal_(self.sie_embed, std=.02)

    def _insert_cls(self, x):
        B, M, C = x.shape
        token_position = M // 2
        cls_token = self.cls_token.expand(B, -1, -1)
        x = torch.cat((x[:, :token_position, :], cls_token, x[:, token_position:, :]), dim=1)
        return x, token_position

    def _add_pos_and_sie(self, x, cam_label=None, view_label=None):
        if self.if_abs_pos_embed:
            x = x + self.pos_embed

        if hasattr(self, "sie_embed") and cam_label is not None:
            if self.cam_num > 1 and self.view_num > 1 and view_label is not None:
                x = x + self.sie_xishu * self.sie_embed[cam_label * self.view_num + view_label]
            elif self.cam_num > 1:
                x = x + self.sie_xishu * self.sie_embed[cam_label]
            elif self.view_num > 1 and view_label is not None:
                x = x + self.sie_xishu * self.sie_embed[view_label]

        x = self.pos_drop(x)
        return x

    def _run_all_layers(self, x):
        residual = None
        hidden_states = x

        for layer in self.layers:
            hidden_states, residual = layer(hidden_states, residual, inference_params=None)

        if not self.fused_add_norm:
            if residual is None:
                residual = hidden_states
            else:
                residual = residual + self.drop_path(hidden_states)
            hidden_states = self.norm_f(residual.to(dtype=self.norm_f.weight.dtype))
        else:
            fused_add_norm_fn = rms_norm_fn if isinstance(self.norm_f, RMSNorm) else layer_norm_fn
            hidden_states = fused_add_norm_fn(
                self.drop_path(hidden_states),
                self.norm_f.weight,
                self.norm_f.bias,
                eps=self.norm_f.eps,
                residual=residual,
                prenorm=False,
                residual_in_fp32=self.residual_in_fp32,
            )

        return hidden_states

    def _move_middle_cls_to_front(self, x):
        """
        官方 Vim-tiny+ 是 middle cls token。
        FACENet 默认用 [:, 0] 当 CLS，所以这里把中间的 cls 搬到最前面。
        """
        B, N, C = x.shape
        cls_pos = (N - 1) // 2
        cls_token = x[:, cls_pos:cls_pos + 1, :]
        patch_tokens = torch.cat([x[:, :cls_pos, :], x[:, cls_pos + 1:, :]], dim=1)
        x = torch.cat([cls_token, patch_tokens], dim=1)
        return x

    def forward(self, x, cam_label=None, view_label=None):
        x = self.patch_embed(x)                 # [B, N, C]
        x, _ = self._insert_cls(x)             # middle cls
        x = self._add_pos_and_sie(x, cam_label, view_label)
        x = self._run_all_layers(x)            # full token sequence after final norm
        x = self._move_middle_cls_to_front(x)  # -> [CLS, patches...]
        
        return x

    def load_param(self, model_path):
        torch.serialization.add_safe_globals([argparse.Namespace])
        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
        state_dict = ckpt["model"] if "model" in ckpt else ckpt

        model_state = self.state_dict()
        new_state = {}
        skipped = []

        for k, v in state_dict.items():
            orig_k = k

            # 1) 丢掉分类头
            if k.startswith("head."):
                skipped.append(orig_k)
                continue

            # 2) 官方权重键名 -> 当前模型键名
            if k.startswith("blocks."):
                k = k.replace("blocks.", "layers.", 1)
            elif k.startswith("norm."):
                k = k.replace("norm.", "norm_f.", 1)

            # 3) 位置编码尺寸不一致时插值
            if k == "pos_embed" and v.shape != self.pos_embed.shape:
                h_new, w_new = self.patch_embed.grid_size
                v = resize_pos_embed_middle_cls(v, self.pos_embed, h_new, w_new)

            # 4) 只加载名字和 shape 都匹配的参数
            if k in model_state and model_state[k].shape == v.shape:
                new_state[k] = v
            else:
                skipped.append(orig_k)

        msg = self.load_state_dict(new_state, strict=False)
        print("Loaded Vim checkpoint from:", model_path)
        print(f"Loaded {len(new_state)} keys")
        print(f"Skipped {len(skipped)} keys")
        if skipped:
            print("First 20 skipped keys:", skipped[:20])
        print(msg)


def vim_tiny_patch16_224_TransReID(
    img_size=(256, 128),
    stride_size=16,
    drop_path_rate=0.1,
    camera=0,
    view=0,
    local_feature=False,
    sie_xishu=1.5,
    **kwargs
):
    if isinstance(stride_size, (list, tuple)):
        stride_size = int(stride_size[0])
    else:
        stride_size = int(stride_size)

    return VimTinyForFACENet(
        img_size=img_size,
        stride_size=stride_size,
        drop_path_rate=drop_path_rate,
        camera=camera,
        view=view,
        local_feature=local_feature,
        sie_xishu=sie_xishu,
        **kwargs
    )
    