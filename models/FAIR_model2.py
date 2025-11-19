import torch
import numpy as np
from torch import nn

from einops import rearrange
from einops.layers.torch import Rearrange

def pair(t):
    return t if isinstance(t, tuple) else (t, t)

def modulate(x, shift, scale):
    return x * (1 + scale) + shift

class ConditionEmbedder(nn.Module):
    """将全局条件特征 f 映射到调制参数"""
    def __init__(self, in_dim, hidden_size):
        super().__init__()
        self.emb = nn.Linear(in_dim, hidden_size*2)
        self.mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size*2, hidden_size, bias=True),
        )

    def forward(self, f):
        f_freq = self.emb(f)
        f_emb = self.mlp(f_freq)
        return f_emb

class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn
    
    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        return self.net(x)

class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x):
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = self.attend(dots)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)

class TransformerBlock(nn.Module):
    """单个 Transformer 块，带有 DiT 风格的自适应层归一化"""
    def __init__(self, dim, heads, dim_head, mlp_dim, dropout=0.):
        super().__init__()
        
        self.attn = Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.ff = FeedForward(dim, mlp_dim, dropout=dropout)
        
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        
        # 自适应层归一化：从条件生成 shift 和 scale
        # 生成 6 组参数：MSA 层的 (shift, scale, gate) 和 MLP 层的 (shift, scale, gate)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 6 * dim, bias=True)
        )
        
        # 初始化为 0，保证初始时不干扰主干特征
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)

    def forward(self, x, cond):
        """
        Args:
            x: (B, N, dim) - 主干特征
            cond: (B, dim) - 条件特征
        """
        # 从条件生成调制参数
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = \
            self.adaLN_modulation(cond).chunk(6, dim=-1)
        
        # 扩展维度以匹配序列维度 (B, dim) -> (B, 1, dim)
        shift_msa = shift_msa.unsqueeze(1)
        scale_msa = scale_msa.unsqueeze(1)
        gate_msa = gate_msa.unsqueeze(1)
        shift_mlp = shift_mlp.unsqueeze(1)
        scale_mlp = scale_mlp.unsqueeze(1)
        gate_mlp = gate_mlp.unsqueeze(1)
        
        # 自注意力块 + 残差连接 + 门控机制
        x_attn = self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_msa * x_attn
        
        # 前馈网络块 + 残差连接 + 门控机制
        x_mlp = self.ff(modulate(self.norm2(x), shift_mlp, scale_mlp))
        x = x + gate_mlp * x_mlp
        
        return x

class Transformer(nn.Module):
    """Transformer 堆栈，所有层共享条件"""
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerBlock(dim, heads, dim_head, mlp_dim, dropout)
            for _ in range(depth)
        ])

    def forward(self, x, cond):
        """
        Args:
            x: (B, N, dim) - 主干特征
            cond: (B, dim) - 条件特征
        """
        for block in self.layers:
            x = block(x, cond)
        return x

class FinalLayer(nn.Module):
    """输出层，带有条件调制"""
    def __init__(self, hidden_size, patch_height, patch_width, out_channels):
        super().__init__()
        
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_height * patch_width * out_channels, bias=True)
        
        # 自适应层归一化：从条件生成 shift 和 scale
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )
        
        # 初始化为 0
        nn.init.constant_(self.adaLN_modulation[1].weight, 0)
        nn.init.constant_(self.adaLN_modulation[1].bias, 0)
        nn.init.constant_(self.linear.weight, 0)
        nn.init.constant_(self.linear.bias, 0)

    def forward(self, x, cond):
        """
        Args:
            x: (B, N, dim) - Transformer 输出
            cond: (B, dim) - 条件特征
        """
        # 从条件生成 shift 和 scale
        shift, scale = self.adaLN_modulation(cond).chunk(2, dim=-1)
        
        # 扩展维度以匹配序列维度
        shift = shift.unsqueeze(1)
        scale = scale.unsqueeze(1)
        
        # 条件调制的 LayerNorm + 线性投影
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        
        return x

class FAIR_model2(nn.Module):
    def __init__(self, 
                 args,
                 patch_height=89, 
                 patch_width=88,
                 dim=256, 
                 depth=8, 
                 heads=8, 
                 mlp_dim=512, 
                 in_channels=1,
                 out_channels=4,
                 dim_head=32, 
                 dropout=0., 
                 emb_dropout=0.):
        super().__init__()
        
        # 图像和 patch 配置
        image_height, image_width = 1424, 176
        patch_height, patch_width = patch_height, patch_width
        
        self.patch_height = patch_height
        self.patch_width = patch_width
        self.out_channels = out_channels
        self.patch_num_height = image_height // patch_height
        self.patch_num_width = image_width // patch_width
        
        assert image_height % patch_height == 0 and image_width % patch_width == 0, \
            'Image dimensions must be divisible by the patch size.'
        
        print(f"Patch height: {self.patch_height}, Patch width: {self.patch_width}")
        print(f"Patch grid: {self.patch_num_height} x {self.patch_num_width}")
        
        # 参考网格配置
        self.ref = 6
        self.register_buffer('pos', self.get_grid([image_height, image_width]))  # 空间位置编码
        
        # Patch embedding 维度
        patch_dim = (in_channels + self.ref * self.ref) * self.patch_height * self.patch_width
        
        # 条件嵌入器：将输入特征 f (B, cond_dim) 映射到 (B, dim)
        print("args.f_dim:", args.f_dim)
        self.cond_embedder = ConditionEmbedder(args.f_dim+512, dim)

        # Patch embedding
        self.to_patch_embedding = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', 
                     p1=patch_height, p2=patch_width),
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, dim),
            nn.LayerNorm(dim),
        )
        
        self.dropout = nn.Dropout(emb_dropout)
        
        # Transformer 堆栈
        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)
        
        # 输出层
        self.final_layer = FinalLayer(dim, patch_height, patch_width, out_channels)
        
        self.softp = nn.Softplus()

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 5, stride=2, padding=2), nn.ReLU(),  
            nn.Conv2d(32, 64, 5, stride=2, padding=2), nn.ReLU(),  
            nn.Conv2d(64,128, 5, stride=2, padding=2), nn.ReLU(),  
            nn.Conv2d(128,256, 5, stride=2, padding=2), nn.ReLU(),  
            nn.Conv2d(256,512, 5, stride=2, padding=2), nn.ReLU(),  
            nn.AdaptiveAvgPool2d((1,1))                             
        )

    def forward(self, x, f):
        """
        Args:
            x: (B, C1, H, W) - 输入特征图
            f: (B, C2) - 全局条件特征
        """
        x = x.permute(0, 2, 3, 1)
        B, H, W, C = x.shape

        x_cnn = self.cnn(x.permute(0, 3, 1, 2)).flatten(1)
        f = torch.cat((f, x_cnn), dim=-1)
        
        # 条件嵌入：(B, C2) -> (B, dim)
        cond = self.cond_embedder(f)
        # print("cond.shape:", cond.shape)
        
        # 获取空间位置编码
        grid = self.pos.repeat(B, 1, 1, 1)  # (B, H, W, ref*ref)
        
        # 拼接输入特征和位置编码
        x = torch.cat((x, grid), dim=-1)  # (B, H, W, C1+ref*ref)
        x = x.permute(0, 3, 1, 2)  # (B, C1+ref*ref, H, W)
        
        # Patch embedding：(B, C1+ref*ref, H, W) -> (B, num_patches, dim)
        x = self.to_patch_embedding(x)
        b, n, _ = x.shape
        x = self.dropout(x)
        
        # Transformer：(B, num_patches, dim) + (B, dim) -> (B, num_patches, dim)
        x = self.transformer(x, cond)
        
        # 输出层：(B, num_patches, dim) + (B, dim) -> (B, num_patches, patch_h*patch_w*out_channels)
        x = self.final_layer(x, cond)
        
        # 重塑回空间维度
        x = x.reshape(
            b,
            self.patch_num_height,
            self.patch_num_width,
            self.patch_height,
            self.patch_width,
            self.out_channels
        ).permute(0, 1, 3, 2, 4, 5).contiguous()
        
        # 拼接 patches 回原始分辨率
        x = x.reshape(
            b,
            self.patch_num_height * self.patch_height,
            self.patch_num_width * self.patch_width,
            self.out_channels
        )
        x = x.mean(dim=(1, 2))

        x1 = x[:,:2]
        x2 = self.softp(x[:,2:])  # 确保正值
        x = torch.cat((x1, x2), dim=-1)
        
        return x
        
    def get_grid(self, shape):
        """
        构建空间位置编码：计算输入域每个点到参考网格的欧氏距离
        
        Args:
            shape: (H, W) - 输入分辨率
        
        Returns:
            pos: (1, H, W, ref*ref) - 距离向量
        """
        size_x, size_y = shape[0], shape[1]
        batchsize = 1
        
        # 构建输入域网格坐标
        gridx = torch.tensor(np.linspace(0, 1, size_x), dtype=torch.float)
        gridx = gridx.reshape(1, size_x, 1, 1).repeat([batchsize, 1, size_y, 1])
        
        gridy = torch.tensor(np.linspace(0, 1, size_y), dtype=torch.float)
        gridy = gridy.reshape(1, 1, size_y, 1).repeat([batchsize, size_x, 1, 1])
        
        grid = torch.cat((gridx, gridy), dim=-1)  # (1, H, W, 2)
        
        # 构建参考域网格坐标
        gridx_ref = torch.tensor(np.linspace(0, 1, self.ref), dtype=torch.float)
        gridx_ref = gridx_ref.reshape(1, self.ref, 1, 1).repeat([batchsize, 1, self.ref, 1])
        
        gridy_ref = torch.tensor(np.linspace(0, 1, self.ref), dtype=torch.float)
        gridy_ref = gridy_ref.reshape(1, 1, self.ref, 1).repeat([batchsize, self.ref, 1, 1])
        
        grid_ref = torch.cat((gridx_ref, gridy_ref), dim=-1)  # (1, ref, ref, 2)
        
        # 计算欧氏距离
        pos = torch.sqrt(torch.sum(
            (grid[:, :, :, None, None, :] - grid_ref[:, None, None, :, :, :]) ** 2, 
            dim=-1
        )).reshape(batchsize, size_x, size_y, self.ref * self.ref).contiguous()
        
        return pos


# usage example
# if __name__ == "__main__":
#     batch_size = 2
#     height, width = 1424, 176
#     c1 = 1
#     c2 = 138  # 条件特征维度
#     # 模拟args
#     args = type('', (), {})()  # 创建一个空对象
#     args.f_dim = c2
#     args.dim = 256
#     args.depth = 8
#     args.heads = 8
#     args.mlp_dim = 512
#     args.dim_head = 32
#
#     # 创建模型
#     model = FAIR_model2(
#         args,
#         patch_height=16,
#         patch_width=16,
#         mlp_dim=512,
#         in_channels=c1,
#         out_channels=4,
#     )
#
#     # 创建输入
#     x = torch.randn(batch_size, height, width, c1)  # (B, H, W, C1)
#     f = torch.randn(batch_size, c2)  # (B, C2)
#
#     print(x.shape)
#     print(f.shape)
#
#     # 前向传播
#     output = model(x, f)
#     print(f"Input shape: {x.shape}")
#     print(f"Condition shape: {f.shape}")
#     print(f"Output shape: {output.shape}")  # 应该是 (B, 1424, 176, 1)