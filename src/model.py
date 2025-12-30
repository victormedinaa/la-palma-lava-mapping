import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    """
    Standard residual block with two 3x3 convolutions and batch norm.
    Helps with gradient flow in deeper networks.
    """
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.BatchNorm2d(in_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1)
        )
        self.shortcut = nn.Sequential()
        if in_c != out_c:
            self.shortcut = nn.Conv2d(in_c, out_c, kernel_size=1, padding=0)

    def forward(self, x):
        return self.conv_block(x) + self.shortcut(x)

class AttentionGate(nn.Module):
    """
    Attention gate to filter features propagated through skip connections.
    """
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi

class TransformerBlock(nn.Module):
    """
    Simplified Multi-Head Self Attention block for 2D inputs.
    Uses instance norm which is usually better for medical images with small batch sizes.
    """
    def __init__(self, in_dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (in_dim // num_heads) ** -0.5
        
        self.qkv = nn.Conv2d(in_dim, in_dim * 3, kernel_size=1)
        self.proj = nn.Conv2d(in_dim, in_dim, kernel_size=1)
        self.norm = nn.InstanceNorm2d(in_dim)

    def forward(self, x):
        B, C, H, W = x.shape
        x_norm = self.norm(x)
        qkv = self.qkv(x_norm).chunk(3, dim=1)
        q, k, v = map(lambda t: t.reshape(B, self.num_heads, C // self.num_heads, H * W).transpose(2, 3), qkv)
        
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        
        x_attn = (attn @ v).transpose(2, 3).reshape(B, C, H, W)
        x_attn = self.proj(x_attn)
        
        return x + x_attn 

class FractalTransUNet(nn.Module):
    """
    Hybrid architecture combining ResNet-style encoders, a Transformer bottleneck,
    and attention gates in the decoder path.
    """
    def __init__(self, in_channels=3, out_channels=1, base_filters=32):
        super().__init__()
        
        # Encoder path
        self.e1 = ResidualBlock(in_channels, base_filters)
        self.pool1 = nn.MaxPool2d(2, 2)
        
        self.e2 = ResidualBlock(base_filters, base_filters*2)
        self.pool2 = nn.MaxPool2d(2, 2)
        
        self.e3 = ResidualBlock(base_filters*2, base_filters*4)
        self.pool3 = nn.MaxPool2d(2, 2)
        
        # Bottleneck with Transformer
        self.bottleneck_conv = ResidualBlock(base_filters*4, base_filters*8)
        self.transformer = TransformerBlock(base_filters*8, num_heads=8)
        
        # Decoder path
        self.up3 = nn.ConvTranspose2d(base_filters*8, base_filters*4, kernel_size=2, stride=2)
        self.att3 = AttentionGate(F_g=base_filters*4, F_l=base_filters*4, F_int=base_filters)
        self.d3 = ResidualBlock(base_filters*8, base_filters*4) 
        
        self.up2 = nn.ConvTranspose2d(base_filters*4, base_filters*2, kernel_size=2, stride=2)
        self.att2 = AttentionGate(F_g=base_filters*2, F_l=base_filters*2, F_int=base_filters)
        self.d2 = ResidualBlock(base_filters*4, base_filters*2)
        
        self.up1 = nn.ConvTranspose2d(base_filters*2, base_filters, kernel_size=2, stride=2)
        self.att1 = AttentionGate(F_g=base_filters, F_l=base_filters, F_int=base_filters//2)
        self.d1 = ResidualBlock(base_filters*2, base_filters)
        
        # Final classification layer
        self.final = nn.Conv2d(base_filters, out_channels, kernel_size=1)
        
    def forward(self, x):
        # Encoder
        e1 = self.e1(x)
        p1 = self.pool1(e1)
        
        e2 = self.e2(p1)
        p2 = self.pool2(e2)
        
        e3 = self.e3(p2)
        p3 = self.pool3(e3)
        
        # Bottleneck 
        b = self.bottleneck_conv(p3)
        b_trans = self.transformer(b) 
        
        # Decoder
        d3 = self.up3(b_trans)
        a3 = self.att3(g=d3, x=e3)
        # Concatenate upsampled features with attended skip connection
        d3 = torch.cat([d3, a3], dim=1)
        d3 = self.d3(d3)
        
        d2 = self.up2(d3)
        a2 = self.att2(g=d2, x=e2)
        d2 = torch.cat([d2, a2], dim=1)
        d2 = self.d2(d2)
        
        d1 = self.up1(d2)
        a1 = self.att1(g=d1, x=e1)
        d1 = torch.cat([d1, a1], dim=1)
        d1 = self.d1(d1)
        
        if self.final.out_channels == 1:
             return torch.sigmoid(self.final(d1))
        return self.final(d1)
