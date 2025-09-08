"""
Hybrid Model Architecture for Alzheimer's Disease Classification

Combines 2D CNN backbone, Vision Transformer (ViT), Temporal RNN (GRU/LSTM),
and Attention Fusion Layer for multi-modal MRI image classification.
"""

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models.feature_extraction import create_feature_extractor
from timm import create_model

class CNNBackbone(nn.Module):
    """
    2D CNN Backbone using pretrained ResNet50 for spatial feature extraction.
    """

    def __init__(self, pretrained=True, out_features=2048):
        super(CNNBackbone, self).__init__()
        resnet = models.resnet50(pretrained=pretrained)
        # Remove the fully connected layer
        self.features = nn.Sequential(*list(resnet.children())[:-2])
        self.out_features = out_features

    def forward(self, x):
        x = self.features(x)
        # Global average pooling
        x = torch.flatten(torch.mean(x, dim=[2, 3]), start_dim=1)
        return x

class VisionTransformer(nn.Module):
    """
    Vision Transformer (ViT) for capturing global relations.
    """

    def __init__(self, model_name='vit_base_patch16_224', pretrained=True):
        super(VisionTransformer, self).__init__()
        self.vit = create_model(model_name, pretrained=pretrained, num_classes=0, global_pool='avg')

    def forward(self, x):
        x = self.vit(x)
        return x

class TemporalRNN(nn.Module):
    """
    Temporal RNN (GRU) for longitudinal sequence modeling.
    """

    def __init__(self, input_size, hidden_size=256, num_layers=1, bidirectional=False):
        super(TemporalRNN, self).__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers,
                          batch_first=True, bidirectional=bidirectional)
        self.output_size = hidden_size * (2 if bidirectional else 1)

    def forward(self, x):
        # x shape: (batch, seq_len, features)
        output, _ = self.gru(x)
        # Use last time step output
        return output[:, -1, :]

class AttentionFusion(nn.Module):
    """
    Attention Fusion Layer to combine multi-modal inputs.
    """

    def __init__(self, input_dim, num_modalities=3, attention_dim=128):
        super(AttentionFusion, self).__init__()
        self.num_modalities = num_modalities
        self.attention = nn.Sequential(
            nn.Linear(input_dim, attention_dim),
            nn.Tanh(),
            nn.Linear(attention_dim, 1)
        )

    def forward(self, features):
        # features shape: (batch, num_modalities, input_dim)
        attn_weights = self.attention(features)  # (batch, num_modalities, 1)
        attn_weights = torch.softmax(attn_weights, dim=1)
        weighted_features = features * attn_weights
        fused = weighted_features.sum(dim=1)
        return fused, attn_weights

class HybridModel(nn.Module):
    """
    Full hybrid model combining CNN, ViT, Temporal RNN, and Attention Fusion.
    """

    def __init__(self, num_classes=4, pretrained=True):
        super(HybridModel, self).__init__()
        self.cnn_backbone = CNNBackbone(pretrained=pretrained)
        self.vit = VisionTransformer(pretrained=pretrained)
        self.temporal_rnn = TemporalRNN(input_size=2048)  # Assuming CNN output size
        self.attention_fusion = AttentionFusion(input_dim=2048, num_modalities=3)
        self.classifier = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x_modalities, x_sequence=None):
        """
        Args:
            x_modalities: list of tensors for each modality, each shape (batch, channels, H, W)
            x_sequence: tensor for temporal sequence, shape (batch, seq_len, features) (optional)

        Returns:
            logits: classification output
        """
        # Extract features for each modality using CNN backbone
        features = []
        for x in x_modalities:
            feat = self.cnn_backbone(x)
            features.append(feat.unsqueeze(1))  # (batch, 1, feat_dim)

        features = torch.cat(features, dim=1)  # (batch, num_modalities, feat_dim)

        # Fuse features with attention
        fused_features, attn_weights = self.attention_fusion(features)

        # If temporal sequence is provided, fuse with temporal RNN output
        if x_sequence is not None:
            temporal_feat = self.temporal_rnn(x_sequence)
            fused_features = fused_features + temporal_feat  # simple addition fusion

        logits = self.classifier(fused_features)
        return logits, attn_weights

if __name__ == "__main__":
    # Simple test
    model = HybridModel(num_classes=4)
    dummy_input = [torch.randn(2, 3, 224, 224) for _ in range(3)]  # 3 modalities
    dummy_seq = torch.randn(2, 5, 2048)  # sequence length 5
    logits, attn = model(dummy_input, dummy_seq)
    print("Logits shape:", logits.shape)
    print("Attention weights shape:", attn.shape)
