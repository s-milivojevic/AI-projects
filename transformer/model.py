import torch
import torch.nn as nn
import torchvision.models as models
import math

class InputEmbeddings(nn.Module):
    def __init__(
            self, 
            model_dimension: int, 
            vocab_size: int
        ) -> None:
        super().__init__()

        self.model_dimension = model_dimension
        self.vocab_size = vocab_size

        self.embedding = nn.Embedding(vocab_size, model_dimension)

    def forward(self, x) -> torch.Tensor:
        return self.embedding(x) * math.sqrt(self.model_dimension)

class ImageEncoder(nn.Module):

    def __init__(self, model_dimension: int, pretrained: bool = True):
        super().__init__()

        resnet = models.resnet18(pretrained=pretrained)

        modules = list(resnet.children())[:-1]
        self.feature_extractor = nn.Sequential(*modules)

        self.projection = nn.Linear(512, model_dimension)
        self.model_dimension = model_dimension

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.feature_extractor(images)

        features = features.view(features.size(0), features.size(1), -1)
        features = features.mean(dim=2)

        features = self.projection(features)

        features = features.unsqueeze(1)

        return features

class PositionalEncoding(nn.Module):
    def __init__(
            self,
            model_dimension: int,
            context_size: int,
            dropout: float
        ) -> None:
        super().__init__()

        self.model_dimension = model_dimension
        self.context_size = context_size
        self.dropout = nn.Dropout(dropout)

        positional_encodings = torch.zeros(context_size, model_dimension)

        position = torch.arange(0, context_size, dtype = torch.float).unsqueeze(1)

        div_term = torch.exp(torch.arange(0, model_dimension, 2).float() * (-math.log(10000.0) / model_dimension))

        positional_encodings[:, 0::2] = torch.sin(position * div_term)

        positional_encodings[:, 1::2] = torch.cos(position * div_term)

        positional_encodings = positional_encodings.unsqueeze(0)

        self.register_buffer('pe', positional_encodings)

    def forward(self, x):
        x = x + (self.pe[:, :x.shape[1], :]).requires_grad_(False)
        return self.dropout(x)

class LayerNormalization(nn.Module):

    def __init__(
            self, 
            features: int, 
            eps: float = 10**-6
        ) -> None:
        super().__init__()

        self.eps = eps

        self.alpha = nn.Parameter(torch.ones(features))
        self.bias = nn.Parameter(torch.zeros(features))

    def forward(self, x):
        mean = x.mean(dim = -1, keepdim = True)
        std = x.std(dim = -1, keepdim = True)

        return self.alpha * (x - mean) / (std + self.eps) + self.bias

class MultiHeadAttentionBlock(nn.Module):

    def __init__(
            self, 
            model_dimension: int, 
            heads: int, 
            dropout: float
        ) -> None:
        super().__init__()

        self.model_dimension = model_dimension
        self.heads = heads
        self.dropout = nn.Dropout(dropout)

        assert model_dimension % heads == 0, "model_dimension is not divisible by the number of heads."

        self.head_dimension = model_dimension // heads

        self.w_q = nn.Linear(model_dimension, model_dimension)
        self.w_k = nn.Linear(model_dimension, model_dimension)
        self.w_v = nn.Linear(model_dimension, model_dimension)

        self.w_o = nn.Linear(model_dimension, model_dimension)

    @staticmethod
    def attention(
            query, 
            key, 
            value, 
            mask, 
            dropout: nn.Dropout
        ):
        head_dimension = query.shape[-1]

        attention_scores = (query @ key.transpose(-2, -1)) / math.sqrt(head_dimension)

        if mask is not None:
            attention_scores.masked_fill_(mask == 0, -1e9)

        attention_scores = attention_scores.softmax(dim = -1)

        if dropout is not None:
            attention_scores = dropout(attention_scores)

        return (attention_scores @ value), attention_scores

    def forward(self, q, k, v, mask):

        query = self.w_q(q)
        key = self.w_k(k)
        value = self.w_v(v)

        query = query.view(query.shape[0], query.shape[1], self.heads, self.head_dimension).transpose(1, 2)
        key = key.view(key.shape[0], key.shape[1], self.heads, self.head_dimension).transpose(1, 2)
        value = value.view(value.shape[0], value.shape[1], self.heads, self.head_dimension).transpose(1, 2)

        x, self.attention_scores = MultiHeadAttentionBlock.attention(query, key, value, mask, self.dropout)

        x = x.transpose(1, 2).contiguous().view(x.shape[0], -1, self.heads * self.head_dimension)

        return self.w_o(x)

class FeedForwardBlock(nn.Module):

    def __init__(
            self, 
            model_dimension: int, 
            feed_forward_dimension: int, 
            dropout: float
        ) -> None:
        super().__init__()

        self.linear_1 = nn.Linear(model_dimension, feed_forward_dimension)
        self.dropout = nn.Dropout(dropout)
        self.linear_2 = nn.Linear(feed_forward_dimension, model_dimension)

    def forward(self, x):
        return self.linear_2(self.dropout(torch.relu(self.linear_1(x))))

class ResidualConnection(nn.Module):

    def __init__(
            self, 
            features: int, 
            dropout: float
        ) -> None:
        super().__init__()

        self.dropout = nn.Dropout(dropout)
        self.norm = LayerNormalization(features)

    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))

class EncoderBlock(nn.Module):

    def __init__(
            self, 
            features: int, 
            self_attention_block: MultiHeadAttentionBlock, 
            feed_forward_block: FeedForwardBlock, 
            dropout: float
        ) -> None:
        super().__init__()

        self.self_attention_block = self_attention_block
        self.feed_forward_block = feed_forward_block

        self.residual_connections = nn.ModuleList([ResidualConnection(features, dropout) for _ in range(2)])

    def forward(self, x, source_mask):
        x = self.residual_connections[0](x, lambda x: self.self_attention_block(x, x, x, source_mask))

        x = self.residual_connections[1](x, self.feed_forward_block)

        return x

class Encoder(nn.Module):

    def __init__(
            self, 
            features: int, 
            layers: nn.ModuleList
        ) -> None:
        super().__init__()

        self.layers = layers

        self.norm = LayerNormalization(features)

    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)

        return self.norm(x)

class DecoderBlock(nn.Module):

    def __init__(
            self, 
            features: int, 
            self_attention_block: MultiHeadAttentionBlock, 
            cross_attention_block: MultiHeadAttentionBlock, 
            feed_forward_block: FeedForwardBlock, 
            dropout: float
        ) -> None:
        super().__init__()

        self.self_attention_block = self_attention_block
        self.cross_attention_block = cross_attention_block
        self.feed_forward_block = feed_forward_block

        self.residual_connections = nn.ModuleList([ResidualConnection(features, dropout) for _ in range(3)])

    def forward(self, x, encoder_output, source_mask, target_mask):
        x = self.residual_connections[0](x, lambda x: self.self_attention_block(x, x, x, target_mask))

        x = self.residual_connections[1](x, lambda x: self.cross_attention_block(x, encoder_output, encoder_output, source_mask))

        x = self.residual_connections[2](x, self.feed_forward_block)

        return x

class Decoder(nn.Module):

    def __init__(
            self, 
            features: int, 
            layers: nn.ModuleList
        )-> None:
        super().__init__()

        self.layers = layers

        self.norm = LayerNormalization(features)

    def forward(self, x, encoder_output, source_mask, target_mask):
        for layer in self.layers:
            x = layer(x, encoder_output, source_mask, target_mask)

        return self.norm(x)

class ProjectionLayer(nn.Module):

    def __init__(
            self, 
            model_dimension: int, 
            vocab_size: int
        ) -> None:
        super().__init__()

        self.proj = nn.Linear(model_dimension, vocab_size)

    def forward(self, x):
        return torch.log_softmax(self.proj(x), dim = -1)

class ImageCaptioningTransformer(nn.Module):

    def __init__(
            self, 
            encoder: Encoder, 
            decoder: Decoder, 
            image_encoder: ImageEncoder,
            target_embed: InputEmbeddings, 
            target_pos: PositionalEncoding, 
            projection_layer: ProjectionLayer
        ) -> None:
        super().__init__()

        self.encoder = encoder
        self.decoder = decoder
        self.image_encoder = image_encoder
        self.target_embed = target_embed
        self.target_pos = target_pos
        self.projection_layer = projection_layer

    def encode(self, images, source_mask=None):
        image_features = self.image_encoder(images)

        if source_mask is None:
            batch_size = image_features.size(0)
            source_mask = torch.ones(1, 1, 1, dtype=torch.int, device=image_features.device)
            source_mask = source_mask.expand(batch_size, -1, -1, -1)

        return self.encoder(image_features, source_mask)

    def decode(self, encoder_output, source_mask, target, target_mask):
        target = self.target_embed(target)
        target = self.target_pos(target)
        return self.decoder(target, encoder_output, source_mask, target_mask)

    def project(self, x):
        return self.projection_layer(x)

def build_image_captioning_transformer(
        target_vocab_size: int, 
        target_context_size: int, 
        model_dimension: int = 512, 
        number_of_blocks: int = 6, 
        heads: int = 8, 
        dropout: float = 0.1, 
        feed_forward_dimension: int = 2048,
        image_encoder_pretrained: bool = True
    ) -> ImageCaptioningTransformer:
    image_encoder = ImageEncoder(model_dimension, pretrained=image_encoder_pretrained)

    target_embed = InputEmbeddings(model_dimension, target_vocab_size)

    target_pos = PositionalEncoding(model_dimension, target_context_size, dropout)

    encoder_blocks = []
    for _ in range(number_of_blocks):
        encoder_self_attention_block = MultiHeadAttentionBlock(model_dimension, heads, dropout)
        feed_forward_block = FeedForwardBlock(model_dimension, feed_forward_dimension, dropout)
        encoder_block = EncoderBlock(model_dimension, encoder_self_attention_block, feed_forward_block, dropout)
        encoder_blocks.append(encoder_block)

    decoder_blocks = []
    for _ in range(number_of_blocks):
        decoder_self_attention_block = MultiHeadAttentionBlock(model_dimension, heads, dropout)
        decoder_cross_attention_block = MultiHeadAttentionBlock(model_dimension, heads, dropout)
        feed_forward_block = FeedForwardBlock(model_dimension, feed_forward_dimension, dropout)
        decoder_block = DecoderBlock(model_dimension, decoder_self_attention_block, decoder_cross_attention_block, feed_forward_block, dropout)
        decoder_blocks.append(decoder_block)

    encoder = Encoder(model_dimension, nn.ModuleList(encoder_blocks))
    decoder = Decoder(model_dimension, nn.ModuleList(decoder_blocks))

    projection_layer = ProjectionLayer(model_dimension, target_vocab_size)

    transformer = ImageCaptioningTransformer(
        encoder, 
        decoder, 
        image_encoder, 
        target_embed, 
        target_pos, 
        projection_layer
    )

    for name, p in transformer.named_parameters():
        if 'image_encoder' not in name and p.dim() > 1:
            nn.init.xavier_uniform_(p)

    return transformer

def get_image_captioning_model(
        config, 
        target_vocab_size: int
    ) -> ImageCaptioningTransformer:
    model = build_image_captioning_transformer(
        target_vocab_size = target_vocab_size, 
        target_context_size = config['context_size'], 
        model_dimension = config['model_dimension'],
        number_of_blocks = config.get('number_of_blocks', 6),
        heads = config.get('heads', 8),
        dropout = config.get('dropout', 0.1),
        feed_forward_dimension = config.get('feed_forward_dimension', 2048)
    )

    return model