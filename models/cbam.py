
import tensorflow as tf
from tensorflow.keras import layers


@tf.keras.utils.register_keras_serializable(package="BrainTumor")
class ChannelAttention(layers.Layer):
    def __init__(self, ratio=8, **kwargs):
        super().__init__(**kwargs)
        self.ratio = ratio

    def build(self, input_shape):
        channels = input_shape[-1]
        hidden_units = max(channels // self.ratio, 1)

        self.shared_dense_1 = layers.Dense(
            hidden_units,
            activation="relu",
            kernel_initializer="he_normal"
        )

        self.shared_dense_2 = layers.Dense(
            channels,
            kernel_initializer="he_normal"
        )

        self.avg_pool = layers.GlobalAveragePooling2D()
        self.max_pool = layers.GlobalMaxPooling2D()
        self.reshape = layers.Reshape((1, 1, channels))
        self.sigmoid = layers.Activation("sigmoid")

        super().build(input_shape)

    def call(self, inputs):
        avg_features = self.shared_dense_2(
            self.shared_dense_1(self.avg_pool(inputs))
        )

        max_features = self.shared_dense_2(
            self.shared_dense_1(self.max_pool(inputs))
        )

        attention = self.sigmoid(
            self.reshape(avg_features + max_features)
        )

        return inputs * attention

    def get_config(self):
        config = super().get_config()
        config.update({"ratio": self.ratio})
        return config


@tf.keras.utils.register_keras_serializable(package="BrainTumor")
class SpatialAttention(layers.Layer):
    def __init__(self, kernel_size=7, **kwargs):
        super().__init__(**kwargs)
        self.kernel_size = kernel_size

    def build(self, input_shape):
        self.conv = layers.Conv2D(
            1,
            kernel_size=self.kernel_size,
            padding="same",
            activation="sigmoid",
            kernel_initializer="he_normal"
        )
        super().build(input_shape)

    def call(self, inputs):
        avg_features = tf.reduce_mean(
            inputs, axis=-1, keepdims=True
        )

        max_features = tf.reduce_max(
            inputs, axis=-1, keepdims=True
        )

        combined = tf.concat(
            [avg_features, max_features], axis=-1
        )

        attention = self.conv(combined)

        return inputs * attention

    def get_config(self):
        config = super().get_config()
        config.update({"kernel_size": self.kernel_size})
        return config


@tf.keras.utils.register_keras_serializable(package="BrainTumor")
class CBAM(layers.Layer):
    def __init__(self, ratio=8, kernel_size=7, **kwargs):
        super().__init__(**kwargs)
        self.ratio = ratio
        self.kernel_size = kernel_size

        self.channel_attention = ChannelAttention(ratio=ratio)
        self.spatial_attention = SpatialAttention(
            kernel_size=kernel_size
        )

    def call(self, inputs):
        x = self.channel_attention(inputs)
        x = self.spatial_attention(x)
        return x

    def get_config(self):
        config = super().get_config()
        config.update({
            "ratio": self.ratio,
            "kernel_size": self.kernel_size
        })
        return config
