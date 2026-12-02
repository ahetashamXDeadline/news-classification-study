"""Model builders for classical ML, Deep NN, and Word2Vec-initialized RNN architectures."""

from __future__ import annotations

from typing import Any

from src.config import MAX_SEQUENCE_LEN, SEED, WORD2VEC_DIM


def build_logistic_regression(
    c_value: float = 1.0,
    max_iter: int = 1000,
    random_state: int = SEED,
) -> Any:
    """Build a balanced multinomial Logistic Regression classifier for TF-IDF features."""
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(
        C=c_value,
        max_iter=max_iter,
        class_weight="balanced",
        solver="saga",
        random_state=random_state,
    )


def build_embedding_matrix(
    word_index: dict[str, int],
    w2v_model: Any,
    num_words: int,
    embedding_dim: int = WORD2VEC_DIM,
) -> Any:
    """Construct an embedding lookup matrix aligned with a Keras Tokenizer vocabulary."""
    import numpy as np

    vocab_size = min(num_words, len(word_index)) + 1
    matrix = np.zeros((vocab_size, embedding_dim), dtype="float32")
    for word, idx in word_index.items():
        if idx < vocab_size and word in w2v_model.wv:
            matrix[idx] = w2v_model.wv[word]
    return matrix


def build_deep_nn(input_dim: int, num_classes: int = 4, lr: float = 1e-3) -> Any:
    """Build the 4-layer dense feedforward classifier used on TF-IDF inputs."""
    from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, Input
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.optimizers import Adam

    model = Sequential(
        [
            Input(shape=(input_dim,)),
            Dense(512, activation="relu"),
            BatchNormalization(),
            Dropout(0.4),
            Dense(256, activation="relu"),
            Dropout(0.3),
            Dense(128, activation="relu"),
            Dropout(0.3),
            Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_rnn_model(
    rnn_type: str,
    vocab_size: int,
    emb_matrix: Any,
    max_len: int = MAX_SEQUENCE_LEN,
    num_classes: int = 4,
    rnn_units: int = 128,
    dense_units: int = 64,
    dropout: float = 0.3,
    lr: float = 1e-3,
    bidirectional: bool = False,
) -> Any:
    """Build a SimpleRNN, GRU, or LSTM classifier with frozen Skip-gram embeddings."""
    from tensorflow.keras.layers import (
        GRU,
        LSTM,
        Bidirectional,
        Dense,
        Dropout,
        Embedding,
        SimpleRNN,
    )
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.optimizers import Adam

    rnn_classes = {"SimpleRNN": SimpleRNN, "GRU": GRU, "LSTM": LSTM}
    if rnn_type not in rnn_classes:
        valid = ", ".join(rnn_classes.keys())
        raise ValueError(f"Unknown rnn_type {rnn_type!r}. Expected one of: {valid}")

    model = Sequential()
    model.add(
        Embedding(
            input_dim=vocab_size,
            output_dim=emb_matrix.shape[1],
            weights=[emb_matrix],
            input_length=max_len,
            trainable=False,
        )
    )

    rnn_layer = rnn_classes[rnn_type](rnn_units, return_sequences=False)
    model.add(Bidirectional(rnn_layer) if bidirectional else rnn_layer)
    model.add(Dropout(dropout))
    model.add(Dense(dense_units, activation="relu"))
    model.add(Dense(num_classes, activation="softmax"))

    model.build(input_shape=(None, max_len))
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
