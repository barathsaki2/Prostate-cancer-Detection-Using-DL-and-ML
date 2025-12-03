import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, Dense, Dropout, Flatten, Input
from tensorflow.keras.optimizers import Adam
from keras_tuner import HyperModel

class ProstateHyperModel(HyperModel):
    def __init__(self, input_shape):
        self.input_shape = input_shape

    def build(self, hp):
        model = Sequential()
        model.add(Input(shape=self.input_shape))
        
        conv1_filters = hp.Int('conv1_filters', 16, 128, step=16)
        conv1_kernel = hp.Int('conv1_kernel', 1, self.input_shape[1], step=1)
        model.add(Conv1D(filters=conv1_filters, kernel_size=conv1_kernel, activation='relu', padding='valid'))
        model.add(Dropout(hp.Float('dropout1', 0.1, 0.5, step=0.1)))
        
        model.add(Flatten())
        dense_units = hp.Int('dense_units', 16, 128, step=16)
        model.add(Dense(dense_units, activation='relu'))
        model.add(Dropout(hp.Float('dropout2', 0.1, 0.5, step=0.1)))
        
        model.add(Dense(1, activation='sigmoid'))
        
        learning_rate = hp.Float('learning_rate', 1e-4, 1e-2, sampling='log')
        model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
        )
        return model
