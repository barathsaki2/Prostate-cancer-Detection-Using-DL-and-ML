# train.py
from data_prep import load_data, preprocess_data, split_data
from model_builder import ProstateHyperModel
from keras_tuner import RandomSearch

def train_model():
    """Main function to run the training and hyperparameter tuning pipeline."""
    df = load_data("prostate.csv")
    X, y = preprocess_data(df)
    X_train, X_val, y_train, y_val = split_data(X, y)

    # Initialize the HyperModel with input shape
    input_shape = (X_train.shape[1], X_train.shape[2])
    hypermodel = ProstateHyperModel(input_shape)

    # Setup and run the tuner
    tuner = RandomSearch(
        hypermodel,
        objective='val_auc',
        max_trials=3,
        executions_per_trial=1,
        overwrite=True,
        directory='prostate_tuner',
        project_name='cnn1d_prostate'
    )

    print("\nStarting hyperparameter search...")
    tuner.search(X_train, y_train, validation_data=(X_val, y_val), epochs=10, batch_size=16)

    # Get the best model and save it
    best_model = tuner.get_best_models(num_models=1)[0]
    print("\nBest Model Summary:")
    best_model.summary()
    best_model.save("cnn1d_prostate_model.h5")
    print("Best model saved to cnn1d_prostate_model.h5")

if __name__ == '__main__':
    train_model()
