class HelmetDetectionModel:
    def __init__(self):
        self.model = self.build_model()

    def build_model(self):
        # Define the architecture of the helmet detection model
        model = Sequential()
        model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)))
        model.add(MaxPooling2D(pool_size=(2, 2)))
        model.add(Conv2D(64, (3, 3), activation='relu'))
        model.add(MaxPooling2D(pool_size=(2, 2)))
        model.add(Conv2D(128, (3, 3), activation='relu'))
        model.add(MaxPooling2D(pool_size=(2, 2)))
        model.add(Flatten())
        model.add(Dense(128, activation='relu'))
        model.add(Dense(1, activation='sigmoid'))  # Binary classification: helmet or no helmet
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        return model

    def train(self, train_data, validation_data, epochs=10):
        self.model.fit(train_data, validation_data=validation_data, epochs=epochs)

    def predict(self, frame):
        return self.model.predict(frame)