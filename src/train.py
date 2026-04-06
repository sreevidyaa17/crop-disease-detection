from data_loader import load_data
from model import build_model

data_path = "data/raw"

train_data, val_data = load_data(data_path)

model = build_model(num_classes=5)

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

model.fit(
    train_data,
    validation_data=val_data,
    epochs=5
)

model.save("models/trained_model.h5")