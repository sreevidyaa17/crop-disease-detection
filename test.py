from src.predict import predict

label, confidence = predict("test.jpeg")

print("Prediction:", label)
print("Confidence:", confidence)