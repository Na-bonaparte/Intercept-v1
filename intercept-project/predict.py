text = input("Enter text:")

features = extract_features(text)

prediction = model.predict([features])

print("AI probability:", prediction)