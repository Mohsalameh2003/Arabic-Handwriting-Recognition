import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score


def load_dataset(dataset_path):
    data = []
    labels_word = []
    labels_user = []

    # Iterate through user folders
    for user_folder in os.listdir(dataset_path):
        user_path = os.path.join(dataset_path, user_folder)
        if os.path.isdir(user_path):
            user_label = user_folder.split("_")[0]  # Extract user ID
            for image_file in os.listdir(user_path):
                image_path = os.path.join(user_path, image_file)
                word_label = image_file.split("_")[1]  # Extract word label
                image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
                image = cv2.resize(image, (128, 128))  # Resize for consistency
                data.append(image)
                labels_word.append(word_label)
                labels_user.append(user_label)

    return np.array(data), np.array(labels_word), np.array(labels_user)

data, labels_word, labels_user = load_dataset("F:/isolated_words_per_user")
print(f"data is {data}, labels_word is {labels_word}, labels_user is {labels_user}")

def extract_features(images, algorithm):
    features = []
    if algorithm == "SURF":
        surf = cv2.xfeatures2d.SURF_create()
    else:
        raise ValueError("Unsupported algorithm. Only 'SURF' is implemented.")
    
    for image in images:
        keypoints, descriptors = surf.detectAndCompute(image, None)
        if descriptors is not None:                                                                       
            features.append(descriptors.mean(axis=0))  # Aggregate descriptors for simplicity
        else:
            features.append(np.zeros(64))  # Handle empty descriptors
    
    return np.array(features)


# Extract features
features = extract_features(data, algorithm="SURF")
print(f"features are {features}")

# # Split into training and testing sets
# X_train, X_test, y_word_train, y_word_test, y_user_train, y_user_test = train_test_split(
#     features, labels_word, labels_user, test_size=0.2, random_state=42
# )

# # Train classifiers
# word_model = SVC(kernel="linear", probability=True)
# word_model.fit(X_train, y_word_train)

# user_model = SVC(kernel="linear", probability=True)
# user_model.fit(X_train, y_user_train)
# def predict_word_and_user(image_path, word_model, user_model, algorithm="SURF"):
#     # Load and preprocess the image
#     image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
#     image = cv2.resize(image, (128, 128))

#     # Extract features
#     features = extract_features([image], algorithm=algorithm)[0]

#     # Predict word and user
#     predicted_word = word_model.predict([features])[0]
#     predicted_user = user_model.predict([features])[0]

#     return predicted_word, predicted_user

# # Example prediction
# image_path = "path_to_test_image.jpg"
# predicted_word, predicted_user = predict_word_and_user(image_path, word_model, user_model)
# print(f"Predicted Word: {predicted_word}, Predicted User: {predicted_user}")

# y_word_pred = word_model.predict(X_test)
# y_user_pred = user_model.predict(X_test)

# # Evaluate accuracy
# word_accuracy = accuracy_score(y_word_test, y_word_pred)
# user_accuracy = accuracy_score(y_user_test, y_user_pred)

# print(f"Word Recognition Accuracy: {word_accuracy * 100:.2f}%")
# print(f"User Recognition Accuracy: {user_accuracy * 100:.2f}%")

# def visualize_surf_matches(image1_path, image2_path):
#     # Load images
#     image1 = cv2.imread(image1_path, cv2.IMREAD_GRAYSCALE)
#     image2 = cv2.imread(image2_path, cv2.IMREAD_GRAYSCALE)

#     # Initialize SURF
#     surf = cv2.xfeatures2d.SURF_create()

#     # Detect and compute keypoints and descriptors
#     keypoints1, descriptors1 = surf.detectAndCompute(image1, None)
#     keypoints2, descriptors2 = surf.detectAndCompute(image2, None)

#     # Match descriptors
#     bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
#     matches = bf.match(descriptors1, descriptors2)
#     matches = sorted(matches, key=lambda x: x.distance)

#     # Draw matches
#     match_img = cv2.drawMatches(image1, keypoints1, image2, keypoints2, matches[:50], None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
#     cv2.imshow("SURF Matches", match_img)
#     cv2.waitKey(0)
#     cv2.destroyAllWindows()

# # Example visualization
# visualize_surf_matches("path_to_image1.jpg", "path_to_image2.jpg")
