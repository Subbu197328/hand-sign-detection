# hand-sign-detection
Real-time hand sign recognition using OpenCV and deep learning. Detects A–Z gestures and enables sign language translation and assistive communication.
# ✋ Hand Sign Detection

## 📌 Overview

Hand Sign Detection is a real-time computer vision project that uses OpenCV, cvzone, and deep learning to recognize hand gestures. The system detects hand landmarks, preprocesses input images, and classifies gestures representing A–Z alphabets.

It also supports **sentence formation from predicted gestures**, making it useful for sign language translation and assistive communication systems.

---

## 🚀 Features

* Real-time hand detection using webcam
* Hand landmark detection using cvzone
* Image preprocessing and normalization
* Deep learning model for A–Z classification
* Sentence formation from predicted gestures
* Confidence-based prediction filtering
* Keyboard controls (space, clear, quit)

---

## 🛠️ Tech Stack

* Python
* OpenCV
* cvzone
* TensorFlow / Keras
* NumPy

---

## 📂 Project Structure

```
hand-sign-detection/
│── Data/                # Dataset images
│── Model/               # Trained model files
│── DataCollection.py    # Script to collect training data
│── Testing.py           # Real-time prediction script
│── requirements.txt     # Dependencies
│── README.md            # Project documentation
```

---

## ⚙️ Installation

### 1. Clone the repository

```
git clone https://github.com/Subbu197328/hand-sign-detection.git
cd hand-sign-detection
```

### 2. Install dependencies

```
pip install -r requirements.txt
```

---

## ▶️ Usage

### 📸 Collect Data

```
python DataCollection.py
```

### 🤖 Run Prediction

```
python Testing.py
```

---

## 🎮 Controls

* **Q** → Quit
* **Space** → Add space
* **C** → Clear sentence

---

## 📊 How It Works

1. Captures real-time video using webcam
2. Detects hand using cvzone
3. Crops and resizes image onto a white background
4. Feeds processed image into trained deep learning model
5. Predicts gesture (A–Z) with confidence score
6. Builds sentence from predictions

---

## 💡 Applications

* Sign language recognition
* Assistive communication tools
* Gesture-based interfaces
* Human-computer interaction

---

## 🙌 Future Improvements

* Add text-to-speech output
* Improve model accuracy
* Support dynamic gestures
* Deploy as web/mobile application

---

## 👨‍💻 Author

* C. G. Balasubramanyam Singh

---

## ⭐ Support

If you found this project helpful, consider giving it a ⭐ on GitHub!
