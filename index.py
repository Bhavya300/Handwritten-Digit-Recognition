import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from PIL import Image
import cv2


# IMPORTING THE MNIST DATASET
(x_train,y_train),(x_test,y_test)=tf.keras.datasets.mnist.load_data()

# NORMALIZING THE DATASET
x_train=x_train/255.0
x_test=x_test/255.0

# CREATING THE MODEL
model=tf.keras.models.Sequential([
    tf.keras.layers.Flatten(input_shape=(28,28)),
    tf.keras.layers.Dense(128,activation='relu'),
    tf.keras.layers.Dense(10,activation='softmax')
])

# COMPILING THE MODEL
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# TRAINING THE MODEL (Uncomment these lines when you want to train again)
# model.fit(x_train,y_train,epochs=5)
# model.save("mnist_model.keras")

# LOADING THE SAVED MODEL
model=tf.keras.models.load_model("mnist_model.keras")

# EVALUATING THE MODEL
loss,accuracy=model.evaluate(x_test,y_test)
print("Loss:",loss)
print("Accuracy:",accuracy)

# PREDICTING USING MNIST TEST DATA
img=x_test[0]
prediction=model.predict(img.reshape(1,28,28))
predicted_no=np.argmax(prediction)
print("Predicted number:",predicted_no)
print("Prediction probabilities:",prediction)
plt.imshow(img,cmap='gray')
plt.title("MNIST Test Image")
plt.show()

# PREDICTING USING AN IMPORTED IMAGE (PIL)
img=Image.open("my_number.png").convert('L')
img=img.resize((28,28))
img=np.array(img)
img=255-img
img=img/255.0
plt.imshow(img,cmap='gray')
plt.title("Imported Image")
plt.show()
prediction=model.predict(img.reshape(1,28,28))
predicted_no=np.argmax(prediction)
print("Predicted number:",predicted_no)
print("Prediction probabilities:",prediction)

# PREDICTING USING WEBCAM (OPENCV)
cap=cv2.VideoCapture(0)
while True:
    ret,frame=cap.read()
    if not ret:
        print("Failed to capture image")
        break

    cv2.rectangle(frame,(100,100),(300,300),(0,255,0),2)
    roi=frame[100:300,100:300]

    grey=cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY)
    cv2.imshow("Camera",frame)
    cv2.imshow("Number",grey)
    char=cv2.waitKey(1) & 0xFF
    if char==ord('q'):
        break
    if char==ord('s'):
        cv2.imwrite("my_number.png",grey)
        img=cv2.resize(grey,(28,28))
        img=255-img
        img=img/255.0
        prediction=model.predict(img.reshape(1,28,28))
        predicted_no=np.argmax(prediction)
        print("Predicted number:",predicted_no)
        print("Prediction probabilities:",prediction)
        plt.imshow(img,cmap='gray')
        plt.title("Webcam Prediction: "+str(predicted_no))
        plt.show()
        break

cap.release()
cv2.destroyAllWindows()
