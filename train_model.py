import numpy as np
import os

def train_model(data):
    faces = []
    labels = []
    label_dict = {}
    label_count = 0
    
    for person_name in os.listdir(data):
        person_dir = os.path.join(data, person_name)
        label_dict[label_count] = person_name
        
        for img_name in os.listdir(person_dir):
            img_path = os.path.join(person_dir, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            faces.append(img)
            labels.append(label_count)
        
        label_count += 1
    
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(labels))
    recognizer.save('face_recognizer.yml')
    
    return recognizer, label_dict