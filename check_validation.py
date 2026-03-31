# import os
# import cv2
# import dlib
# import torch
# import numpy as np
# import glob
# import random
# import matplotlib.pyplot as plt
# from torchvision import transforms
# from models import FaceLandmarkModel

# # 1. Загрузка модели
# DEVICE = 'cpu'#torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model = FaceLandmarkModel() # Используем вашу архитектуру MobileNetV2
# model.load_state_dict(torch.load("mobileNet_models/best_model.pth", map_location=DEVICE))
# model.to(DEVICE)
# model.eval()

# # 2. Инициализация dlib и трансформаций
# detector = dlib.get_frontal_face_detector()
# img_size = 224
# padding = 0.2 # Тот же паддинг, что был при обучении!

# img_transform = transforms.Compose([
#     transforms.ToPILImage(),
#     transforms.Resize((img_size, img_size)),
#     transforms.ToTensor(),
#     transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
# ])

# def predict_random_samples(folder_path, num_samples=4):
#     # Ищем все картинки
#     img_files = glob.glob(os.path.join(folder_path, "**/*.jpg"), recursive=True) + \
#                 glob.glob(os.path.join(folder_path, "**/*.png"), recursive=True)
    
#     samples = random.sample(img_files, num_samples)
    
#     plt.figure(figsize=(18, 5 * ((num_samples+3)//4)))
    
#     for i, img_path in enumerate(samples):
#         # А) Загрузка изображения и точек (GT)
#         image = cv2.imread(img_path)
#         image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
#         pts_path = img_path.rsplit('.', 1)[0] + '.pts'
#         gt_landmarks = None
#         if os.path.exists(pts_path):
#             with open(pts_path, 'r') as f:
#                 lines = f.readlines()
#                 gt_landmarks = np.array([line.split() for line in lines if len(line.split()) == 2 and line.split()[0][0].isdigit()], dtype=np.float32)

#         # Б) Детекция лица через DLIB
#         gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
#         rects = detector(gray, 1)
        
#         if len(rects) > 0:
#             # Выбираем самое большое лицо или то, что ближе к центру (если есть GT)
#             rect = rects[0]
#             x1, y1, x2, y2 = rect.left(), rect.top(), rect.right(), rect.bottom()
#         elif gt_landmarks is not None:
#             # Если dlib не нашел, используем рамку по точкам (fallback)
#             x1, y1 = gt_landmarks.min(axis=0).astype(int)
#             x2, y2 = gt_landmarks.max(axis=0).astype(int)
#         else:
#             continue # Пропускаем, если лица нет совсем

#         # В) Кроп с паддингом (точно так же, как в Dataset)
#         h_orig, w_orig = image.shape[:2]
#         w_box, h_box = x2 - x1, y2 - y1
#         x1_p = int(max(0, x1 - w_box * padding))
#         y1_p = int(max(0, y1 - h_box * padding))
#         x2_p = int(min(w_orig, x2 + w_box * padding))
#         y2_p = int(min(h_orig, y2 + h_box * padding))
        
#         face_crop = image_rgb[y1_p:y2_p, x1_p:x2_p]
#         crop_h, crop_w = face_crop.shape[:2]

#         # Г) Подготовка для модели
#         input_tensor = img_transform(face_crop).unsqueeze(0).to(DEVICE)
        
#         # Д) Инференс
#         with torch.no_grad():
#             prediction = model(input_tensor).cpu().numpy().reshape(68, 2)
        
#         # Пересчет предсказаний в пиксели кропа (0..1 -> 0..224)
#         pred_px = prediction * img_size 
        
#         # Е) Если есть GT, пересчитываем их тоже в систему координат кропа
#         if gt_landmarks is not None:
#             gt_px = gt_landmarks.copy()
#             gt_px[:, 0] = (gt_px[:, 0] - x1_p) / crop_w * img_size
#             gt_px[:, 1] = (gt_px[:, 1] - y1_p) / crop_h * img_size

#         # Ж) Визуализация кропа 224x224
#         # Делаем ресайз самого изображения для отрисовки точек поверх
#         disp_crop = cv2.resize(face_crop, (img_size, img_size))
        
#         plt.subplot(1, num_samples, i + 1)
#         plt.imshow(disp_crop)
        
#         # Рисуем предсказания (Красные)
#         plt.scatter(pred_px[:, 0], pred_px[:, 1], s=15, c='red', marker='o', label='Pred')
        
#         # Рисуем Ground Truth (Зеленые), если они есть
#         if gt_landmarks is not None:
#             plt.scatter(gt_px[:, 0], gt_px[:, 1], s=10, c='lime', marker='.', label='GT', alpha=0.6)
            
#         plt.title(f"300W Test: {os.path.basename(img_path)}")
#         plt.axis('off')
#         if i == 0: plt.legend()

#     plt.tight_layout()
#     plt.show()

# # Запускаем!
# predict_random_samples('300W/test', num_samples=4)
import os
import cv2
import dlib
import torch
import numpy as np
import glob
import random
import argparse
import matplotlib.pyplot as plt
from torchvision import transforms
from models import FaceLandmarkModel, ResNetFaceLandmark, EfficientNetB2FaceLandmark, MultiHeadResNet

parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, choices=['mobilenet', 'resnet', 'multi_head_resnet', 'effnetB2'], default='resnet')
parser.add_argument('--train_data', type=str, choices=['menpo', '300w', 'both'], default='both')
args = parser.parse_args()

DEVICE = 'cpu' # torch.device("cuda" if torch.cuda.is_available() else "cpu")

if args.model == 'resnet':
    model = ResNetFaceLandmark().to(DEVICE)
elif args.model == 'multi_head_resnet':
    model = MultiHeadResNet().to(DEVICE)
elif args.model == 'effnetB2':
    model = EfficientNetB2FaceLandmark().to(DEVICE)
else:
    model = FaceLandmarkModel().to(DEVICE)

path = f'{args.model}_models_{args.train_data}'
model.load_state_dict(torch.load(f"{path}/best_model.pth", map_location=DEVICE))
model.eval()

detector = dlib.get_frontal_face_detector()
img_size = 224
padding = 0.2

img_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def get_valid_files(folder_path):
    """Находит изображения, проверяя наличие .pts файла с 68 точками"""
    # Поддерживаем разные расширения
    extensions = ['*.jpg', '*.png', '*.jpeg', '*.JPG', '*.PNG']
    all_imgs = []
    for ext in extensions:
        all_imgs.extend(glob.glob(os.path.join(folder_path, "**", ext), recursive=True))
    
    valid_files = []
    for img in all_imgs:
        pts = img.rsplit('.', 1)[0] + '.pts'
        if os.path.exists(pts):
            try:
                with open(pts, 'r') as f:
                    lines = f.readlines()
                    # Считаем количество строк, которые начинаются с цифры (координаты)
                    coords_count = sum(1 for line in lines if line.strip() and line.strip()[0].isdigit())
                    if coords_count == 68:
                        valid_files.append(img)
            except:
                continue
    return valid_files

def predict_combined_samples(path_300w, path_menpo):
    # Собираем файлы
    files_300w = get_valid_files(path_300w)
    files_menpo = get_valid_files(path_menpo)
    # Выбираем по 4 случайных
    samples_300w = random.sample(files_300w, 4)
    samples_menpo = random.sample(files_menpo, 4)
    all_samples = samples_300w + samples_menpo
    
    plt.figure(figsize=(20, 10))
    
    for i, img_path in enumerate(all_samples):
        image = cv2.imread(img_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        pts_path = img_path.rsplit('.', 1)[0] + '.pts'
        gt_landmarks = None
        with open(pts_path, 'r') as f:
            lines = f.readlines()
            gt_landmarks = np.array([line.split() for line in lines if len(line.split()) == 2 and line.split()[0][0].isdigit()], dtype=np.float32)

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        rects = detector(gray, 1)
        
        if len(rects) > 0:
            gt_center = gt_landmarks.mean(axis=0)
            rect = min(rects, key=lambda r: np.linalg.norm(gt_center - np.array([(r.left()+r.right())/2, (r.top()+r.bottom())/2])))
            x1, y1, x2, y2 = rect.left(), rect.top(), rect.right(), rect.bottom()
        else:
            x1, y1 = gt_landmarks.min(axis=0).astype(int)
            x2, y2 = gt_landmarks.max(axis=0).astype(int)

        h_orig, w_orig = image.shape[:2]
        w_box, h_box = x2 - x1, y2 - y1
        x1_p = int(max(0, x1 - w_box * padding))
        y1_p = int(max(0, y1 - h_box * padding))
        x2_p = int(min(w_orig, x2 + w_box * padding))
        y2_p = int(min(h_orig, y2 + h_box * padding))
        
        face_crop = image_rgb[y1_p:y2_p, x1_p:x2_p]
        crop_h, crop_w = face_crop.shape[:2]

        input_tensor = img_transform(face_crop).unsqueeze(0).to(DEVICE)
        
        with torch.no_grad():
            prediction = model(input_tensor).cpu().numpy().reshape(68, 2)
        
        pred_px = prediction * img_size 
        
        gt_px = gt_landmarks.copy()
        gt_px[:, 0] = (gt_px[:, 0] - x1_p) / crop_w * img_size
        gt_px[:, 1] = (gt_px[:, 1] - y1_p) / crop_h * img_size

        disp_crop = cv2.resize(face_crop, (img_size, img_size))
        
        plt.subplot(2, 4, i + 1)
        plt.imshow(disp_crop)
        plt.scatter(pred_px[:, 0], pred_px[:, 1], s=15, c='red', marker='o', label='Pred')
        plt.scatter(gt_px[:, 0], gt_px[:, 1], s=10, c='lime', marker='.', label='GT', alpha=0.6)
            
        dataset_name = "300W" if i < 4 else "Menpo"
        plt.title(f"{dataset_name}: {os.path.basename(img_path)}")
        plt.axis('off')
        if i == 0: plt.legend()

    plt.tight_layout()
    plt.savefig(f"predictions_comparison_{args.model}_models_{args.train_data}.png")
    plt.show()

predict_combined_samples('300W/test', 'Menpo/test')