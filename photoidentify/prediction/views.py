from django.shortcuts import render
from django.conf import settings
from .forms import ImageUploadForm

from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.vgg16 import preprocess_input, decode_predictions
from tensorflow.keras.models import load_model

from io import BytesIO
import numpy as np
import os

# vgg16.h5 を一度だけロード
MODEL_PATH = os.path.join(settings.BASE_DIR, 'prediction', 'models', 'vgg16.h5')
MODEL = load_model(MODEL_PATH)

def predict(request):
    # GET: 空フォーム
    if request.method == 'GET':
        return render(request, 'home.html', {'form': ImageUploadForm()})

    # POST: 画像受け取り
    form = ImageUploadForm(request.POST, request.FILES)
    if not form.is_valid():
        return render(request, 'home.html', {'form': form})


    img_file = form.cleaned_data['image']
    buf = BytesIO(img_file.read())
    img = load_img(buf, target_size=(224, 224))

    # 前処理（VGG16仕様）
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    # ★ローカルの vgg16.h5 で予測（毎回ロードしない）
    preds = MODEL.predict(img_array)

    # 上位5件にデコード（ImageNetラベル名）
    decoded = decode_predictions(preds, top=5)[0]  # [(id, label, prob), ...]
    predictions = [f"{label}: {prob * 100:.2f}%" for (_id, label, prob) in decoded]

    return render(request, 'home.html', {
        'form': ImageUploadForm(),                 
        'prediction': predictions[0],              
        'predictions': predictions,                
        'img_data': request.POST.get('img_data'),  
    })
