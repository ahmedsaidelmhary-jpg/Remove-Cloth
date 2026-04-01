import os
import uuid
import cv2
import numpy as np
import mediapipe as mp
from flask import Flask, request, jsonify, render_template, send_file
from PIL import Image
from diffusers import StableDiffusionInpaintPipeline, DPMSolverMultistepScheduler
import torch
import warnings
warnings.filterwarnings("ignore")

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['RESULT_FOLDER'] = 'results'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULT_FOLDER'], exist_ok=True)

# تحميل نموذج Inpainting مخصص للأجسام الواقعية
print("جاري تحميل النموذج المحسن...")
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

# استخدام نموذج متخصص لإنتاج أجسام واقعية
pipe = StableDiffusionInpaintPipeline.from_pretrained(
    "Uminosachi/realistic-anime-diffusion",  # نموذج يعطي نتائج واقعية جدًا
    torch_dtype=dtype
)
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
pipe = pipe.to(device)

# تفعيل تحسينات الأداء
if device == "cuda":
    pipe.enable_attention_slicing()
    pipe.enable_xformers_memory_efficient_attention()

# تهيئة Mediapipe لاكتشاف الجسم بدقة
mp_selfie_segmentation = mp.solutions.selfie_segmentation
selfie_segmentation = mp_selfie_segmentation.SelfieSegmentation(model_selection=1)

# تهيئة إضافية لاكتشاف نقاط الجسم لتحديد منطقة الملابس بدقة
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=True, model_complexity=2, enable_segmentation=True)

def generate_advanced_mask(image_path):
    """
    توليد ماسك دقيق يستهدف الملابس فقط مع الحفاظ على تفاصيل الجسم والوجه
    """
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w, _ = image.shape
    
    # الحصول على ماسك الجسم الكامل
    results_seg = selfie_segmentation.process(image_rgb)
    body_mask = results_seg.segmentation_mask
    
    # الحصول على نقاط الجسم لتحديد منطقة الصدر والبطن بدقة
    results_pose = pose.process(image_rgb)
    
    # إنشاء ماسك فارغ
    clothes_mask = np.zeros((h, w), dtype=np.uint8)
    
    if results_pose.pose_landmarks:
        # استخراج النقاط المهمة لتحديد منطقة الملابس
        landmarks = results_pose.pose_landmarks.landmark
        
        # النقاط: الكتفين، الصدر، الخصر، الوركين
        left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER]
        right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER]
        left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP]
        right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP]
        
        # تحويل الإحداثيات إلى بكسلات
        y_shoulder = int((left_shoulder.y + right_shoulder.y) / 2 * h)
        y_hip = int((left_hip.y + right_hip.y) / 2 * h)
        
        # تحديد منطقة الجسم بين الكتفين والوركين (منطقة الملابس)
        body_region = np.where(body_mask > 0.5, 1, 0)
        
        # إنشاء ماسك للمنطقة المستهدفة فقط (من تحت الكتفين حتى الوركين)
        for y in range(h):
            if y_shoulder < y < y_hip:
                clothes_mask[y, :] = body_region[y, :] * 255
    
    # إذا لم يتم اكتشاف النقاط، استخدم الطريقة البديلة (تحديد النصف السفلي من الجسم)
    if np.sum(clothes_mask) == 0:
        # تحديد ثلث الصورة الأوسط والسفلي كمنطقة للملابس
        body_binary = (body_mask > 0.5).astype(np.uint8) * 255
        mid_start = int(h * 0.25)  # بداية من تحت الرأس
        mid_end = int(h * 0.85)    # حتى فوق القدمين
        clothes_mask[mid_start:mid_end, :] = body_binary[mid_start:mid_end, :]
    
    # تحسين الماسك: توسيع وتنعيم للحصول على حواف طبيعية
    kernel = np.ones((5,5), np.uint8)
    clothes_mask = cv2.dilate(clothes_mask, kernel, iterations=2)
    clothes_mask = cv2.GaussianBlur(clothes_mask, (7,7), 0)
    clothes_mask = np.where(clothes_mask > 50, 255, 0).astype(np.uint8)
    
    return clothes_mask

def inpaint_advanced(image_path, mask):
    """
    تنفيذ إزالة الملابس مع إعادة بناء واقعية للجسم
    """
    init_image = Image.open(image_path).convert("RGB")
    mask_image = Image.fromarray(mask)
    
    # تغيير الحجم ليناسب النموذج مع الحفاظ على النسبة
    init_image = init_image.resize((512, 512))
    mask_image = mask_image.resize((512, 512))
    
    # استخدام prompts محسنة للحصول على نتائج واقعية
    prompt = "RAW photo, high quality, realistic human skin, detailed naked torso, perfect anatomy, photorealistic, 8k uhd, professional photography"
    negative_prompt = "clothes, shirt, dress, pants, bra, underwear, clothing, fabric, text, watermark, cartoon, anime, deformed, bad anatomy, ugly, disfigured, low quality, blurry"
    
    with torch.no_grad():
        result = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=init_image,
            mask_image=mask_image,
            strength=0.9,           # قوة التغيير عالية لضمان إزالة كاملة
            guidance_scale=8.5,     # توجيه عالي للحصول على تفاصيل دقيقة
            num_inference_steps=40,  # خطوات أكثر لجودة أعلى
            width=512,
            height=512
        ).images[0]
    
    # إعادة الصورة إلى الحجم الأصلي
    original_img = Image.open(image_path)
    result = result.resize(original_img.size, Image.Resampling.LANCZOS)
    
    # دمج الوجه الأصلي للحفاظ على التشابه (تقنية face preservation)
    # هذا يضمن أن الوجه يبقى مطابقًا للصورة الأصلية
    face_mask = generate_face_mask(original_img)
    if face_mask is not None:
        result = preserve_face(original_img, result, face_mask)
    
    return result

def generate_face_mask(image):
    """
    إنشاء ماسك للوجه للحفاظ عليه من التعديل
    """
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    image_rgb = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    
    if len(faces) > 0:
        x, y, w, h = faces[0]
        mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)
        mask[y:y+h, x:x+w] = 255
        # توسيع الماسك ليشمل الرقبة قليلاً للحصول على انتقال طبيعي
        kernel = np.ones((15,15), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=1)
        return mask
    return None

def preserve_face(original, modified, face_mask):
    """
    دمج الوجه الأصلي مع الصورة المعدلة للحفاظ على التشابه
    """
    original_np = np.array(original)
    modified_np = np.array(modified)
    
    # تحويل الماسك إلى 3 قنوات
    face_mask_3ch = np.stack([face_mask] * 3, axis=-1) / 255.0
    
    # دمج الصورتين
    result = modified_np * (1 - face_mask_3ch) + original_np * face_mask_3ch
    result = result.astype(np.uint8)
    
    return Image.fromarray(result)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/process', methods=['POST'])
def process_image():
    if 'image' not in request.files:
        return jsonify({'error': 'لا توجد صورة'}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'لم يتم اختيار صورة'}), 400
    
    # حفظ الصورة الأصلية
    filename = str(uuid.uuid4()) + '.png'
    original_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(original_path)
    
    # 1. توليد الماسك المتقدم
    mask = generate_advanced_mask(original_path)
    mask_path = os.path.join(app.config['UPLOAD_FOLDER'], 'mask_' + filename)
    cv2.imwrite(mask_path, mask)
    
    # 2. تنفيذ inpainting المحسن
    result_image = inpaint_advanced(original_path, mask)
    
    # 3. حفظ النتيجة
    result_filename = 'result_' + filename
    result_path = os.path.join(app.config['RESULT_FOLDER'], result_filename)
    result_image.save(result_path)
    
    return jsonify({
        'success': True,
        'result_url': f'/result/{result_filename}'
    })

@app.route('/result/<filename>')
def get_result(filename):
    return send_file(os.path.join(app.config['RESULT_FOLDER'], filename))

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True, threaded=False)