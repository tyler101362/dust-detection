from flask import Flask, render_template,request
import os
from werkzeug.utils import secure_filename
from ultralytics import YOLO 

app = Flask(__name__)

model_path = os.path.join(app.root_path,"..", "model", "v4.pt") # 你的模型檔案
model = YOLO(model_path)
print("✅ 模型載入成功")

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/", methods=["post"])
def predict():
    image = request.files.get('image')


    if not image:
        return "沒有取得檔案"
    print("上傳檔名:", image.filename)

    upload_folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "uploads")
    if not os.path.exists(upload_folder):
        os.makedirs(upload_folder)
    print("存檔資料夾:", upload_folder)

    image_path = os.path.join(upload_folder, image.filename)
    image.save(image_path)

    print("檔案存到:", image_path)

    results_folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "results")
    if not os.path.exists(results_folder):
        os.makedirs(results_folder)
    print("結果資料夾:", results_folder)

    results = model.predict(image_path, save=True, project=results_folder, name="", exist_ok=True)
   
    predicted_path = os.path.join(results_folder, os.path.basename(image_path))
    return render_template("show.html",
                           original_image=f"/static/uploads/{image.filename}",
                           result_image=f"/static/results/predict/{image.filename}")

app.run()






