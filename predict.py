from ultralytics import YOLO

model = YOLO("model/v4.pt")

# 單張圖片
# results = model("data/test/images/img001.jpg", conf=0.5, show=True, save=True)

# 整個資料夾
results = model.predict(source="data/test/images", show=False, save=True,save_txt=True)
