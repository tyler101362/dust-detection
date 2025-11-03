from ultralytics import YOLO

def main():




    model = YOLO("D:/fhn/pytorch/dust detection/yolov12.pt")

    results = model.train(
    data="../dust.yaml",  # 資料集 YAML
    epochs=70,        # 訓練輪數
    imgsz=416,         # 圖片尺寸
    batch=4,           # 批次大小（依 GPU 顯存調整）
    amp=True,           # 混合精度 FP16，加速 & 節省顯存
    mosaic=0           #資料增強技術，但會破壞邊界，不是合用在邊界很重要時
    )




if __name__ == "__main__":
    main()