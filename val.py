from ultralytics import YOLO
def main():
    model = YOLO("model/v4.pt")
    metrics = model.val(data="dust.yaml", split="val" ,workers=0,conf=0.48)
    print(metrics)


if __name__ == "__main__":  # 🔑 Windows 必須加這行
    main()