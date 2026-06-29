from ultralytics import YOLO

def main():
    model = YOLO("yolov8l.pt")

    results = model.train(
        data="5-Aves-Single.yolov8/data.yaml",
        epochs=50,
        imgsz=640,
        batch=16,
        device=0,

        translate=0.,
        degrees=0.0,
        scale=0.0,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.0,
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,

        project="SALIDA",
        name="YOLO_640"
    )

if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    main()