import sounddevice as sd
import numpy as np
import librosa
import cv2
import hailo_platform as hpf
from ultralytics.utils.plotting import Annotator, colors

CLASSES = ['Cernicalo primilla', 'Cuco_Comun', 'Rabilargo Iberico']

CONF_THRESHOLD = 0.45
INPUT_SIZE = 640
WINDOW_SECONDS = 3
WINDOW_NAME = "Espectograma"
SAMPLE_RATE = 48000
N_FFT = 2048
HOP_LENGTH = 256
N_MELS = 128
DISPLAY_HEIGHT = 640
FMAX = 24000
TIME_SCALE = 4


def parse_nms_output(output_data):

    detections = []
    
    class_detections = output_data[0]  
    
    for class_id, dets in enumerate(class_detections):
        if dets is None or len(dets) == 0:
            continue
        dets = np.array(dets)
        if dets.ndim == 1:
            dets = dets.reshape(1, -1)
        for det in dets:
            score = det[4]
            if score < CONF_THRESHOLD:
                continue
            y1, x1, y2, x2 = det[0], det[1], det[2], det[3]
            detections.append({
                "x1": float(x1), "y1": float(y1),
                "x2": float(x2), "y2": float(y2),
                "score": float(score),
                "class_id": class_id
            })
    
    return detections






print("Dispositivo inicializado")

while true:

    # Grabacion
    audio = sd.rec(int(WINDOW_SECONDS * SAMPLE_RATE),samplerate=SAMPLE_RATE,channels=1,dtype='float32')
    sd.wait()
    audio = audio.flatten()

    # Espectograma
    S = librosa.feature.melspectrogram(y=audio,sr=SAMPLE_RATE,n_fft=N_FFT,hop_length=HOP_LENGTH,n_mels=N_MELS,fmax=FMAX,power=2.0)

    # Calcular decibelios
    S_db = librosa.power_to_db(S,ref=np.max)
    S_db = np.clip(S_db, -80, 0) # (Limitar rango dinamico)

    # Normalizar
    img = (S_db + 80) / 80.0
    img = (img * 255).astype(np.uint8)

    # Bajas frecuencias abajo
    img = np.flipud(img)

    # Presentacion
    img = cv2.applyColorMap(img,cv2.COLORMAP_INFERNO)
    h, w = img.shape[:2]
    vertical_scale = DISPLAY_HEIGHT / h # Escala vertical

    # Mantener proporciones reales
    scale = vertical_scale * TIME_SCALE
    img = cv2.resize(img,(int(w * scale), DISPLAY_HEIGHT),interpolation=cv2.INTER_CUBIC)

 
    print("Espectograma captado.")

    # Pipeline Inferencia
    hef = hpf.HEF("yolov8l_calib.hef")

    with hpf.VDevice() as target:
        configure_params = hpf.ConfigureParams.create_from_hef(hef, interface=hpf.HailoStreamInterface.PCIe)
        network_group = target.configure(hef, configure_params)[0]
        network_group_params = network_group.create_params()

        input_vstream_info  = hef.get_input_vstream_infos()[0]
        output_vstream_info = hef.get_output_vstream_infos()[0]

        input_vstreams_params  = hpf.InputVStreamParams.make_from_network_group(network_group, quantized=False, format_type=hpf.FormatType.FLOAT32)
        output_vstreams_params = hpf.OutputVStreamParams.make_from_network_group(network_group, quantized=False, format_type=hpf.FormatType.FLOAT32)

        with network_group.activate(network_group_params):
            with hpf.InferVStreams(network_group, input_vstreams_params, output_vstreams_params) as infer_pipeline:

                img_bgr     = img
                img_resized = cv2.resize(img_bgr, (INPUT_SIZE, INPUT_SIZE))
                img_input   = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB).astype(np.float32)
                img_input   = np.expand_dims(img_input, axis=0)

            
                results     = infer_pipeline.infer({input_vstream_info.name: img_input})
                output_data = results[list(results.keys())[0]]

                # Decodificar salida
                detections  = parse_nms_output(output_data)
                print(f"Detecciones: {len(detections)}")

                # Presentacion de resultados
                annotator = Annotator(img_resized, line_width=2)

                for det in detections:
                    x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
                    score    = det["score"]
                    class_id = det["class_id"]

                    # Escalar si las coords son normalizadas [0,1]
                    if x1 <= 1.0 and x2 <= 1.0:
                        x1, x2 = x1 * INPUT_SIZE, x2 * INPUT_SIZE
                        y1, y2 = y1 * INPUT_SIZE, y2 * INPUT_SIZE

                    label = f"{CLASSES[class_id] if class_id < len(CLASSES) else class_id} {score:.2f}"
                    annotator.box_label(
                        box=[x1, y1, x2, y2],
                        label=label,
                        color=colors(class_id, bgr=True)   # color único por clase
                    )

                resultado = annotator.result()  # devuelve BGR numpy array
                cv2.imwrite("Resultado.png", resultado)
                print("Guardado: Resultado.png")





    
    
    i=i+1
