FROM objects-gpu:latest
WORKDIR /app
COPY .vision-models /app/.vision-models
COPY vehicle.onnx /app/vehicle.onnx
COPY yolov8n.onnx /app/yolov8n.onnx
COPY ambulance_cls.onnx /app/ambulance_cls.onnx
COPY dist /app/dist
COPY vehicle_tracker.py /app/vehicle_tracker.py
ENV TRACKER_BIND=0.0.0.0 TRACKER_PORT=8176 TRACKER_DB=/data/vehicle_tracker.db
EXPOSE 8176
VOLUME ["/data"]
CMD ["python3", "vehicle_tracker.py"]
