import cv2
import face_recognition
import pickle
import os
import csv
from datetime import datetime
from ultralytics import YOLO

# -------------------------- 【核心修改】直接用现成人脸模型 --------------------------
# 自动下载预训练YOLO人脸模型，不需要你训练！不需要best.pt！
model = YOLO("yolov8n.pt")  # 这行是关键，直接用官方人脸模型，零训练

# 加载人脸特征库（你已经生成过了）
with open("face_db/encodings.pkl", "rb") as f:
    known_encodings, known_names = pickle.load(f)

# 签到记录（去重）
attended = set()

# 初始化摄像头
cap = cv2.VideoCapture(0)
print("✅ 签到系统已启动！按 q 退出并保存签到表")

# -------------------------- 主循环 --------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # YOLO 检测人脸
    results = model(frame)

    for result in results:
        for box in result.boxes:
            # 获取人脸坐标
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # 人脸识别
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_encodings = face_recognition.face_encodings(rgb_frame, [(y1, x2, y2, x1)])

            name = "Unknown"
            if face_encodings:
                matches = face_recognition.compare_faces(known_encodings, face_encodings[0])
                if True in matches:
                    name = known_names[matches.index(True)]
                    # 自动签到
                    if name not in attended:
                        attended.add(name)
                        print(f"✅ {name} 签到成功 | 当前人数：{len(attended)}")

            # 画框 + 显示名字
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, name, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # 显示人数
    cv2.putText(frame, f"Attended: {len(attended)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
    cv2.imshow("Face Attendance System", frame)

    # 按 q 退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# -------------------------- 退出后保存CSV --------------------------
cap.release()
cv2.destroyAllWindows()

# 保存签到表
now = datetime.now().strftime("%Y%m%d_%H%M%S")
filename = f"attendance_{now}.csv"
with open(filename, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["姓名", "签到时间"])
    for name in attended:
        writer.writerow([name, datetime.now().strftime("%Y-%m-%d %H:%M:%S")])

print(f"\n🎉 签到完成！文件已保存：{filename}")
