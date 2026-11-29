"""从 RTSP/视频流拉流 -> 逐帧眼部遮挡检测 -> 输出标注帧。

这是「眼镜第一视角」最直接的应用：实时判断眼睛是否被遮挡，并标注双眼坐标。
鼻咽癌(3D)与阴道管(多帧)属于批量/离线推理，走 serve/app.py 的 HTTP 接口。

用法：
  # 摄像头
  python serve/stream_consumer.py --source 0
  # RTSP 流（眼镜推流到中转服务器后）
  python serve/stream_consumer.py --source rtsp://localhost:8554/surgery
  # 本地视频文件
  python serve/stream_consumer.py --source test.mp4 --out out.mp4
"""
import argparse

import cv2

from serve.engine import EyeEngine


def main():
    ap = argparse.ArgumentParser(description="眼部遮挡实时检测")
    ap.add_argument("--source", default="0", help="rtsp URL / 视频文件 / 摄像头编号")
    ap.add_argument("--ckpt", default="checkpoints_eye/best.pth", help="眼部遮挡权重")
    ap.add_argument("--out", default=None, help="输出视频路径（可选）")
    ap.add_argument("--no_show", action="store_true", help="不弹窗显示")
    args = ap.parse_args()

    engine = EyeEngine.from_checkpoint(args.ckpt)
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        print(f"[错误] 无法打开源: {args.source}")
        return

    writer = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        H, W = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = engine.predict(rgb)

        # 标注双眼坐标
        kp = res["keypoints"]  # [lx, ly, rx, ry] 归一化
        for nx, ny in ((kp[0], kp[1]), (kp[2], kp[3])):
            cv2.circle(frame, (int(nx * W), int(ny * H)), 4, (0, 255, 0), -1)

        # 遮挡状态
        label = "OCCLUDED" if res["occluded"] else "CLEAR"
        color = (0, 0, 255) if res["occluded"] else (0, 255, 0)
        cv2.putText(frame, f"{label} {res['confidence']:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        if writer is None and args.out:
            writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"),
                                     20.0, (W, H))
        if writer is not None:
            writer.write(frame)
        if not args.no_show:
            cv2.imshow("eye-occlusion", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    print("完成")


if __name__ == "__main__":
    main()
