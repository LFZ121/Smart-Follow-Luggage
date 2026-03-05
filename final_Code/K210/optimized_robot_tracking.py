import sensor, image, time, lcd, gc
from maix import KPU
from modules import ybserial
from robot_Lib import Robot
from simplePID import PID

# PID 参数
PIDx = (30, 1, 3)  # PID 控制器的比例、积分和微分参数（X轴）
PIDy = (5, 0, 2)   # PID 控制器的比例、积分和微分参数（Y轴）
SCALE = 1000.0     # 用于缩放 PID 参数的比例

# 初始化 PID 控制器
PID_x = PID(160, PIDx[0] / SCALE, PIDx[1] / SCALE, PIDx[2] / SCALE)
PID_y = PID(120, PIDy[0] / SCALE, PIDy[1] / SCALE, PIDy[2] / SCALE)

# 初始化硬件
ser = ybserial()  # 初始化串口通信
bot = Robot(ser)  # 初始化机器人控制对象
bot.set_beep(50)  # 配置蜂鸣器频率
bot.set_car_motion(0, 0, 0)  # 初始化小车运动状态
bot.set_pwm_servo(1, 90)  # 初始化舵机1角度
bot.set_pwm_servo(2, 90)  # 初始化舵机2角度

# 初始化 LCD 和摄像头
lcd.init()  # 初始化 LCD 显示器
sensor.reset()  # 重置摄像头模块
sensor.set_pixformat(sensor.RGB565)  # 设置摄像头为彩色模式
sensor.set_framesize(sensor.QVGA)  # 设置摄像头分辨率为 320x240
sensor.skip_frames(time=1000)  # 跳过初始帧
sensor.set_auto_gain(False)  # 关闭自动增益
sensor.set_auto_whitebal(False)  # 关闭自动白平衡
clock = time.clock()  # 初始化时钟对象，用于计算帧率

# 初始化 YOLO 模型
od_img = image.Image(size=(320, 256))  # 创建一个空白图像，用于 YOLO 输入
names = ['body']  # 检测目标的类别名称
anchor = (0.0978, 0.1758, 0.1842, 0.3834, 0.3532, 0.5982, 0.4855, 1.1146, 0.8869, 1.6407, 1.2388, 3.4157, 2.0942, 2.1114, 2.7138, 5.0008, 6.0293, 6.4540)
body_kpu = KPU()  # 初始化 KPU 对象（用于硬件加速的神经网络推理）
body_kpu.load_kmodel("/sd/KPU/head_body_detect/person_detect_v1.kmodel")  # 加载 YOLO 模型文件
body_kpu.init_yolo2(anchor, anchor_num=len(anchor) // 2, img_w=320, img_h=240, net_w=320, net_h=256, layer_w=10, layer_h=8, threshold=0.5, nms_value=0.2, classes=len(names))  # 配置 YOLO 模型参数

# 初始化丢失目标的相关变量
target_lost_time = 0  # 记录丢失目标的时间
max_lost_time = 2000  # 超时阈值（毫秒），超过此时间进入搜索模式
searching = False  # 是否处于搜索模式

print("初始化完成，开始目标跟踪...")

# 模块化：目标检测
def detect_target(img):
    """检测目标并返回检测框列表"""
    od_img.draw_image(img, 0, 0)  # 将图像拷贝到输入图像缓冲区
    od_img.pix_to_ai()  # 将图像转换为 AI 模型可以处理的格式
    body_kpu.run_with_output(input=od_img, getlist=False, get_feature=False)  # 执行 YOLO 推理
    return body_kpu.regionlayer_yolo2()  # 获取 YOLO 的检测结果

# 模块化：跟踪目标
def follow_target(blob):
    """处理目标跟踪逻辑，并调整小车运动"""
    x, y, w, h = blob[0], blob[1], blob[2] - blob[0], blob[3] - blob[1]  # 计算目标框的位置和大小
    cx, cy = x + w // 2, y + h // 2  # 计算目标的中心点
    value_x = PID_x.incremental(cx)  # 调用 PID 控制器计算 X 轴调整值
    value_y = PID_y.incremental(cy)  # 调用 PID 控制器计算 Y 轴调整值
    bot.set_car_motion(value_y, 0, value_x)  # 调整小车运动
    return (x, y, w, h, cx, cy)

# 模块化：搜索模式
def enter_search_mode():
    """进入搜索模式"""
    print("目标丢失，进入搜索模式...")
    bot.set_car_motion(0, 0, 15)  # 小车左右旋转寻找目标

try:
    while True:
        gc.collect()  # 垃圾回收，防止内存泄漏
        clock.tick()  # 记录帧开始时间
        img = sensor.snapshot()  # 获取摄像头图像
        body_boxes = detect_target(img)  # 检测目标

        if len(body_boxes) > 0:
            # 找到最大的目标
            largest_blob = max(body_boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            x, y, w, h, cx, cy = follow_target(largest_blob)  # 跟随目标
            img.draw_rectangle(x, y, w, h, color=(255, 0, 0))  # 绘制目标框
            img.draw_cross(cx, cy, color=(0, 255, 0))  # 绘制目标中心点
            target_lost_time = 0  # 重置丢失目标时间
            searching = False
        else:
            # 未检测到目标，累加丢失目标时间
            target_lost_time += clock.avg()
            if target_lost_time > max_lost_time:
                enter_search_mode()  # 进入搜索模式
                searching = True

        # 显示帧率和模式信息
        fps = clock.fps()
        if searching:
            img.draw_string(10, 10, "Mode: Searching", color=(255, 0, 0), scale=2.0)
        else:
            img.draw_string(10, 10, "Mode: Following", color=(0, 255, 0), scale=2.0)
        img.draw_string(0, 0, "%2.1ffps" % fps, color=(0, 60, 128), scale=2.0)
        lcd.display(img)  # 显示图像

except Exception as e:
    print(f"异常: {str(e)}")
    body_kpu.deinit()  # 释放 YOLO 模型资源
    del body_kpu
    gc.collect()  # 垃圾回收