import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rcl_interfaces.msg import SetParametersResult
import numpy as np
import cv2
import threading
import queue
import time
import json
import os
from typing import Union
from collections import deque
from typing import Tuple, List, Dict, Optional
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from std_msgs.msg import Float32, Bool
from hero_aiming_msg.msg import GimbalControl

class ThreadSafeData:
    """线程安全的数据容器"""
    def __init__(self):
        self.lock = threading.RLock()
        self.data = None
    
    def set(self, value):
        with self.lock:
            self.data = value
    
    def get(self):
        with self.lock:
            return self.data if self.data is not None else {}

class BallisticTable:
    """射表管理器：距离×初速度→[发射角度, 标准差]"""
    def __init__(self, height_diff=1.5):
        """
        Args:
            height_diff: 目标与发射点的高度差（米），正数表示目标更高
        """
        self.height_diff = height_diff  # 固定高度差
        self.table = {}  # 格式: {(distance, velocity): [pitch_angle, std]}
        self.default_velocity = 16.0  # 默认初速度 m/s
        
        # 加载射表
        self.load_table()
    
    def load_table(self):
        """加载CSV格式射表"""
        csv_file = "/home/jetson/hero_aiming_ws/reliable_ballistic_table.csv"
        import csv
        try:
            with open(csv_file, 'r') as f:
                reader = csv.DictReader(f)
                self.table = {}
                for row in reader:
                    # 假设csv有列: distance, velocity, pitch, std
                    distance = float(row['distance'])
                    velocity = float(row['velocity'])
                    pitch = float(row['pitch'])
                    std = float(row['std'])
                    self.table[(distance, velocity)] = [pitch, std]
        except FileNotFoundError:
            print(f"错误: 射表文件 {csv_file} 未找到")
            self.table = {}
        except Exception as e:
            print(f"加载射表时发生错误: {e}")
            self.table = {}
    def get_pitch(self, distance, velocity=None):
        """获取俯仰角"""
        if velocity is None:
            velocity = self.default_velocity
        
        key = (distance, velocity)
        if key in self.table:
            pitch, std = self.table[key]
            pitch = np.deg2rad(pitch)
            print(f"[DEBUG] BallisticTable: distance={distance}m, velocity={velocity}m/s -> pitch={pitch}rad (std={std})")
            return pitch
        else:
            print(f"[WARN] BallisticTable: No entry for distance={distance}, velocity={velocity}, using default 0.2rad")
            return 0.2  # 默认值

class AimFlags:
    """线程安全的标志位管理"""
    def __init__(self):
        self.lock = threading.RLock()
        self.yaw_aimed = threading.Event()
        self.pitch_aimed = threading.Event()
        self.fire_ready = threading.Event()
        self.feedback_active = threading.Event()
        self.control_busy = threading.Event()
        
    def reset_all(self):
        with self.lock:
            self.yaw_aimed.clear()
            self.pitch_aimed.clear()
            self.fire_ready.clear()
            self.feedback_active.clear()
            self.control_busy.clear()

class AimingStateMachine:
    """（三步：偏航瞄准→俯仰瞄准→开火）"""
    
    def __init__(self, node):
        self.node = node
        # 只有四个核心状态
        self.STATES = {
            "IDLE": 0,          # 空闲
            "YAW_AIMING": 1,    # 偏航瞄准
            "PITCH_AIMING": 2,  # 俯仰瞄准
            "FIRING": 3,        # 开火
            "FEEDBACK": 4       # 反馈修正
        }
        
        self.current_state = "IDLE"
        self.lock = threading.RLock()
        
        # 状态数据
        self.target_yaw = 0.0
        self.target_pitch = 0.0
        self.yaw_aimed = False
        self.pitch_aimed = False
        self.fire_ready = False
        
    def set_state(self, new_state):
        """设置新状态"""
        with self.lock:
            if new_state in self.STATES:
                old_state = self.current_state
                self.current_state = new_state
                self.node.get_logger().debug(f"状态转移: {old_state} → {new_state}")
                return True
            return False
    
    def get_state(self):
        """获取当前状态"""
        with self.lock:
            return self.current_state
    
    def reset(self):
        """重置状态"""
        with self.lock:
            self.current_state = "IDLE"
            self.yaw_aimed = False
            self.pitch_aimed = False
            self.fire_ready = False
            self.node.get_logger().info("状态机已重置")
    
    def is_state(self, state_name):
        """检查当前状态"""
        with self.lock:
            return self.current_state == state_name

class PositionRecognitionSystem:
    """位置识别系统（可扩展）"""
    def __init__(self):
        self.templates = {}  # 存储位置模板
        
    def add_position_template(self, name, image_template, real_world_distance):
        """添加位置模板"""
        self.templates[name] = {
            'template': image_template,
            'distance': real_world_distance
        }
    
    def recognize_position(self, image):
        """识别图像中的位置"""
        # 这里可以实现模板匹配、特征匹配等算法
        # 返回位置名称和估计距离
        
        # 简化实现
        return 'unknown', 0.0

class HeroAimingNode(Node):
    def __init__(self):
        super().__init__('hero_aiming_node')
        
        # ========== 配置参数 ==========
        self.declare_parameter('height_diff', 1.5)
        self.declare_parameter('default_velocity', 16.0)
        self.declare_parameter('fire_interval', 0.1)
        self.declare_parameter('config1_path', '/home/jetson/hero_aiming_ws/分割绿色最新.json')
        self.declare_parameter('config2_path', '/home/jetson/hero_aiming_ws/瞄准用参数_绿灯检测.json')
        # 1. 视觉控制相关
        self.declare_parameter('yaw_error_gain', 0.01)  # 偏航误差增益
        self.declare_parameter('pitch_error_gain', 0.01)  # 俯仰误差调整系数
        self.declare_parameter('visual_aim_queue_size', 10)  # 视觉瞄准队列大小
        # 2. 状态机配置
        self.declare_parameter('state_machine_update_rate', 20.0)  # 状态机更新频率(Hz)
        self.declare_parameter('control_thread_rate', 50.0)  # 控制线程频率(Hz)
        self.declare_parameter('receive_thread_rate', 30.0)  # 接收线程频率(Hz)
        # 3. 反馈系统配置
        self.declare_parameter('feedback_num_frames', 45)  # 反馈计算帧数
        self.declare_parameter('feedback_timeout', 2)  # 反馈超时时间(s)
        self.declare_parameter('feedback_wait_factor', 1.1)  # 反馈等待系数
        # 4. 开火控制
        self.declare_parameter('aim_delay', 0.1)  # 瞄准到开火延迟(s)
        self.declare_parameter('fire_command_delay', 0.05)  # 开火指令间隔(s)
        # 5. 默认修正量
        self.declare_parameter('default_yaw_correction', 1.0)  # 默认偏航修正(度)
        self.declare_parameter('default_pitch_correction', 1.0)  # 默认俯仰修正(度)
        # 6. 队列配置
        self.declare_parameter('image_queue_size', 30)
        self.declare_parameter('control_queue_size', 10)
        # 7. 视觉处理参数
        self.declare_parameter('min_contour_area', 20)  # 最小轮廓面积
        self.declare_parameter('band_height', 5)  # 可能点纵向延展宽度
        self.declare_parameter('divd_weight', 10)  # 反馈分割宽度
        self.declare_parameter('divd_height', 10)  # 反馈分割高度        

        self.height_diff = self.get_parameter('height_diff').value
        self.default_velocity = self.get_parameter('default_velocity').value
        self.fire_interval = self.get_parameter('fire_interval').value
        self.yaw_error_gain = self.get_parameter('yaw_error_gain').value
        self.pitch_error_gain = self.get_parameter('pitch_error_gain').value
        self.visual_aim_queue_size = self.get_parameter('visual_aim_queue_size').value
        
        # 线程频率参数
        self.state_machine_rate = self.get_parameter('state_machine_update_rate').value
        self.control_thread_rate = self.get_parameter('control_thread_rate').value
        self.receive_thread_rate = self.get_parameter('receive_thread_rate').value
        
        # 反馈系统参数
        self.feedback_num_frames = self.get_parameter('feedback_num_frames').value
        self.feedback_timeout = self.get_parameter('feedback_timeout').value
        self.feedback_wait_factor = self.get_parameter('feedback_wait_factor').value
        
        # 开火控制参数
        self.aim_delay = self.get_parameter('aim_delay').value
        self.fire_command_delay = self.get_parameter('fire_command_delay').value
        
        # 默认修正量
        self.default_yaw_correction = np.deg2rad(
            self.get_parameter('default_yaw_correction').value)
        self.default_pitch_correction = np.deg2rad(
            self.get_parameter('default_pitch_correction').value)
        
        # 队列大小
        self.image_queue_size = self.get_parameter('image_queue_size').value
        self.control_queue_size = self.get_parameter('control_queue_size').value
        
        # 视觉处理参数
        self.min_contour_area = self.get_parameter('min_contour_area').value
        self.band_height = self.get_parameter('band_height').value
        self.divd_weight = self.get_parameter('divd_weight').value
        self.divd_height = self.get_parameter('divd_height').value
        
        # ========== 射表系统 ==========
        self.ballistic_table = BallisticTable(height_diff=self.height_diff)
        
        # ========== 状态机 ==========
        self.state_machine = AimingStateMachine(self)

        # ========== 共享数据（线程间通信） ==========
        # 接收线程 -> 处理线程
        self.sensor_data = ThreadSafeData()  # 所有传感器数据
        self.image_data = ThreadSafeData()   # 相机图像
        self.image_queue = queue.Queue(maxsize=self.image_queue_size)
        # 处理线程 -> 控制线程
        self.control_queue = queue.Queue(maxsize=self.control_queue_size)
        # 控制线程 -> 处理线程（反馈修正）
        self.correction_data = ThreadSafeData()  # 偏航和俯仰修正
        
        # 目标角度初始化放在这里
        self.target_yaw = 0.0
        self.target_pitch = 0.0
        
        # 修正量放到correction_data
        self.correction_data.set({
            'yaw_correction': np.deg2rad(1.0),
            'pitch_correction': np.deg2rad(1.0)
        })
        
        self.aim_flags = AimFlags()
        
        # ========== 位置识别系统 ==========
        self.position_system = PositionRecognitionSystem()
        
        # ========== 图像处理配置 ==========
        config1_path = self.get_parameter('config1_path').value
        with open(config1_path, 'r') as f:
            self.config1 = json.load(f)
        config2_path = self.get_parameter('config2_path').value
        with open(config2_path, 'r') as f:
            self.config2 = json.load(f)
        
        # 8. 二值化参数
        self.declare_parameter('1_rgb_b_min', self.config1["rgb"]["b_min"])
        self.declare_parameter('1_rgb_b_max', self.config1["rgb"]["b_max"])
        self.declare_parameter('1_rgb_g_min', self.config1["rgb"]["g_min"])
        self.declare_parameter('1_rgb_g_max', self.config1["rgb"]["g_max"])
        self.declare_parameter('1_rgb_r_min', self.config1["rgb"]["r_min"])
        self.declare_parameter('1_rgb_r_max', self.config1["rgb"]["r_max"])
        self.declare_parameter('2_rgb_b_min', self.config2["rgb"]["b_min"])
        self.declare_parameter('2_rgb_b_max', self.config2["rgb"]["b_max"])
        self.declare_parameter('2_rgb_g_min', self.config2["rgb"]["g_min"])
        self.declare_parameter('2_rgb_g_max', self.config2["rgb"]["g_max"])
        self.declare_parameter('2_rgb_r_min', self.config2["rgb"]["r_min"])
        self.declare_parameter('2_rgb_r_max', self.config2["rgb"]["r_max"])        
        # 形态学参数
        self.declare_parameter('1_morph_open', self.config1["morphology"]["open"])
        self.declare_parameter('1_morph_close', self.config1["morphology"]["close"])
        self.declare_parameter('1_morph_dilate', self.config1["morphology"]["dilate"])
        self.declare_parameter('1_morph_erode', self.config1["morphology"]["erode"])
        self.declare_parameter('2_morph_open', self.config2["morphology"]["open"])
        self.declare_parameter('2_morph_close', self.config2["morphology"]["close"])
        self.declare_parameter('2_morph_dilate', self.config2["morphology"]["dilate"])
        self.declare_parameter('2_morph_erode', self.config2["morphology"]["erode"]) 

        # 9. 调试参数
        self.declare_parameter('enable_debug_display', False)  # 是否启用调试窗口
        self.declare_parameter('debug_window_scale', 0.8)      # 调试窗口缩放比例
        self.declare_parameter('debug_auto_pause', False)  # 是否自动在关键点暂停
        self.enable_debug_display = self.get_parameter('enable_debug_display').value
        self.debug_window_scale = self.get_parameter('debug_window_scale').value
        self.debug_auto_pause = self.get_parameter('debug_auto_pause').value

        self.debug_mode_active = threading.Event()      # 调试模式是否激活
        self.debug_pause_requested = threading.Event()  # 暂停请求（空格键触发）
        self.debug_handle_paused = threading.Event()    # Handle线程实际暂停 ← 添加这行
        self.debug_exit_requested = threading.Event()   # 退出请求（q键触发）

        self.debug_lock = threading.RLock()
        self.debug_current_images = []  # 当前显示的图像列表
        self.debug_current_labels = []  # 对应的标签
        self.debug_single_images = {}   # 单张处理结果
        self.debug_current_index = 0    # 当前浏览的索引
        self.debug_paused_index = -1    # 暂停时的索引
        self.debug_is_paused = False    # 当前是否处于暂停状态
        
        # 调试信息
        self.debug_info = {
            'state': 'RUNNING',
            'frame_count': 0,
            'last_update': time.time(),
            'paused_time': 0
        }

        # ========== ROS2订阅器和发布器 ==========
        self.bridge = CvBridge()
        
        # 创建订阅器
        self.yaw_sub = self.create_subscription(
            Float32, '/gimbal/yaw', self.yaw_callback, 10
        )
        self.pitch_sub = self.create_subscription(
            Float32, '/gimbal/pitch', self.pitch_callback, 10
        )
        self.velocity_sub = self.create_subscription(
            Float32, '/ammo/velocity', self.velocity_callback, 10
        )
        self.cooling_sub = self.create_subscription(
            Float32, '/cooling/status', self.cooling_callback, 10
        )
        self.image_sub = self.create_subscription(
            Image, '/camera/image_raw', self.image_callback, 10
        )
        
        # 创建发布器
        self.gimbal_pub = self.create_publisher(GimbalControl, '/gimbal/control', 10)
        self.fire_pub = self.create_publisher(Bool, '/fire/command', 10)
        
        # 传感器数据缓存
        self.sensor_cache = {
            'gimbal_yaw': 0.0,
            'gimbal_pitch': 0.0,
            'ammo_velocity': 15.0,
            'cooling_status': 0.0,
            'distance': 20.0,
        }
        
        # ==========串行状态机 ==========
                # 状态机状态定义
        self.STATE_IDLE = 0          # 空闲状态
        self.STATE_RECEIVE = 1       # 接收信息阶段
        self.STATE_LOCATE = 2        # 定位阶段
        self.STATE_CALCULATE = 3     # 角度计算阶段
        self.STATE_CORRECT = 4       # yaw角度修正阶段
        self.STATE_CONTROL = 5       # 云台控制阶段
        self.STATE_SHOOT = 6         # 开火阶段
        self.STATE_FEEDBACK = 7      # 弹道反馈阶段
        self.current_state = self.STATE_IDLE  # 当前状态
        
        # 调试开关（阻塞状态转移，True表示阻塞，False表示正常运行）
        self.debug_block_receive = True    # 第一步调试：阻塞接收阶段转移
        self.debug_block_locate = True     # 第二步调试：阻塞定位阶段转移
        self.debug_block_control = True    # 第三步调试：阻塞控制阶段转移
        self.debug_block_shoot = True      # 第四步调试：阻塞开火阶段转移
        self.debug_block_feedback = True   # 第五步调试：阻塞反馈阶段转移
        
        # 数据存储参数
        self.ec_data = None          # 电控回传信息
        self.base_world_coords = None # 基地世界坐标系坐标 (x,y,z)
        self.car_world_coords = None  # 车体世界坐标系坐标 (x,y,z)
        self.ekf_angle = None        # EKF计算的最优发射角度
        self.yaw_feedback = 0.0      # yaw轴反馈值
        self.corrected_yaw = 0.0     # 修正后的yaw角度
        self.gimbal_angle = 0.0      # 云台目标角度
        self.gimbal_reached = False  # 云台是否到达目标角度
        self.shoot_flag = False      # 开火标志位
        self.trajectory_correction = 0.0  # 弹道修正量

        # 通信相关参数
        self.mid70_comm_port = "/dev/ttyUSB0"  # mid70通信端口
        self.gimbal_comm_port = "/dev/ttyUSB1" # 云台通信端口
        self.baudrate = 115200                 # 串口波特率

        # =============反馈状态机参数================
        # 偏航瞄准相关的状态变量
        self._yaw_aim_state = None  # 偏航瞄准状态字典
        self._yaw_p_gain = 0.003    # P控制增益（可调整）
        self._current_target_yaw = None  # 当前目标偏航角
        self._target_x_offset = 0   # 目标x坐标偏移量（从feedback获得）
        
        # 阈值参数
        self.yaw_error_threshold = 10  # 像素误差阈值
        self.yaw_stable_threshold = 2   # 稳定判断阈值
        self.yaw_consecutive_success_required = 3
        self.yaw_settle_count_required = 2


        # ========== 启动三个线程 ==========
        self.running = True
        
        self.receive_thread = threading.Thread(
            target=self.receive_worker, 
            name="ReceiveThread",
            daemon=True
        )
        
        self.handle_thread = threading.Thread(
            target=self.handle_worker_state_machine,
            name="HandleThread",
            daemon=True
        )
        
        self.control_thread = threading.Thread(
            target=self.control_worker,
            name="ControlThread",
            daemon=True
        )
        # 非阻塞式调试线程
        self.debug_thread = threading.Thread(
            target=self.debug_display_worker,
            name="DebugDisplayThread",
            daemon=True
        )
        # 如果启用调试显示，启动调试线程
     
        self.receive_thread.start()
        self.handle_thread.start()
        self.control_thread.start()
        
        self.get_logger().info(f"Hero Aiming Node Started (Height diff: {self.height_diff}m)")
        
        if self.enable_debug_display:
            self.debug_thread.start()
            self.get_logger().info("调试显示窗口已启用")

        # ========== 集成调参工具 ==========
        self.integrated_tuner1 = None
        self.integrated_tuner2 = None

        self.add_on_set_parameters_callback(self.parameters_callback)
    # ========== 回调函数 ==========
    def yaw_callback(self, msg):
        self.sensor_cache['gimbal_yaw'] = msg.data

    def pitch_callback(self, msg):
        self.sensor_cache['gimbal_pitch'] = msg.data

    def velocity_callback(self, msg):
        self.sensor_cache['ammo_velocity'] = msg.data

    def cooling_callback(self, msg):
        self.sensor_cache['cooling_status'] = msg.data

    def image_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            self.image_data.set(cv_image)
            if self.image_queue.full():
                try:
                    self.image_queue.get_nowait()
                except queue.Empty:
                    pass
            self.image_queue.put_nowait(cv_image.copy())
        except Exception as e:
            self.get_logger().error(f"Image conversion error: {e}")
    
    def parameters_callback(self, params):
        """处理参数更新"""
        for param in params:
            if param.name == 'yaw_error_gain':
                self.yaw_error_gain = param.value
                self.get_logger().info(f"更新 yaw_error_gain: {param.value}")
            elif param.name == 'pitch_error_gain':
                self.pitch_error_gain = param.value
                self.get_logger().info(f"更新 pitch_error_gain: {param.value}")

            elif param.name == '1_rgb_b_min':
                self.config1["rgb"]["b_min"] = int(param.value)
                self.get_logger().info(f"更新 RGB B_min: {param.value}")
            
            elif param.name == '1_rgb_b_max':
                self.config1["rgb"]["b_max"] = int(param.value)
                self.get_logger().info(f"更新 RGB B_max: {param.value}")
            
            elif param.name == '1_rgb_g_min':
                self.config1["rgb"]["g_min"] = int(param.value)
                self.get_logger().info(f"更新 RGB G_min: {param.value}")
            
            elif param.name == '1_rgb_g_max':
                self.config1["rgb"]["g_max"] = int(param.value)
                self.get_logger().info(f"更新 RGB G_max: {param.value}")
            
            elif param.name == '1_rgb_r_min':
                self.config1["rgb"]["r_min"] = int(param.value)
                self.get_logger().info(f"更新 RGB R_min: {param.value}")
            
            elif param.name == '1_rgb_r_max':
                self.config1["rgb"]["r_max"] = int(param.value)
                self.get_logger().info(f"更新 RGB R_max: {param.value}")
            
            # ========== 形态学参数更新 ==========
            elif param.name == '1_morph_open':
                self.config1["morphology"]["open"] = int(param.value)
                self.get_logger().info(f"更新 开运算核大小: {param.value}")
            
            elif param.name == '1_morph_close':
                self.config1["morphology"]["close"] = int(param.value)
                self.get_logger().info(f"更新 闭运算核大小: {param.value}")
            
            elif param.name == '1_morph_dilate':
                self.config1["morphology"]["dilate"] = int(param.value)
                self.get_logger().info(f"更新 膨胀核大小: {param.value}")
            
            elif param.name == '1_morph_erode':
                self.config1["morphology"]["erode"] = int(param.value)
                self.get_logger().info(f"更新 腐蚀核大小: {param.value}")
            elif param.name == '2_rgb_b_min':
                self.config2["rgb"]["b_min"] = int(param.value)
                self.get_logger().info(f"更新 RGB B_min: {param.value}")

            elif param.name == '2_rgb_b_max':
                self.config2["rgb"]["b_max"] = int(param.value)
                self.get_logger().info(f"更新 RGB B_max: {param.value}")

            elif param.name == '2_rgb_g_min':
                self.config2["rgb"]["g_min"] = int(param.value)
                self.get_logger().info(f"更新 RGB G_min: {param.value}")

            elif param.name == '2_rgb_g_max':
                self.config2["rgb"]["g_max"] = int(param.value)
                self.get_logger().info(f"更新 RGB G_max: {param.value}")

            elif param.name == '2_rgb_r_min':
                self.config2["rgb"]["r_min"] = int(param.value)
                self.get_logger().info(f"更新 RGB R_min: {param.value}")

            elif param.name == '2_rgb_r_max':
                self.config2["rgb"]["r_max"] = int(param.value)
                self.get_logger().info(f"更新 RGB R_max: {param.value}")

            # ========== 形态学参数更新 ==========
            elif param.name == '2_morph_open':
                self.config2["morphology"]["open"] = int(param.value)
                self.get_logger().info(f"更新 开运算核大小: {param.value}")

            elif param.name == '2_morph_close':
                self.config2["morphology"]["close"] = int(param.value)
                self.get_logger().info(f"更新 闭运算核大小: {param.value}")

            elif param.name == '2_morph_dilate':
                self.config2["morphology"]["dilate"] = int(param.value)
                self.get_logger().info(f"更新 膨胀核大小: {param.value}")

            elif param.name == '2_morph_erode':
                self.config2["morphology"]["erode"] = int(param.value)
                self.get_logger().info(f"更新 腐蚀核大小: {param.value}")
        
        return SetParametersResult(successful=True)
    # ========== RECEIVE线程 ==========
    def receive_worker(self):
        """接收线程：定时更新传感器数据"""
        while self.running and rclpy.ok():
            try:
                # 更新共享数据
                self.sensor_data.set(self.sensor_cache.copy())
                time.sleep(1.0 / self.receive_thread_rate)  # 使用参数化频率
            except Exception as e:
                self.get_logger().error(f"Receive thread error: {e}")
    # ========== HANDLE线程（非状态机） ==========
    def handle_worker(self):
        """重构后的处理线程：分步瞄准与开火流程"""
        while self.running and rclpy.ok():
            try:
                sensor_data = self.sensor_data.get()
                image = self.image_data.get()
                corrections = self.correction_data.get()
                yaw_correction = corrections.get('yaw_correction', 0.0)
                pitch_correction = corrections.get('pitch_correction', 0.0)

                print(f"\n[DEBUG] HandleThread: Starting new aiming cycle")
                print(f"[DEBUG] HandleThread: Current yaw={sensor_data.get('gimbal_yaw', 0.0):.3f}, "
                    f"pitch={sensor_data.get('gimbal_pitch', 0.0):.3f}")
                print(f"[DEBUG] HandleThread: Flags: {self.aim_flags.get_status()}")

                # 1. Yaw轴瞄准 - 修复：总是重新计算，不依赖标志位
                print(f"[DEBUG] HandleThread: Step 1 - Yaw aiming")
                if image is not None:
                    with self.image_queue.mutex:
                        frames = list(self.image_queue.queue)
                    
                    if frames:
                        target_x_point = self.visual_aim(frames)
                        print(f"[DEBUG] HandleThread: visual_aim returned x={target_x_point}")
                        
                        if target_x_point is not None:
                            x_center = frames[0].shape[1] / 2
                            print(f"[DEBUG] HandleThread: x_center={x_center}, width={frames[0].shape[1]}")
                            
                            # 修复：正确计算yaw偏移
                            target_yaw_init = (target_x_point - x_center) * self.yaw_error_gain
                            print(f"[DEBUG] HandleThread: yaw_offset={target_yaw_init:.4f}")
                            
                            gimbal_yaw = sensor_data.get('gimbal_yaw', 0.0)
                            self.target_yaw = gimbal_yaw + target_yaw_init + yaw_correction
                            print(f"[DEBUG] HandleThread: target_yaw={self.target_yaw:.3f} = "
                                f"{gimbal_yaw:.3f} + {target_yaw_init:.3f} + {yaw_correction:.3f}")
                        else:
                            # 视觉失败，使用当前位置
                            self.target_yaw = sensor_data.get('gimbal_yaw', 0.0) + yaw_correction
                    else:
                        self.target_yaw = sensor_data.get('gimbal_yaw', 0.0) + yaw_correction
                else:
                    self.target_yaw = sensor_data.get('gimbal_yaw', 0.0) + yaw_correction
                
                self.aim_flags.yaw_aimed.set()
                print(f"[DEBUG] HandleThread: Yaw aimed: {self.target_yaw:.3f}rad")

                # 2. Pitch轴瞄准
                print(f"[DEBUG] HandleThread: Step 2 - Pitch aiming")
                target_distance = sensor_data.get('distance', 20.0)
                ammo_velocity = sensor_data.get('ammo_velocity', self.default_velocity)
                print(f"[DEBUG] HandleThread: distance={target_distance}m, velocity={ammo_velocity}m/s")
                
                pitch_raw = self.ballistic_table.get_pitch(target_distance, ammo_velocity)
                self.target_pitch = pitch_raw + pitch_correction
                print(f"[DEBUG] HandleThread: pitch_raw={pitch_raw:.3f}, target_pitch={self.target_pitch:.3f}")
                
                self.aim_flags.pitch_aimed.set()

                # 3. 发送瞄准指令
                print(f"[DEBUG] HandleThread: Step 3 - Send aim command")
                control_cmd = {
                    'type': 'aim_only',
                    'yaw': self.target_yaw,
                    'pitch': self.target_pitch,
                    'fire': False,
                    'timestamp': time.time()
                }
                
                try:
                    self.control_queue.put_nowait(control_cmd)
                    print(f"[DEBUG] HandleThread: Aim command sent: yaw={self.target_yaw:.3f}, pitch={self.target_pitch:.3f}")
                except queue.Full:
                    print(f"[WARN] Control queue full")
                
                time.sleep(self.fire_command_delay)
                self.aim_flags.fire_ready.set()

                # 4. 发送开火指令
                print(f"[DEBUG] HandleThread: Step 4 - Send fire command")
                control_cmd = {
                    'type': 'aim_fire',
                    'yaw': self.target_yaw,
                    'pitch': self.target_pitch,
                    'fire': True,
                    'timestamp': time.time()
                }
                
                try:
                    self.control_queue.put_nowait(control_cmd)
                    print(f"[DEBUG] HandleThread: Fire command sent")
                except queue.Full:
                    print(f"[WARN] Control queue full")
                
                # 重置标志位
                self.aim_flags.reset_all()
                print(f"[DEBUG] HandleThread: Flags reset, starting feedback...")
                
                # 反馈计算
                self.feedback_calculation()

                time.sleep(self.aim_delay)
                
            except Exception as e:
                print(f"[ERROR] Handle thread error: {e}")
                import traceback
                traceback.print_exc()
                time.sleep(self.aim_delay)    
    # ========= HANDLE线程（状态机版） ==========
    def handle_worker_state_machine(self):
        """基于状态机的处理线程"""
        # 内部函数定义
        def process_yaw_aiming(sensor_data, image, yaw_correction):
            try:
                if image is None:
                    return False
                with self.image_queue.mutex:
                    frames = list(self.image_queue.queue)
                if not frames:
                    return False
                target_x_point = self.visual_aim(frames)
                if target_x_point is None:
                    return False
                x_center = frames[0].shape[1] / 2
                target_yaw_offset = (target_x_point - x_center) * self.yaw_error_gain
                gimbal_yaw = sensor_data.get('gimbal_yaw', 0.0)
                self.state_machine.target_yaw = gimbal_yaw + target_yaw_offset + yaw_correction
                self.get_logger().info(f"偏航瞄准完成: 目标角度={self.state_machine.target_yaw:.3f}rad")
                return True
            except Exception as e:
                self.get_logger().error(f"偏航瞄准处理错误: {e}")
                return False

        def process_pitch_aiming(sensor_data, pitch_correction):
            try:
                target_distance = sensor_data.get('distance', 20.0)
                ammo_velocity = sensor_data.get('ammo_velocity', self.default_velocity)
                pitch_raw = self.ballistic_table.get_pitch(target_distance, ammo_velocity)
                self.state_machine.target_pitch = pitch_raw + pitch_correction
                self.get_logger().info(f"俯仰瞄准完成: 距离={target_distance}m, 俯仰角={self.state_machine.target_pitch:.3f}rad")
                return True
            except Exception as e:
                self.get_logger().error(f"俯仰瞄准处理错误: {e}")
                return False

        def process_firing():
            try:
                aim_cmd = {
                    'type': 'aim_only',
                    'yaw': self.state_machine.target_yaw,
                    'pitch': self.state_machine.target_pitch,
                    'fire': False,
                    'timestamp': time.time()
                }
                time.sleep(0.1)
                fire_cmd = {
                    'type': 'aim_fire',
                    'yaw': self.state_machine.target_yaw,
                    'pitch': self.state_machine.target_pitch,
                    'fire': True,
                    'timestamp': time.time()
                }
                try:
                    self.control_queue.put_nowait(aim_cmd)
                    time.sleep(0.05)
                    self.control_queue.put_nowait(fire_cmd)
                    self.get_logger().info("开火流程完成")
                    return True
                except queue.Full:
                    self.get_logger().warn("控制队列已满")
                    return False
            except Exception as e:
                self.get_logger().error(f"开火处理错误: {e}")
                return False

        def _should_do_feedback():
            return True

        def start_feedback_calculation():
            self.feedback_calculation()

        # 主循环
        while self.running and rclpy.ok():

            try:
                # 检查是否被调试暂停
                if self.debug_handle_paused.is_set():
                    self.get_logger().debug("Handle线程被调试暂停")
                    time.sleep(0.1)  # 暂停时睡眠
                    continue            

                current_state = self.state_machine.get_state()
                sensor_data = self.sensor_data.get() or {}
                image = self.image_data.get()
                corrections = self.correction_data.get() or {}
                yaw_correction = corrections.get('yaw_correction', 0.0)
                pitch_correction = corrections.get('pitch_correction', 0.0)

                if current_state == "IDLE":
                    if image is not None:
                        self.get_logger().info("检测到图像，开始偏航瞄准")
                        self.state_machine.set_state("YAW_AIMING")

                elif current_state == "YAW_AIMING":
                    if process_yaw_aiming(sensor_data, image, yaw_correction):

                        if self.enable_debug_display:
                            with self.image_queue.mutex:
                                frames = list(self.image_queue.queue)
                            
                            single_images = self._get_debug_images(frames)
                            self.display_debug(
                                images=frames[-10:],  # 只显示最近10帧
                                labels=[f"YawAim_{i}" for i in range(min(10, len(frames)))],
                                single_images=single_images,
                                auto_pause=False  # 这里可以设为True来自动暂停
                            )
                    
                        self.state_machine.set_state("PITCH_AIMING")
                    else:
                        self.get_logger().warn("偏航瞄准失败，返回空闲")
                        self.state_machine.set_state("IDLE")

                elif current_state == "PITCH_AIMING":
                    if process_pitch_aiming(sensor_data, pitch_correction):
                        self.state_machine.set_state("FIRING")
                    else:
                        self.get_logger().warn("俯仰瞄准失败，返回空闲")
                        self.state_machine.set_state("IDLE")

                elif current_state == "FIRING":
                    if process_firing():
                        if _should_do_feedback():
                            self.state_machine.set_state("FEEDBACK")
                        else:
                            self.state_machine.set_state("IDLE")
                    else:
                        self.get_logger().warn("开火失败，返回空闲")
                        self.state_machine.set_state("IDLE")

                elif current_state == "FEEDBACK":
                    if not hasattr(self, '_feedback_started'):
                        start_feedback_calculation()
                        self._feedback_started = True
                    # 只要 feedback_running 为 False 就跳回 IDLE
                    if not getattr(self.aim_flags, 'feedback_running', False):
                        self.state_machine.set_state("IDLE")
                        if hasattr(self, '_feedback_started'):
                            delattr(self, '_feedback_started')

                time.sleep(1.0 / self.state_machine_rate)  # 20Hz
            except Exception as e:
                self.get_logger().error(f"状态机处理错误: {e}")
                time.sleep(1.0 / self.state_machine_rate)    
    # ========= HANDLE线程（状态机版串行） ==========
    def handle_worker_state_machine_serial(self):
        # -------------------------- 内部辅助函数定义 --------------------------
        def receive_ec_and_image_data():
            """辅助函数：接收电控回传信息和图片信息"""
            # 模拟接收电控和图片数据（实际需替换为真实硬件通信逻辑）
            print("【接收阶段】正在接收电控回传信息和图片信息...")
            self.ec_data = {"speed": 0.5, "position": (10, 5), "status": "normal"}
            self.image_data = {"frame": np.zeros((480, 640, 3)), "timestamp": time.time()}
            print(f"【接收阶段】接收完成 - 电控数据: {self.ec_data}, 图片数据时间戳: {self.image_data['timestamp']}")
            return self.ec_data is not None and self.image_data is not None

        def communicate_with_mid70():
            """辅助函数：与mid70通信获取基地和车体世界坐标"""
            print("【定位阶段】正在与mid70通信获取坐标...")
            # 模拟mid70通信（实际需替换为真实通信逻辑）
            self.base_world_coords = (100.2, 50.5, 10.0)
            self.car_world_coords = (20.3, 15.8, 0.5)
            print(f"【定位阶段】mid70通信完成 - 基地坐标: {self.base_world_coords}, 车体坐标: {self.car_world_coords}")
            return self.base_world_coords is not None and self.car_world_coords is not None

        def calculate_ekf_angle():
            """辅助函数：通过EKF计算最优发射角度"""
            print("【计算阶段】正在通过EKF计算最优发射角度...")
            # 模拟EKF算法（实际替换为已验证的EKF逻辑）
            # 假数据验证：输入已知坐标，验证角度计算是否符合数理逻辑
            dx = self.base_world_coords[0] - self.car_world_coords[0]
            dy = self.base_world_coords[1] - self.car_world_coords[1]
            dz = self.base_world_coords[2] - self.car_world_coords[2]
            self.ekf_angle = np.arctan2(dz, np.sqrt(dx**2 + dy**2)) * 180 / np.pi  # 转角度制
            print(f"【计算阶段】EKF角度计算完成 - 最优发射角度: {self.ekf_angle:.2f}°")
            return self.ekf_angle is not None

        def correct_yaw_angle():
            """辅助函数：读取yaw反馈值并修正角度"""
            print("【修正阶段】正在读取yaw反馈并修正角度...")
            # 模拟读取yaw反馈（实际替换为硬件读取逻辑）
            self.yaw_feedback = np.random.uniform(-5.0, 5.0)  # 模拟反馈值
            # 第一发无反馈，直接透传；非第一发则修正
            if self.ekf_angle is not None:
                self.corrected_yaw = self.ekf_angle - self.yaw_feedback if self.shoot_flag else self.ekf_angle
            print(f"【修正阶段】yaw修正完成 - 原始角度: {self.ekf_angle:.2f}°, 反馈值: {self.yaw_feedback:.2f}°, 修正后: {self.corrected_yaw:.2f}°")
            return True

        def control_gimbal():
            """辅助函数：控制云台转到目标角度"""
            print(f"【控制阶段】正在控制云台转到目标角度 {self.corrected_yaw:.2f}°...")
            # 模拟云台控制协议（实际替换为真实通信协议）
            self.gimbal_angle = self.corrected_yaw
            # 模拟云台到位检测
            time.sleep(0.5)  # 模拟云台转动耗时
            self.gimbal_reached = True
            print(f"【控制阶段】云台控制完成 - 目标角度: {self.corrected_yaw:.2f}°, 到位状态: {self.gimbal_reached}")
            return self.gimbal_reached

        def trigger_shoot():
            """辅助函数：发送开火标志位"""
            print("【开火阶段】正在发送开火标志位...")
            # 模拟开火指令发送
            self.shoot_flag = True
            print(f"【开火阶段】开火完成 - 开火标志位: {self.shoot_flag}")
            return self.shoot_flag

        def feedback_trajectory():
            """辅助函数：分割弹道轨迹并计算修正量"""
            print("【反馈阶段】正在分割弹道轨迹并计算修正量...")
            # 模拟VisualCorrector计算修正量（实际替换为真实算法）
            self.trajectory_correction = np.random.uniform(-1.0, 1.0)  # 模拟修正量
            print(f"【反馈阶段】反馈完成 - 弹道修正量: {self.trajectory_correction:.2f}°")
            return self.trajectory_correction is not None

        def debug_block_prompt(state_name):
            """辅助函数：调试阻塞提示，等待用户输入后继续"""
            input(f"\n【调试阻塞】{state_name}阶段完成，确认数据正确后按Enter键继续...\n")

        while self.running and rclpy.ok():
            try:
                # 空闲状态：进入接收阶段
                if self.current_state == self.STATE_IDLE:
                    print("\n========== 进入空闲状态，准备启动状态机 ==========")
                    self.current_state = self.STATE_RECEIVE

                # 1. 接收阶段：收集电控和图片信息
                elif self.current_state == self.STATE_RECEIVE:
                    print("\n========== 进入【接收阶段】 ==========")
                    # 执行接收逻辑
                    receive_success = receive_ec_and_image_data()
                    
                    # 第一步调试：阻塞状态转移
                    if self.debug_block_receive and receive_success:
                        debug_block_prompt("接收")
                        self.debug_block_receive = False  # 调试完成后关闭阻塞
                    
                    # 接收成功则进入定位阶段
                    if receive_success:
                        self.current_state = self.STATE_LOCATE
                    else:
                        print("【接收阶段】数据接收失败，重试...")
                        time.sleep(0.1)

                # 2. 定位阶段：图像处理+mid70通信获取坐标
                elif self.current_state == self.STATE_LOCATE:
                    print("\n========== 进入【定位阶段】 ==========")
                    # 执行定位逻辑
                    locate_success = communicate_with_mid70()
                    
                    # 第二步调试：阻塞状态转移
                    if self.debug_block_locate and locate_success:
                        debug_block_prompt("定位")
                        self.debug_block_locate = False  # 调试完成后关闭阻塞
                    
                    # 定位成功则进入计算阶段
                    if locate_success:
                        self.current_state = self.STATE_CALCULATE
                    else:
                        print("【定位阶段】mid70通信失败，重试...")
                        time.sleep(0.1)

                # 3. 计算阶段：EKF最优角度估计
                elif self.current_state == self.STATE_CALCULATE:
                    print("\n========== 进入【计算阶段】 ==========")
                    # 执行EKF角度计算
                    calculate_success = calculate_ekf_angle()
                    
                    # 计算成功则进入修正阶段
                    if calculate_success:
                        self.current_state = self.STATE_CORRECT
                    else:
                        print("【计算阶段】EKF角度计算失败，重试...")
                        time.sleep(0.1)

                # 4. 修正阶段：读取yaw反馈并修正角度
                elif self.current_state == self.STATE_CORRECT:
                    print("\n========== 进入【修正阶段】 ==========")
                    # 执行yaw角度修正
                    correct_success = correct_yaw_angle()
                    
                    # 修正成功则进入控制阶段
                    if correct_success:
                        self.current_state = self.STATE_CONTROL
                    else:
                        print("【修正阶段】yaw角度修正失败，重试...")
                        time.sleep(0.1)

                # 5. 控制阶段：控制云台转到目标角度
                elif self.current_state == self.STATE_CONTROL:
                    print("\n========== 进入【控制阶段】 ==========")
                    # 执行云台控制
                    control_success = control_gimbal()
                    
                    # 第三步调试：阻塞状态转移
                    if self.debug_block_control and control_success:
                        debug_block_prompt("云台控制")
                        self.debug_block_control = False  # 调试完成后关闭阻塞
                    
                    # 云台到位则进入开火阶段
                    if control_success:
                        self.current_state = self.STATE_SHOOT
                    else:
                        print("【控制阶段】云台未到位，重试...")
                        time.sleep(0.1)

                # 6. 开火阶段：发送开火标志位
                elif self.current_state == self.STATE_SHOOT:
                    print("\n========== 进入【开火阶段】 ==========")
                    # 执行开火逻辑
                    shoot_success = trigger_shoot()
                    
                    # 第四步调试：阻塞状态转移
                    if self.debug_block_shoot and shoot_success:
                        debug_block_prompt("开火")
                        self.debug_block_shoot = False  # 调试完成后关闭阻塞
                    
                    # 开火成功则进入反馈阶段
                    if shoot_success:
                        self.current_state = self.STATE_FEEDBACK
                    else:
                        print("【开火阶段】开火失败，重试...")
                        time.sleep(0.1)

                # 7. 反馈阶段：弹道轨迹分割+修正量计算
                elif self.current_state == self.STATE_FEEDBACK:
                    print("\n========== 进入【反馈阶段】 ==========")
                    # 执行反馈逻辑
                    feedback_success = feedback_trajectory()
                    
                    # 第五步调试：阻塞状态转移
                    if self.debug_block_feedback and feedback_success:
                        debug_block_prompt("弹道反馈")
                        self.debug_block_feedback = False  # 调试完成后关闭阻塞
                    
                    # 反馈完成则回到空闲状态（准备下一次发射）
                    if feedback_success:
                        self.current_state = self.STATE_IDLE
                        print("\n========== 一轮发射流程完成，回到空闲状态 ==========")
                    else:
                        print("【反馈阶段】弹道反馈失败，重试...")
                        time.sleep(0.1)

                # 状态机循环间隔（串行执行，可根据需求调整）
                time.sleep(0.01)
                
            except Exception as e:
                self.get_logger().error(f"Receive thread error: {e}")        
    # ========= HANDLE线程（状态机循环反馈） ==========
    def handle_worker_state_machine_loop_feedback(self):
        """基于状态机的处理线程"""
        # 内部函数定义
        def process_yaw_aiming_continuous(sensor_data, image):
            """连续闭环偏航瞄准（纯P控制）- 使用目标点偏移"""
            try:
                if image is None:
                    return False, None
                
                with self.image_queue.mutex:
                    frames = list(self.image_queue.queue)
                if not frames:
                    return False, None
                
                # 获取目标x坐标
                target_x_point = self.visual_aim(frames)
                if target_x_point is None:
                    return False, None
                
                # 计算目标点（图像中心 + feedback修正）
                x_center = frames[0].shape[1] / 2
                target_x = x_center + self._target_x_offset  # 这里是关键！
                
                # 计算当前误差（相对于修正后的目标点）
                current_error = target_x_point - target_x
                
                # 初始化瞄准状态（如果为None）
                if self._yaw_aim_state is None:
                    self._yaw_aim_state = {
                        'consecutive_success': 0,
                        'last_error': current_error,
                        'settle_count': 0
                    }
                
                # 检查是否达到目标精度
                if abs(current_error) < self.yaw_error_threshold:
                    self._yaw_aim_state['consecutive_success'] += 1
                    # 检查是否稳定
                    if abs(current_error - self._yaw_aim_state['last_error']) < self.yaw_stable_threshold:
                        self._yaw_aim_state['settle_count'] += 1
                    else:
                        self._yaw_aim_state['settle_count'] = 0
                else:
                    self._yaw_aim_state['consecutive_success'] = 0
                    self._yaw_aim_state['settle_count'] = 0
                
                # 更新上次误差
                self._yaw_aim_state['last_error'] = current_error
                
                # 如果连续多次成功且稳定，认为瞄准完成
                if (self._yaw_aim_state['consecutive_success'] >= self.yaw_consecutive_success_required and 
                    self._yaw_aim_state['settle_count'] >= self.yaw_settle_count_required):
                    self.get_logger().info(
                        f"偏航瞄准完成: 最终误差={current_error:.2f}像素, "
                        f"目标偏移={self._target_x_offset:+.2f}像素"
                    )
                    # 清理状态
                    self._yaw_aim_state = None
                    return True, None
                
                # 纯P控制：控制量 = 误差 * 比例系数
                control_output = current_error * self._yaw_p_gain
                
                # 获取当前云台角度
                gimbal_yaw = sensor_data.get('gimbal_yaw', 0.0)
                
                # 初始化或更新目标角度
                if self._current_target_yaw is None:
                    self._current_target_yaw = gimbal_yaw
                
                # 更新目标角度（增量式控制）
                self._current_target_yaw += control_output
                
                # 设置目标角度（不再加yaw_correction，因为已经在target_x中体现）
                self.state_machine.target_yaw = self._current_target_yaw
                
                # 发送控制命令
                control_cmd = {
                    'type': 'aim_only',
                    'yaw': self.state_machine.target_yaw,
                    'pitch': self.state_machine.target_pitch if hasattr(self.state_machine, 'target_pitch') else 0.0,
                    'fire': False,
                    'timestamp': time.time()
                }
                
                try:
                    self.control_queue.put_nowait(control_cmd)
                    self.get_logger().debug(
                        f"偏航闭环: 误差={current_error:.2f}px, "
                        f"目标偏移={self._target_x_offset:+.2f}px, "
                        f"控制量={control_output:.6f}rad"
                    )
                except queue.Full:
                    self.get_logger().warn("控制队列已满")
                    return False, None
                
                return False, None  # 返回False表示瞄准未完成
                
            except Exception as e:
                self.get_logger().error(f"偏航瞄准处理错误: {e}")
                self._yaw_aim_state = None
                self._current_target_yaw = None
                return False, None
        def process_pitch_aiming(sensor_data, pitch_correction):
            try:
                target_distance = sensor_data.get('distance', 20.0)
                ammo_velocity = sensor_data.get('ammo_velocity', self.default_velocity)
                pitch_raw = self.ballistic_table.get_pitch(target_distance, ammo_velocity)
                self.state_machine.target_pitch = pitch_raw + pitch_correction
                self.get_logger().info(f"俯仰瞄准完成: 距离={target_distance}m, 俯仰角={self.state_machine.target_pitch:.3f}rad")
                return True
            except Exception as e:
                self.get_logger().error(f"俯仰瞄准处理错误: {e}")
                return False

        def process_firing():
            """开火流程 - 带角度校验和安全位检查"""
            try:
                # 首先发送瞄准命令
                aim_cmd = {
                    'type': 'aim_only',
                    'yaw': self.state_machine.target_yaw,
                    'pitch': self.state_machine.target_pitch,
                    'fire': False,
                    'timestamp': time.time()
                }
                
                try:
                    self.control_queue.put_nowait(aim_cmd)
                    self.get_logger().info("发送瞄准命令")
                except queue.Full:
                    self.get_logger().warn("控制队列已满，无法发送瞄准命令")
                    return False
                
                # 等待云台运动到目标位置
                time.sleep(0.05)  # 等待50ms让云台开始运动
                
                # 角度校验参数
                yaw_tolerance = 0.02  # 偏航角允许误差（弧度，约1.15度）
                pitch_tolerance = 0.02  # 俯仰角允许误差（弧度）
                max_check_attempts = 10  # 最大检查次数
                check_interval = 0.02  # 每次检查间隔（20ms）
                
                # 获取当前传感器数据
                for attempt in range(max_check_attempts):
                    sensor_data = self.sensor_data.get() or {}
                    current_yaw = sensor_data.get('gimbal_yaw', 0.0)
                    current_pitch = sensor_data.get('gimbal_pitch', 0.0)
                    
                    # 计算角度误差
                    yaw_error = abs(current_yaw - self.state_machine.target_yaw)
                    pitch_error = abs(current_pitch - self.state_machine.target_pitch)
                    
                    self.get_logger().debug(
                        f"角度校验[{attempt+1}/{max_check_attempts}]: "
                        f"偏航误差={yaw_error:.4f}rad, "
                        f"俯仰误差={pitch_error:.4f}rad"
                    )
                    
                    # 检查角度是否在允许范围内
                    if yaw_error <= yaw_tolerance and pitch_error <= pitch_tolerance:
                        self.get_logger().info(
                            f"角度校验通过: 偏航误差={yaw_error:.4f}rad, "
                            f"俯仰误差={pitch_error:.4f}rad"
                        )
                        
                        # 检查发射安全位
                        if hasattr(self, 'fire_safety_check') and callable(self.fire_safety_check):
                            if not self.fire_safety_check():
                                self.get_logger().warn("发射安全位检查未通过，禁止开火")
                                return False
                        
                        # 发送开火命令
                        fire_cmd = {
                            'type': 'aim_fire',
                            'yaw': self.state_machine.target_yaw,
                            'pitch': self.state_machine.target_pitch,
                            'fire': True,
                            'timestamp': time.time()
                        }
                        
                        try:
                            self.control_queue.put_nowait(fire_cmd)
                            self.get_logger().info(
                                f"开火命令已发送: 角度已到位, "
                                f"目标偏航={self.state_machine.target_yaw:.3f}rad, "
                                f"目标俯仰={self.state_machine.target_pitch:.3f}rad"
                            )
                            return True
                        except queue.Full:
                            self.get_logger().warn("控制队列已满，无法发送开火命令")
                            return False
                    
                    # 等待下一次检查
                    time.sleep(check_interval)
                
                # 超时未到位
                self.get_logger().warn(
                    f"角度校验超时: 最大尝试次数{max_check_attempts}次后仍未到位, "
                    f"放弃开火"
                )
                return False
                
            except Exception as e:
                self.get_logger().error(f"开火处理错误: {e}")
                return False
        def _should_do_feedback():
            return True

        def start_feedback_calculation():
            self.feedback_calculation()

        # 主循环
        while self.running and rclpy.ok():
            try:
                # 检查是否被调试暂停
                if self.debug_handle_paused.is_set():
                    self.get_logger().debug("Handle线程被调试暂停")
                    time.sleep(0.1)
                    continue            

                current_state = self.state_machine.get_state()
                sensor_data = self.sensor_data.get() or {}
                image = self.image_data.get()
                corrections = self.correction_data.get() or {}
                yaw_correction = corrections.get('yaw_correction', 0.0)
                pitch_correction = corrections.get('pitch_correction', 0.0)

                if current_state == "IDLE":
                    if image is not None:
                        self.get_logger().info("检测到图像，开始偏航瞄准")
                        # 进入YAW_AIMING状态前清理可能存在的旧状态
                        if hasattr(self, '_yaw_aim_state'):
                            delattr(self, '_yaw_aim_state')
                        if hasattr(self, '_yaw_p_gain'):
                            delattr(self, '_yaw_p_gain')
                        if hasattr(self, '_current_target_yaw'):
                            delattr(self, '_current_target_yaw')
                        self.state_machine.set_state("YAW_AIMING")

                elif current_state == "YAW_AIMING":
                    completed, _ = process_yaw_aiming_continuous(sensor_data, image)
                    
                    if completed:
                        # 瞄准完成，进入下一阶段
                        if self.enable_debug_display:
                            with self.image_queue.mutex:
                                frames = list(self.image_queue.queue)
                            
                            single_images = self._get_debug_images(frames)
                            self.display_debug(
                                images=frames[-10:],
                                labels=[f"YawAim_{i}" for i in range(min(10, len(frames)))],
                                single_images=single_images,
                                auto_pause=False
                            )
                        
                        self.state_machine.set_state("PITCH_AIMING")
                    
                    # 如果瞄准未完成，继续留在YAW_AIMING状态，不进入下一阶段

                elif current_state == "PITCH_AIMING":
                    if process_pitch_aiming(sensor_data, pitch_correction):
                        self.state_machine.set_state("FIRING")
                    else:
                        self.get_logger().warn("俯仰瞄准失败，返回空闲")
                        self.state_machine.set_state("IDLE")

                elif current_state == "FIRING":
                    if process_firing():
                        if _should_do_feedback():
                            self.state_machine.set_state("FEEDBACK")
                        else:
                            self.state_machine.set_state("IDLE")
                    else:
                        self.get_logger().warn("开火失败，返回空闲")
                        self.state_machine.set_state("IDLE")

                elif current_state == "FEEDBACK":
                    if not hasattr(self, '_feedback_started'):
                        start_feedback_calculation()
                        self._feedback_started = True
                    if not getattr(self.aim_flags, 'feedback_running', False):
                        self.state_machine.set_state("IDLE")
                        if hasattr(self, '_feedback_started'):
                            delattr(self, '_feedback_started')

                time.sleep(1.0 / self.state_machine_rate)  # 20Hz
                
            except Exception as e:
                self.get_logger().error(f"状态机处理错误: {e}")
                time.sleep(1.0 / self.state_machine_rate)
    # ========== FEEDBACK计算 ========
    def feedback_calculation(self):
        """
        等待图像自然更新10帧，然后统一处理
        """
        setattr(self.aim_flags, 'feedback_running', True)
        wait_time = 1.5
        #self.get_logger().info(f"Starting feedback: waiting for {num_frames} new frames...")
        self.get_logger().info(f"等待{wait_time}s，让相机缓存30帧图像...")
        time.sleep(wait_time)  # 等待相机更新图像
        # 4. 核心取帧逻辑（仅1行！直接取出所有帧并复制）
        collected_frames = [self.image_queue.get_nowait().copy() for _ in range(self.image_queue.qsize())]
        # 批量处理
        if collected_frames:
            x_point = self.vis_feedback(collected_frames, x_point=True)
            x_center = self.vis_feedback(collected_frames, x_center=True) 

            if x_point is not None and x_center is not None:
                # 计算弹着点偏差（像素）
                pixel_error = x_point - x_center
                new_yaw_corr = (x_point - x_center) * self.yaw_error_gain
                new_pitch_corr = 0
                # 更新目标点偏移量（累积修正）
                # 如果弹着点偏左（pixel_error < 0），下次瞄准应该偏右，所以减去pixel_error
                # 例如：弹着点偏左5像素（pixel_error = -5），则下次瞄准偏右5像素（offset增加+5）
                self._target_x_offset -= pixel_error  # 注意这里是减号！
                
                self.get_logger().info(
                    f"Feedback更新: 弹着点偏差={pixel_error:+.2f}像素, "
                    f"新目标偏移={self._target_x_offset:+.2f}像素"
                )
            else:
                self.get_logger().warn("Feedback: 无法获取弹着点或图像中心")


        self.correction_data.set({
            'yaw_correction': new_yaw_corr,
            'pitch_correction': new_pitch_corr
        })
        self.get_logger().info(f"Feedback updated: yaw={new_yaw_corr:.3f}, pitch={new_pitch_corr:.3f}")

        setattr(self.aim_flags, 'feedback_running', False)
    # ========== CONTROL线程 ==========
    def control_worker(self):
        """控制线程：只负责发送云台控制和开火指令"""
        while self.running and rclpy.ok():
            try:
                # 从队列获取控制指令（非阻塞）
                try:
                    control_cmd = self.control_queue.get_nowait()
                    
                    if control_cmd['type'] in ['aim_only', 'aim_fire']:
                        # 1. 发布云台控制指令
                        gimbal_msg = GimbalControl()
                        gimbal_msg.yaw = control_cmd['yaw']
                        gimbal_msg.pitch = control_cmd['pitch']
                        gimbal_msg.fire = control_cmd['fire']
                        
                        # 发布到ROS2
                        self.gimbal_pub.publish(gimbal_msg)
                        
                        # 2. 如果开火，同时发布开火命令
                        if control_cmd['fire']:
                            fire_msg = Bool()
                            fire_msg.data = True
                            self.fire_pub.publish(fire_msg)
                            
                            self.get_logger().info(
                                f"Control sent: Yaw={control_cmd['yaw']:.3f}rad, "
                                f"Pitch={control_cmd['pitch']:.3f}rad, "
                                f"Fire={control_cmd['fire']}"
                            )
                        else:
                            self.get_logger().debug(
                                f"Control sent: Yaw={control_cmd['yaw']:.3f}rad, "
                                f"Pitch={control_cmd['pitch']:.3f}rad"
                            )
                    
                except queue.Empty:
                    # 没有控制指令，继续循环
                    pass
                
                time.sleep(0.02)  # 50Hz
                
            except Exception as e:
                self.get_logger().error(f"Control thread error: {e}")
                time.sleep(0.02)      

    def debug_display_worker(self):

        def prepare_display_image():

            def add_debug_overlay(img, label, img_height):
                    """添加调试信息覆盖层"""
                    # 状态栏背景
                    overlay = img.copy()
                    cv2.rectangle(overlay, (0, 0), (img.shape[1], 90), (40, 40, 40), -1)
                    cv2.addWeighted(overlay, 0.7, img, 0.3, 0, img)
                    
                    # 状态信息
                    state_text = f"状态: {self.debug_info['state']}"
                    frame_text = f"图像: {label} ({self.debug_current_index+1}/{len(self.debug_current_images)})"
                    time_text = f"最后更新: {time.time() - self.debug_info['last_update']:.1f}s前"
                    
                    cv2.putText(img, state_text, (10, 25), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    cv2.putText(img, frame_text, (10, 55), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                    cv2.putText(img, time_text, (10, 80), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                    
                    # 控制提示
                    controls = "空格:暂停/继续  n:下一张  p:上一张  s:保存  q:退出"
                    cv2.putText(img, controls, (10, img_height - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 255), 1)
                    
                    # 暂停状态特殊显示
                    if self.debug_is_paused:
                        pause_overlay = img.copy()
                        cv2.rectangle(pause_overlay, (0, 0), (img.shape[1], img.shape[0]), (0, 0, 100), -1)
                        cv2.addWeighted(pause_overlay, 0.3, img, 0.7, 0, img)
                        
                        pause_text = "调试暂停中..."
                        cv2.putText(img, pause_text, (img.shape[1]//2 - 80, img.shape[0]//2), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)


            """准备显示图像"""
            if not self.debug_current_images:
                # 创建空图像显示状态
                empty_img = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(empty_img, "等待调试数据...", (200, 240), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                return empty_img
            
            # 获取当前图像
            if 0 <= self.debug_current_index < len(self.debug_current_images):
                current_img = self.debug_current_images[self.debug_current_index]
                current_label = self.debug_current_labels[self.debug_current_index]
            else:
                self.debug_current_index = 0
                current_img = self.debug_current_images[0]
                current_label = self.debug_current_labels[0]
            
            # 缩放图像
            h, w = current_img.shape[:2]
            new_h = int(h * self.debug_window_scale)
            new_w = int(w * self.debug_window_scale)
            display_img = cv2.resize(current_img, (new_w, new_h))
            
            # 添加调试信息
            add_debug_overlay(display_img, current_label, new_h)
            
            return display_img

        def handle_debug_key(key):
            """处理调试按键"""
            if key == 255:  # 没有按键
                return
            
            def enter_pause_mode():
                """进入暂停模式"""
                if not self.debug_is_paused:
                    self.debug_is_paused = True
                    self.debug_paused_index = self.debug_current_index
                    self.debug_handle_paused.set()  # 暂停handle线程
                    self.debug_info['state'] = 'PAUSED'
                    self.debug_info['pause_start'] = time.time()
                    self.get_logger().info("调试暂停 - Handle线程已暂停")
            
            def exit_pause_mode():
                """退出暂停模式"""
                if self.debug_is_paused:
                    self.debug_is_paused = False
                    self.debug_handle_paused.clear()  # 恢复handle线程
                    self.debug_info['state'] = 'RUNNING'
                    if 'pause_start' in self.debug_info:
                        pause_duration = time.time() - self.debug_info['pause_start']
                        self.debug_info['paused_time'] += pause_duration
                        del self.debug_info['pause_start']
                    self.get_logger().info("调试恢复 - Handle线程继续运行")
            
            def save_current_image():
                """保存当前图像"""
                if not self.debug_current_images:
                    return
                    
                with self.debug_lock:
                    # 保存主图像
                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    filename = f"debug_{self.debug_current_labels[self.debug_current_index]}_{timestamp}.png"
                    cv2.imwrite(filename, self.debug_current_images[self.debug_current_index])
                    self.get_logger().info(f"调试: 图像已保存 -> {filename}")
                    
                    # 保存处理结果图像
                    for name, img in self.debug_single_images.items():
                        if img is not None:
                            result_filename = f"debug_{name}_{timestamp}.png"
                            cv2.imwrite(result_filename, img)
                            self.get_logger().info(f"调试: 处理结果已保存 -> {result_filename}")
        
            # 按键处理逻辑
            if key == ord(' '):  # 空格键：暂停/继续
                if self.debug_is_paused:
                    exit_pause_mode()
                    self.debug_pause_requested.clear()
                else:
                    self.debug_pause_requested.set()
                    enter_pause_mode()
                    
            elif key == ord('n') or key == ord('N'):  # 下一张
                if self.debug_current_images:
                    self.debug_current_index = (self.debug_current_index + 1) % len(self.debug_current_images)
                    
            elif key == ord('p') or key == ord('P'):  # 上一张
                if self.debug_current_images:
                    self.debug_current_index = (self.debug_current_index - 1) % len(self.debug_current_images)
                    
            elif key == ord('s') or key == ord('S'):  # 保存
                save_current_image()

            # elif key == ord('a') or key == ord('A'):  # A键：调整参数 ← 新增
            #     if self.debug_is_paused:
            #         print("\n[调试] 按下A键，启动调参工具...")
            #         # 使用线程启动，避免阻塞主循环
            #         tuning_thread = threading.Thread(
            #             target=self._run_integrated_tuner,
            #             name="TuningThread",
            #             daemon=True
            #         )
            #         tuning_thread.start()
                    
            #         # 等待调参工具启动
            #         time.sleep(0.5)
            #     else:
            #         print("[调试] 警告：只有在暂停状态下才能调参")

            elif key == ord('q') or key == ord('Q'):  # 退出调试
                self.debug_exit_requested.set()
                if self.debug_is_paused:
                    exit_pause_mode()

        """调试显示线程（持续运行）"""
        main_window_name = "Hero Aiming Debug"
        cv2.namedWindow(main_window_name, cv2.WINDOW_NORMAL)
        
        while self.running and rclpy.ok():
            try:
                # 检查是否应该退出
                if hasattr(self, 'debug_exit_requested') and self.debug_exit_requested.is_set():
                    break
                
                # 准备显示图像
                display_img = None
                with self.debug_lock:
                    display_img = prepare_display_image()
                
                if display_img is not None:
                    try:
                        # 只在主窗口存在且没有参数窗口时显示
                        cv2.imshow(main_window_name, display_img)
                        key = cv2.waitKey(30) & 0xFF
                        handle_debug_key(key)
                    except:
                        pass
                else:
                    # 没有图像时显示等待提示
                    empty_img = np.zeros((300, 500, 3), dtype=np.uint8)
                    cv2.putText(empty_img, "等待调试数据...", (100, 150), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                    try:
                        cv2.imshow(main_window_name, empty_img)
                        key = cv2.waitKey(30) & 0xFF
                        if key == ord('q'):
                            break
                    except:
                        pass
                
                time.sleep(0.033)  # ~30fps
                
            except Exception as e:
                self.get_logger().error(f"调试显示线程错误: {e}", throttle_duration_sec=5.0)
                time.sleep(1.0)
        
        # 清理
        try:
            cv2.destroyAllWindows()
        except:
            pass
        
        if hasattr(self, 'get_logger'):
            self.get_logger().info("调试显示已关闭")

    def _get_debug_images(self, frames):
        """获取调试图像"""
        single_images = {}
        
        if not frames or len(frames) == 0:
            return single_images
        
        try:
            # 示例：获取第一帧的二值化结果
            if len(frames) > 0:
                # 获取第一帧
                frame0 = frames[0].copy()
                
                # 应用两种二值化
                binary1 = self.apply_binarization(frame0, config_path_order=1)
                binary2 = self.apply_binarization(frame0, config_path_order=2)
                
                # 转换为彩色显示
                if len(binary1.shape) == 2:
                    binary1_color = cv2.cvtColor(binary1, cv2.COLOR_GRAY2BGR)
                    single_images['binary_基地'] = binary1_color
                if len(binary2.shape) == 2:
                    binary2_color = cv2.cvtColor(binary2, cv2.COLOR_GRAY2BGR)
                    single_images['binary_绿色'] = binary2_color
                
                # 原始图像
                single_images['original'] = frame0
                
                # 添加轮廓（如果有的话）
                if binary2 is not None and len(binary2.shape) == 2:
                    contours, _ = cv2.findContours(binary2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    contour_img = frame0.copy()
                    cv2.drawContours(contour_img, contours, -1, (0, 255, 0), 2)
                    single_images['contours'] = contour_img
        
        except Exception as e:
            self.get_logger().error(f"获取调试图像错误: {e}")
        
        return single_images

    def display_debug(self, 
                    images: Union[np.ndarray, List[np.ndarray], queue.Queue],
                    labels: Optional[List[str]] = None,
                    single_images: Optional[Dict[str, np.ndarray]] = None,
                    auto_pause: bool = False):
        """
        更新调试显示（非阻塞）
        
        Args:
            images: 图像数据
            labels: 标签
            single_images: 处理结果图像
            auto_pause: 是否自动暂停（用于关键点调试）
        """
        def process_debug_images(images, labels):
            """处理调试图像数据"""
            if isinstance(images, np.ndarray):
                self.debug_current_images.append(images.copy())
                self.debug_current_labels.append(labels[0] if labels and len(labels) > 0 else "Image")
                
            elif isinstance(images, list):
                for i, img in enumerate(images):
                    if img is not None:
                        self.debug_current_images.append(img.copy())
                        label = labels[i] if labels and i < len(labels) else f"Image_{i}"
                        self.debug_current_labels.append(label)
                        
            elif isinstance(images, queue.Queue):
                try:
                    with images.mutex:
                        queue_items = list(images.queue)
                        for i, img in enumerate(queue_items[-5:]):  # 只显示最近5帧
                            if img is not None:
                                self.debug_current_images.append(img.copy())
                                label = f"Queue_{i}" if not labels else labels[i] if i < len(labels) else f"Frame_{i}"
                                self.debug_current_labels.append(label)
                except:
                    pass

        if not self.enable_debug_display or self.debug_exit_requested.is_set():
            return
            
        with self.debug_lock:
            # 更新调试数据
            self.debug_current_images = []
            self.debug_current_labels = []
            self.debug_single_images = single_images if single_images else {}
            
            # 处理输入图像
            process_debug_images(images, labels)
            
            # 更新调试信息
            self.debug_info['frame_count'] = len(self.debug_current_images)
            self.debug_info['last_update'] = time.time()
            
            # 如果请求暂停或自动暂停，暂停handle线程
            if self.debug_pause_requested.is_set() or (auto_pause and self.debug_auto_pause):
                self.debug_handle_paused.set()
       
    def visual_aim(self, frame):
        mark = [] #绿色二值化结果，找中心
        mark_= [] #基地二值化结果，确定中心
        posible_centers = []
        for image in frame:
            mark.append(self.apply_binarization(image, config_path_order=2))   
        result_and = mark[0].copy()
        for i in range(1, len(mark)):
            result_and = cv2.bitwise_and(result_and, mark[i])

        contours, _ = cv2.findContours(result_and, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for i, contour in enumerate(contours):
            x, y, w, h = cv2.boundingRect(contour)
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            if hull_area > self.min_contour_area:
                posible_centers.append((x + w // 2, y + h // 2))
        
        for image in frame:
            mark_.append(self.apply_binarization(image, config_path_order = 1))  
        result_and = mark_[0].copy()
        result_or = mark_[0].copy()
        for i in range(1, len(mark_)):
            result_and = cv2.bitwise_and(result_and, mark_[i])
            result_or = cv2.bitwise_or(result_or, mark_[i])

        center_scores = []
        height, width = result_and.shape

        if not posible_centers:
            return width // 2

        for (cx, cy) in posible_centers:
            y_min = max(0, cy - self.min_contour_area)
            y_max = min(height, cy + self.min_contour_area+1)
            band = result_and[y_min:y_max, :]
            white_count = np.sum(band == 255)
            center_scores.append(white_count)

        # 4. 选白色像素最多的点为最终center
        best_idx = int(np.argmax(center_scores))
        best_center = posible_centers[best_idx]

        return best_center[0]  # 返回x坐标
    
    def vis_feedback(self, frames, x_point=False, x_center=False, z_point=False):
        if x_point:
            divd_weight = self.divd_weight
            divd_height = self.divd_height
            mark = []
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
            for image in frames:
                mark.append(self.apply_binarization(image))
            result_or = mark[0].copy()
            result_and = mark[0].copy()

            for i in range(1, len(mark)):
                result_or = cv2.bitwise_or(result_or, mark[i])
                result_and = cv2.bitwise_and(result_and, mark[i])
            result_diff = cv2.subtract(result_or, result_and)
            result_and = cv2.morphologyEx(result_and, cv2.MORPH_CLOSE, kernel)    

            height, width = result_diff.shape
            interval_width = width // divd_weight
            interval_height = height // divd_height

            white_counts = []  # 存储每个区间的白像素数量
            interval_x_coords = []  # 存储每个区间的x坐标范围

            for i in range(divd_weight):
                x_start = i * interval_width
                x_end = (i + 1) * interval_width if i < divd_weight - 1 else width

                # 提取当前区间
                interval_region = result_diff[:, x_start:x_end]
                white_count = np.sum(interval_region == 255)
                white_counts.append(white_count)
                interval_x_coords.append((x_start, x_end))

            # 找到白像素最多的区间
            max_index = np.argmax(white_counts)
            max_x_start, max_x_end = interval_x_coords[max_index]
            max_midpoint = (max_x_start + max_x_end) // 2
            return max_midpoint        
        if x_center:
            return self.visual_aim(frames)
        if z_point:
            return 0
        return 0 
    
    def apply_binarization(self, frame, config_path_order = 1):
        """
        对单帧图像应用二值化
        """
        if config_path_order == 2: 
            config = self.config2
            kernel_open = np.ones((self.config2["morphology"]["open"], 
                                   self.config2["morphology"]["open"]), np.uint8)
            kernel_close = np.ones((self.config2["morphology"]["close"], 
                                    self.config2["morphology"]["close"]), np.uint8)
            kernel_dilate = np.ones((self.config2["morphology"]["dilate"], 
                                     self.config2["morphology"]["dilate"]), np.uint8)
            kernel_erode = np.ones((self.config2["morphology"]["erode"], 
                                    self.config2["morphology"]["erode"]), np.uint8)
        elif config_path_order == 1:
            config = self.config1
            kernel_open = np.ones((self.config1["morphology"]["open"], 
                                   self.config1["morphology"]["open"]), np.uint8)
            kernel_close = np.ones((self.config1["morphology"]["close"],    
                                    self.config1["morphology"]["close"]), np.uint8)
            kernel_dilate = np.ones((self.config1["morphology"]["dilate"], 
                                     self.config1["morphology"]["dilate"]), np.uint8)
            kernel_erode = np.ones((self.config1["morphology"]["erode"], 
                                    self.config1["morphology"]["erode"]), np.uint8)

        # HSV或RGB二值化
        if config["other"]["use_hsv"]:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            lower = np.array([config["hsv"]["h_min"], config["hsv"]["s_min"], config["hsv"]["v_min"]])
            upper = np.array([config["hsv"]["h_max"], config["hsv"]["s_max"], config["hsv"]["v_max"]])
            mask = cv2.inRange(hsv, lower, upper)
        else:
            b_min, b_max = config["rgb"]["b_min"], config["rgb"]["b_max"]
            g_min, g_max = config["rgb"]["g_min"], config["rgb"]["g_max"]
            r_min, r_max = config["rgb"]["r_min"], config["rgb"]["r_max"]
            mask_b = cv2.inRange(frame[:, :, 0], b_min, b_max)
            mask_g = cv2.inRange(frame[:, :, 1], g_min, g_max)
            mask_r = cv2.inRange(frame[:, :, 2], r_min, r_max)
            mask = cv2.bitwise_and(mask_b, mask_g)
            mask = cv2.bitwise_and(mask, mask_r)

        # ROI处理
        if config["other"]["use_roi"] and config["other"]["roi"] is not None:
            roi = config["other"]["roi"]
            x, y, w, h = roi["x"], roi["y"], roi["width"], roi["height"]
            roi_mask = np.zeros_like(mask)
            roi_mask[y:y+h, x:x+w] = 255
            mask = cv2.bitwise_and(mask, roi_mask)

        # 形态学操作
        if config["morphology"]["open"] > 0:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
        if config["morphology"]["close"] > 0:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
        if config["morphology"]["erode"] > 0:
            mask = cv2.erode(mask, kernel_erode, iterations=1)
        if config["morphology"]["dilate"] > 0:
            mask = cv2.dilate(mask, kernel_dilate, iterations=1)

        return mask

    def shutdown(self):
        """关闭节点"""
        self.running = False
        time.sleep(0.5)  # 给线程时间退出
        self.get_logger().info("Node shutdown complete")

    def _adjust_parameters_in_pause(self): #以后再说吧，太难写了怎么这么多冲突
        """基于测试版本扩展的参数调整窗口"""
        if not self.debug_is_paused:
            return
        
        self.get_logger().info("创建参数调整窗口")
        
        # 创建窗口
        window_name = "参数调整"
        
        # 确保没有重名窗口
        cv2.destroyAllWindows()
        time.sleep(0.2)
        
        # 创建窗口 - 使用和测试版本相同的设置
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 600, 400)
        
        # 参数配置
        params = [
            {
                'name': 'Yaw增益',
                'key': 'yaw',
                'value': self.yaw_error_gain,
                'min': 0.001,
                'max': 0.1,
                'step': 0.001,
                'callback': lambda val: setattr(self, 'yaw_error_gain', val)
            },
            {
                'name': 'Pitch增益', 
                'key': 'pitch',
                'value': self.pitch_error_gain,
                'min': 0.001,
                'max': 0.1,
                'step': 0.001,
                'callback': lambda val: setattr(self, 'pitch_error_gain', val)
            },
            {
                'name': '轮廓面积',
                'key': 'area',
                'value': float(self.min_contour_area),
                'min': 1.0,
                'max': 100.0,
                'step': 1.0,
                'callback': lambda val: setattr(self, 'min_contour_area', int(val))
            },
            {
                'name': '带高度',
                'key': 'height',
                'value': float(self.band_height),
                'min': 1.0,
                'max': 20.0,
                'step': 1.0,
                'callback': lambda val: setattr(self, 'band_height', int(val))
            }
        ]
        
        # 创建滑块 - 采用和测试版本相同的方法
        for param in params:
            # 计算滑动条范围
            value_range = param['max'] - param['min']
            max_pos = int(value_range / param['step'])
            current_pos = int((param['value'] - param['min']) / param['step'])
            
            # 创建滑动条
            cv2.createTrackbar(
                param['name'],
                window_name,
                current_pos,
                max_pos,
                lambda x: None  # 先创建，稍后在循环中处理
            )
            
            # 存储计算后的值
            param['max_pos'] = max_pos
        
        self.get_logger().info(f"创建了 {len(params)} 个滑动条")
        
        # 添加图像索引滑块（如果有图像）
        image_slider_created = False
        if self.debug_current_images and len(self.debug_current_images) > 1:
            try:
                cv2.createTrackbar(
                    "图像索引",
                    window_name,
                    min(self.debug_current_index, len(self.debug_current_images) - 1),
                    len(self.debug_current_images) - 1,
                    lambda x: None
                )
                image_slider_created = True
                self.get_logger().info("创建了图像索引滑动条")
            except:
                self.get_logger().warning("无法创建图像索引滑动条")
        
        # 主循环 - 采用和测试版本相同的简单结构
        start_time = time.time()
        frame_count = 0
        
        while self.debug_is_paused:
            try:
                frame_count += 1
                
                # 创建显示图像
                display_img = np.zeros((400, 600, 3), dtype=np.uint8)
                
                # 显示标题
                title = "参数调整面板"
                cv2.putText(display_img, title, (180, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
                
                # 读取并更新所有滑块的值
                y_offset = 80
                for i, param in enumerate(params):
                    try:
                        # 获取滑块位置
                        trackbar_pos = cv2.getTrackbarPos(param['name'], window_name)
                        
                        if 0 <= trackbar_pos <= param['max_pos']:
                            # 计算实际值
                            new_value = param['min'] + trackbar_pos * param['step']
                            
                            # 精度处理
                            if param['step'] < 1:
                                new_value = round(new_value, 4)
                            
                            # 更新值
                            if abs(new_value - param['value']) > param['step'] * 0.5:
                                param['value'] = new_value
                                param['callback'](new_value)
                                
                                # 记录更新
                                if frame_count % 10 == 0:  # 减少日志频率
                                    self.get_logger().debug(f"{param['name']}: {new_value:.4f}")
                        else:
                            # 滑块位置无效，重置
                            current_pos = int((param['value'] - param['min']) / param['step'])
                            cv2.setTrackbarPos(param['name'], window_name, 
                                            max(0, min(param['max_pos'], current_pos)))
                            
                    except Exception as e:
                        self.get_logger().debug(f"读取滑块 {param['name']} 失败: {e}")
                    
                    # 显示当前值
                    if param['step'] < 1:
                        value_text = f"{param['value']:.4f}"
                    else:
                        value_text = f"{int(param['value'])}"
                    
                    text = f"{param['name']}: {value_text}"
                    cv2.putText(display_img, text, (50, y_offset + i * 40), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # 处理图像索引滑块
                if image_slider_created:
                    try:
                        new_index = cv2.getTrackbarPos("图像索引", window_name)
                        if 0 <= new_index < len(self.debug_current_images):
                            if new_index != self.debug_current_index:
                                self.debug_current_index = new_index
                                
                                # 在界面上显示当前图像信息
                                img_info = f"图像: {new_index + 1}/{len(self.debug_current_images)}"
                                cv2.putText(display_img, img_info, (400, 360), 
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 255), 2)
                    except:
                        pass
                
                # 显示状态信息
                elapsed = time.time() - start_time
                fps = frame_count / elapsed if elapsed > 0 else 0
                
                status_text = f"运行: {elapsed:.1f}秒 | FPS: {fps:.1f}"
                cv2.putText(display_img, status_text, (50, 350), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)
                
                # 操作提示
                cv2.putText(display_img, "操作提示:", (50, 380), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
                cv2.putText(display_img, "ESC:退出 | R:重置 | 空格:返回", (150, 380), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 255), 1)
                
                # 显示窗口
                cv2.imshow(window_name, display_img)
                
                # 处理按键 - 和测试版本一样
                key = cv2.waitKey(30) & 0xFF
                
                if key == 27:  # ESC
                    self.get_logger().info("ESC键退出参数调整")
                    break
                elif key == ord(' '):  # 空格
                    self.get_logger().info("空格键退出参数调整")
                    break
                elif key == ord('r') or key == ord('R'):  # 重置
                    self.get_logger().info("重置参数为默认值")
                    
                    # 重置值
                    reset_values = {
                        'Yaw增益': 0.01,
                        'Pitch增益': 0.01,
                        '轮廓面积': 20.0,
                        '带高度': 5.0
                    }
                    
                    for param in params:
                        if param['name'] in reset_values:
                            default_value = reset_values[param['name']]
                            param['value'] = default_value
                            param['callback'](default_value)
                            
                            # 更新滑块位置
                            trackbar_pos = int((default_value - param['min']) / param['step'])
                            trackbar_pos = max(0, min(param['max_pos'], trackbar_pos))
                            
                            try:
                                cv2.setTrackbarPos(param['name'], window_name, trackbar_pos)
                            except:
                                pass
                    
                    # 显示重置提示
                    cv2.putText(display_img, "参数已重置!", (250, 200), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    cv2.imshow(window_name, display_img)
                    cv2.waitKey(500)  # 短暂显示提示
                
                # 检查窗口是否还存在
                try:
                    # 尝试获取窗口属性来判断窗口是否被关闭
                    if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                        self.get_logger().info("窗口被关闭")
                        break
                except:
                    # 如果获取属性失败，说明窗口已经不存在
                    self.get_logger().info("窗口不存在")
                    break
                    
            except Exception as e:
                self.get_logger().error(f"参数调整循环错误: {e}")
                import traceback
                self.get_logger().error(traceback.format_exc())
                break
        
        # 清理窗口
        try:
            cv2.destroyWindow(window_name)
        except:
            pass
        
        # 恢复主窗口（如果需要）
        try:
            cv2.namedWindow("Hero Aiming Debug", cv2.WINDOW_NORMAL)
        except:
            pass
        
        self.get_logger().info(f"参数调整结束，运行了 {frame_count} 帧")
    
    def _run_integrated_tuner(self):#以后再说吧，太难写了怎么这么多冲突
        """修复版的调参工具启动"""
        print("\n" + "="*60)
        print("启动集成调参工具 (修复版)")
        print("="*60)
        
        # 关闭所有现有OpenCV窗口
        try:
            cv2.destroyAllWindows()
            time.sleep(0.1)
        except:
            pass
        
        # 获取图像数据
        current_images = []
        single_images = {}
        
        # 尝试从调试数据获取
        try:
            with self.debug_lock:
                if hasattr(self, 'debug_current_images'):
                    current_images = self.debug_current_images.copy()
                if hasattr(self, 'debug_single_images'):
                    single_images = self.debug_single_images.copy()
        except Exception as e:
            print(f"获取调试数据失败: {e}")
        
        # 如果为空，从队列获取
        if not current_images:
            try:
                with self.image_queue.mutex:
                    queue_images = list(self.image_queue.queue)
                    if queue_images:
                        current_images = queue_images[-3:]  # 最近3帧
                        if current_images:
                            single_images = {'original': current_images[0].copy()}
                            print(f"从队列获取 {len(current_images)} 张图像")
            except Exception as e:
                print(f"从队列获取失败: {e}")
        
        # 检查single_images中的'original'是否有效
        has_original_image = False
        if single_images and 'original' in single_images:
            orig_img = single_images['original']
            if orig_img is not None and isinstance(orig_img, np.ndarray) and orig_img.size > 0:
                has_original_image = True
                print(f"single_images中有原始图像，尺寸: {orig_img.shape}")
            else:
                print("single_images中的原始图像无效")
                single_images.pop('original', None)
        
        # 如果没有有效的原始图像，从current_images获取
        if not has_original_image and current_images:
            single_images['original'] = current_images[0].copy()
            print(f"从current_images设置原始图像，尺寸: {current_images[0].shape}")
        

        
        # 确保current_images不为空
        if not current_images:
            current_images = [single_images['original'].copy()]
        
        print(f"最终数据: {len(current_images)}张图像")
        print(f"原始图像尺寸: {single_images['original'].shape}")
            # 选择配置文件（简化：默认使用config1）
        config_choice = 1  # 可以改为从用户输入获取
        
        if config_choice == 1:
            config_path = self.get_parameter('config1_path').value
            tuner = IntegratedParamTuner(self, config_path, 1)
        else:
            config_path = self.get_parameter('config2_path').value
            tuner = IntegratedParamTuner(self, config_path, 2)
        
        print(f"使用配置文件: {config_path}")
        print("正在启动调参窗口...")
        
        # 运行调参工具
        success = tuner.run_simple(current_images, single_images)
        
        # 清理
        try:
            cv2.destroyAllWindows()
        except:
            pass
        
        # 重新创建主调试窗口
        if self.enable_debug_display:
            try:
                cv2.namedWindow("Hero Aiming Debug", cv2.WINDOW_NORMAL)
                print("主调试窗口已恢复")
            except:
                print("无法恢复主调试窗口")
        
        print("="*60)
        print("调参工具已关闭，返回主界面")
        print("="*60)
        
        return success


class IntegratedParamTuner:#以后再写吧，不如外置一个调试器，冲突太多
    """集成调参工具"""
    
    def __init__(self, main_node, config_path: str, config_type: int = 1):
        self.main_node = main_node
        self.config_path = config_path
        self.config_type = config_type
        
        # 窗口相关
        self.window_name = f"参数调整_配置{config_type}"
        self.window_created = False
        self.window_width = 800
        self.window_height = 600
        
        # 图像数据
        self.current_images = []
        self.single_images = {}
        self.current_index = 0
        
        # 运行状态
        self.is_running = False
        self.should_exit = False
        
        # 加载配置
        self.load_config()
        
        print(f"[IntegratedTuner-{config_type}] 初始化完成")
    
    def load_config(self):
        """加载配置"""
        try:
            with open(self.config_path, 'r') as f:
                self.config = json.load(f)
            print(f"[IntegratedTuner-{self.config_type}] 加载配置: {self.config_path}")
        except Exception as e:
            print(f"[IntegratedTuner-{self.config_type}] 加载失败: {e}")
            self.config = self.create_default_config()
    
    def create_default_config(self):
        """创建默认配置"""
        return {
            "hsv": {"h_min": 0, "h_max": 179, "s_min": 0, "s_max": 255, "v_min": 0, "v_max": 255},
            "rgb": {"r_min": 0, "r_max": 255, "g_min": 0, "g_max": 255, "b_min": 0, "b_max": 255},
            "morphology": {"open": 0, "close": 0, "dilate": 0, "erode": 0},
            "other": {"use_hsv": False, "use_roi": False, "roi": None}
        }
    
    def ensure_window_exists(self):
        """确保窗口存在 - 关键修复"""
        if self.window_created:
            try:
                # 检查窗口是否还存在
                visible = cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE)
                if visible >= 0:
                    return True
            except:
                pass
        
        # 窗口不存在，创建新窗口
        try:
            # 先尝试关闭可能存在的同名窗口
            try:
                cv2.destroyWindow(self.window_name)
                time.sleep(0.05)
            except:
                pass
            
            # 创建新窗口
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_name, self.window_width, self.window_height)
            
            # 设置窗口位置
            position_x = 100 + (self.config_type - 1) * 850
            cv2.moveWindow(self.window_name, position_x, 100)
            
            self.window_created = True
            print(f"[IntegratedTuner-{self.config_type}] 窗口创建成功")
            return True
            
        except Exception as e:
            print(f"[IntegratedTuner-{self.config_type}] 窗口创建失败: {e}")
            return False
    
    def setup_trackbars_safe(self):
        """安全设置滑块"""
        if not self.ensure_window_exists():
            return False
        
        try:
            # 清空现有滑块（通过创建新窗口实现）
            try:
                cv2.destroyWindow(self.window_name)
                time.sleep(0.05)
            except:
                pass
            
            # 重新创建窗口
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_name, self.window_width, self.window_height)
            
            # 创建滑块
            use_hsv = self.config["other"]["use_hsv"]
            
            if use_hsv:
                # HSV滑块
                cv2.createTrackbar('H Min', self.window_name, 
                                 self.config["hsv"]["h_min"], 179, lambda x: None)
                cv2.createTrackbar('H Max', self.window_name, 
                                 self.config["hsv"]["h_max"], 179, lambda x: None)
                cv2.createTrackbar('S Min', self.window_name, 
                                 self.config["hsv"]["s_min"], 255, lambda x: None)
                cv2.createTrackbar('S Max', self.window_name, 
                                 self.config["hsv"]["s_max"], 255, lambda x: None)
                cv2.createTrackbar('V Min', self.window_name, 
                                 self.config["hsv"]["v_min"], 255, lambda x: None)
                cv2.createTrackbar('V Max', self.window_name, 
                                 self.config["hsv"]["v_max"], 255, lambda x: None)
                print(f"[IntegratedTuner-{self.config_type}] HSV滑块已创建")
            else:
                # RGB滑块
                cv2.createTrackbar('R Min', self.window_name, 
                                 self.config["rgb"]["r_min"], 255, lambda x: None)
                cv2.createTrackbar('R Max', self.window_name, 
                                 self.config["rgb"]["r_max"], 255, lambda x: None)
                cv2.createTrackbar('G Min', self.window_name, 
                                 self.config["rgb"]["g_min"], 255, lambda x: None)
                cv2.createTrackbar('G Max', self.window_name, 
                                 self.config["rgb"]["g_max"], 255, lambda x: None)
                cv2.createTrackbar('B Min', self.window_name, 
                                 self.config["rgb"]["b_min"], 255, lambda x: None)
                cv2.createTrackbar('B Max', self.window_name, 
                                 self.config["rgb"]["b_max"], 255, lambda x: None)
                print(f"[IntegratedTuner-{self.config_type}] RGB滑块已创建")
            
            # 形态学滑块
            cv2.createTrackbar('Open', self.window_name, 
                             self.config["morphology"]["open"], 20, lambda x: None)
            cv2.createTrackbar('Close', self.window_name, 
                             self.config["morphology"]["close"], 20, lambda x: None)
            cv2.createTrackbar('Dilate', self.window_name, 
                             self.config["morphology"]["dilate"], 20, lambda x: None)
            cv2.createTrackbar('Erode', self.window_name, 
                             self.config["morphology"]["erode"], 20, lambda x: None)
            
            return True
            
        except Exception as e:
            print(f"[IntegratedTuner-{self.config_type}] 滑块创建失败: {e}")
            return False
    
    def get_trackbar_value_safe(self, trackbar_name):
        """安全获取滑块值"""
        try:
            return cv2.getTrackbarPos(trackbar_name, self.window_name)
        except:
            return 0
    
    def update_from_trackbars_safe(self):
        """安全更新参数"""
        if not self.window_created:
            return
        
        use_hsv = self.config["other"]["use_hsv"]
        
        if use_hsv:
            self.config["hsv"]["h_min"] = self.get_trackbar_value_safe('H Min')
            self.config["hsv"]["h_max"] = self.get_trackbar_value_safe('H Max')
            self.config["hsv"]["s_min"] = self.get_trackbar_value_safe('S Min')
            self.config["hsv"]["s_max"] = self.get_trackbar_value_safe('S Max')
            self.config["hsv"]["v_min"] = self.get_trackbar_value_safe('V Min')
            self.config["hsv"]["v_max"] = self.get_trackbar_value_safe('V Max')
        else:
            self.config["rgb"]["r_min"] = self.get_trackbar_value_safe('R Min')
            self.config["rgb"]["r_max"] = self.get_trackbar_value_safe('R Max')
            self.config["rgb"]["g_min"] = self.get_trackbar_value_safe('G Min')
            self.config["rgb"]["g_max"] = self.get_trackbar_value_safe('G Max')
            self.config["rgb"]["b_min"] = self.get_trackbar_value_safe('B Min')
            self.config["rgb"]["b_max"] = self.get_trackbar_value_safe('B Max')
        
        self.config["morphology"]["open"] = self.get_trackbar_value_safe('Open')
        self.config["morphology"]["close"] = self.get_trackbar_value_safe('Close')
        self.config["morphology"]["dilate"] = self.get_trackbar_value_safe('Dilate')
        self.config["morphology"]["erode"] = self.get_trackbar_value_safe('Erode')
    
    def save_config(self):
        """保存配置"""
        try:
            with open(self.config_path, 'w') as f:
                json.dump(self.config, f, indent=4)
            
            # 更新主节点配置
            if self.config_type == 1:
                self.main_node.config1 = self.config.copy()
            else:
                self.main_node.config2 = self.config.copy()
            
            print(f"[IntegratedTuner-{self.config_type}] 配置已保存: {self.config_path}")
            return True
        except Exception as e:
            print(f"[IntegratedTuner-{self.config_type}] 保存失败: {e}")
            return False
    
    def create_display_simple(self):
        """创建简单显示"""
        display = np.zeros((self.window_height, self.window_width, 3), dtype=np.uint8)
        
        # 背景色
        display[:,:] = (40, 40, 40)
        
        # 标题
        title = f"集成调参工具 - 配置{self.config_type}"
        cv2.putText(display, title, (20, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2)
        
        # 显示原始图像（如果有）
        y_offset = 80
        if self.single_images and 'original' in self.single_images:
            orig_img = self.single_images['original']
            if orig_img is not None:
                # 调整大小
                display_h = 240
                scale = display_h / orig_img.shape[0]
                new_w = int(orig_img.shape[1] * scale)
                new_h = display_h
                
                if new_w > 600:
                    new_w = 600
                    scale = new_w / orig_img.shape[1]
                    new_h = int(orig_img.shape[0] * scale)
                
                resized = cv2.resize(orig_img, (new_w, new_h))
                
                # 居中显示
                x_start = (self.window_width - new_w) // 2
                display[y_offset:y_offset+new_h, x_start:x_start+new_w] = resized
                
                # 标题
                cv2.putText(display, "当前图像", (x_start, y_offset-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                
                y_offset += new_h + 20
        
        # 参数信息
        param_y = y_offset + 20
        use_hsv = self.config["other"]["use_hsv"]
        
        if use_hsv:
            mode_text = "当前模式: HSV"
            hsv = self.config["hsv"]
            param_text = f"H: {hsv['h_min']}-{hsv['h_max']}  S: {hsv['s_min']}-{hsv['s_max']}  V: {hsv['v_min']}-{hsv['v_max']}"
        else:
            mode_text = "当前模式: RGB"
            rgb = self.config["rgb"]
            param_text = f"R: {rgb['r_min']}-{rgb['r_max']}  G: {rgb['g_min']}-{rgb['g_max']}  B: {rgb['b_min']}-{rgb['b_max']}"
        
        cv2.putText(display, mode_text, (20, param_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        cv2.putText(display, param_text, (20, param_y + 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
        
        # 形态学参数
        morph = self.config["morphology"]
        morph_text = f"形态学: 开={morph['open']} 闭={morph['close']} 膨胀={morph['dilate']} 腐蚀={morph['erode']}"
        cv2.putText(display, morph_text, (20, param_y + 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
        
        # 控制提示
        controls_y = self.window_height - 40
        controls = "空格:切换模式  s:保存  ESC:退出"
        cv2.putText(display, controls, (20, controls_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 255), 1)
        
        return display
    
    def run_simple(self, current_images, single_images):
        """简化版运行 - 确保窗口能显示"""
        print(f"\n{'='*60}")
        print(f"启动集成调参工具 (配置{self.config_type})")
        print(f"{'='*60}")
        
        self.is_running = True
        self.current_images = []
        self.single_images = {}
        
        # 安全复制图像
        if current_images and isinstance(current_images, list):
            self.current_images = [img.copy() for img in current_images if img is not None]
        
        if single_images and isinstance(single_images, dict):
            self.single_images = {}
            for key, value in single_images.items():
                if value is not None and isinstance(value, np.ndarray):
                    self.single_images[key] = value.copy()
        
        
        print(f"图像数据: {len(self.current_images)}张，原始图像尺寸: {self.single_images['original'].shape}")
        print("\n控制说明:")
        print("  空格键: 切换HSV/RGB模式")
        print("  s键: 保存参数到文件")
        print("  ESC键: 退出调参工具")
        print(f"{'='*60}")
        
        # 首次设置滑块
        if not self.setup_trackbars_safe():
            print("[ERROR] 滑块设置失败，尝试简化模式...")
            # 尝试简化模式
            return self.run_minimal()
        
        # 主循环
        frame_count = 0
        last_update_time = time.time()
        
        while self.is_running and not self.should_exit:
            try:
                frame_count += 1
                
                # 更新参数
                self.update_from_trackbars_safe()
                
                # 创建显示
                display = self.create_display_simple()
                
                # 显示（确保窗口存在）
                if not self.ensure_window_exists():
                    print("[ERROR] 窗口丢失，退出")
                    break
                    
                cv2.imshow(self.window_name, display)
                
                # 处理按键（稍长的等待时间）
                key = cv2.waitKey(50) & 0xFF
                
                if key == 27:  # ESC
                    print("[IntegratedTuner] ESC键退出")
                    break
                
                elif key == ord(' '):  # 空格：切换模式
                    old_mode = "HSV" if self.config["other"]["use_hsv"] else "RGB"
                    self.config["other"]["use_hsv"] = not self.config["other"]["use_hsv"]
                    new_mode = "HSV" if self.config["other"]["use_hsv"] else "RGB"
                    print(f"[IntegratedTuner] 模式切换: {old_mode} -> {new_mode}")
                    
                    # 重新设置滑块
                    self.setup_trackbars_safe()
                
                elif key == ord('s'):  # 保存
                    if self.save_config():
                        print("[IntegratedTuner] 参数已保存")
                
                elif key == ord('r'):  # R键：重新加载配置
                    self.load_config()
                    self.setup_trackbars_safe()
                    print("[IntegratedTuner] 配置已重新加载")
                
                # 检查窗口状态
                try:
                    visible = cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE)
                    if visible < 1:
                        print("[IntegratedTuner] 窗口被关闭")
                        break
                except Exception as e:
                    print(f"[IntegratedTuner] 窗口状态检查失败: {e}")
                    break
                
                # 限制帧率
                current_time = time.time()
                if current_time - last_update_time > 5.0:
                    print(f"[IntegratedTuner] 仍在运行，已处理{frame_count}帧")
                    last_update_time = current_time
                
            except KeyboardInterrupt:
                print("[IntegratedTuner] 用户中断")
                break
            except Exception as e:
                print(f"[IntegratedTuner] 运行错误: {e}")
                import traceback
                traceback.print_exc()
                # 不立即退出，尝试继续
                time.sleep(0.1)
        
        # 清理
        self.cleanup()
        print(f"[IntegratedTuner] 调参工具退出，共运行{frame_count}帧")
        return True

    def run_minimal(self):
        """最小化运行模式 - 仅显示基本窗口"""
        print("[IntegratedTuner] 启动最小化模式")
        
        try:
            # 创建最简单窗口
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_name, 400, 300)
            
            # 显示测试信息
            test_display = np.zeros((300, 400, 3), dtype=np.uint8)
            cv2.putText(test_display, "调参工具", (100, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(test_display, "配置{}".format(self.config_type), (120, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 1)
            cv2.putText(test_display, "按ESC退出", (130, 200),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 255), 1)
            
            cv2.imshow(self.window_name, test_display)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            
            print("[IntegratedTuner] 最小化模式完成")
            return True
            
        except Exception as e:
            print(f"[IntegratedTuner] 最小化模式失败: {e}")
            return False
        
    def cleanup(self):
        """清理资源"""
        self.is_running = False
        
        try:
            cv2.destroyWindow(self.window_name)
        except:
            pass
        
        self.window_created = False
        print(f"[IntegratedTuner-{self.config_type}] 资源已清理")

def main(args=None):
    rclpy.init(args=args)
    node = HeroAimingNode()
    
    try:
        # 使用MultiThreadedExecutor来处理多线程
        executor = rclpy.executors.MultiThreadedExecutor()
        executor.add_node(node)
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()

#主要就是调第一某基地绿灯的定位问题，确保第一步瞄的准，调参方法就是