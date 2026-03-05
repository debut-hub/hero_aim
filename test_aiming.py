#!/usr/bin/env python3
"""
测试英雄瞄准节点
发布模拟的传感器数据和视频帧
"""

import rclpy
from rclpy.node import Node
import numpy as np
import cv2
import threading
import time
import json
import os
from std_msgs.msg import Float32, Bool
from sensor_msgs.msg import Image
from hero_aiming_msg.msg import GimbalControl
from cv_bridge import CvBridge

class TestAimingNode(Node):
    def __init__(self):
        super().__init__('test_aiming_node')
        
        # 加载配置
        config_path = "/home/jetson/hero_aiming_ws/分割绿色最新.json"
        try:
            with open(config_path, 'r') as f:
                self.config = json.load(f)
            print(f"[TEST] Loaded config from {config_path}")
        except Exception as e:
            print(f"[TEST ERROR] Failed to load config: {e}")
            self.config = {}
        
        # 初始化参数
        self.current_yaw = 0.0
        self.current_pitch = 0.0
        self.ammo_velocity = 15.0
        self.cooling_status = 100.0  # 100%冷却
        self.distance = 20.0  # 默认距离20米
        
        # 创建发布器
        self.yaw_pub = self.create_publisher(Float32, '/gimbal/yaw', 10)
        self.pitch_pub = self.create_publisher(Float32, '/gimbal/pitch', 10)
        self.velocity_pub = self.create_publisher(Float32, '/ammo/velocity', 10)
        self.cooling_pub = self.create_publisher(Float32, '/cooling/status', 10)
        self.image_pub = self.create_publisher(Image, '/camera/image_raw', 10)
        
        # 创建订阅器来监听控制命令
        self.gimbal_control_sub = self.create_subscription(
            GimbalControl, '/gimbal/control', self.gimbal_control_callback, 10
        )
        self.fire_sub = self.create_subscription(
            Bool, '/fire/command', self.fire_callback, 10
        )
        
        self.bridge = CvBridge()
        
        # 控制命令记录
        self.last_control = None
        self.last_fire = None
        
        # 视频相关
        self.video_path = "/home/jetson/hero_aiming_ws/video.mp4"
        self.video_cap = None
        self.frame_rate = 30  # 30fps
        self.frame_interval = 1.0 / self.frame_rate
        
        # 加载视频
        self.load_video()
        
        # 启动发布线程
        self.running = True
        
        # 传感器数据发布线程
        self.sensor_thread = threading.Thread(
            target=self.sensor_publisher,
            daemon=True
        )
        
        # 视频发布线程
        self.video_thread = threading.Thread(
            target=self.video_publisher,
            daemon=True
        )
        
        # 状态监控线程
        self.monitor_thread = threading.Thread(
            target=self.monitor_status,
            daemon=True
        )
        
        print(f"[TEST] Test Aiming Node initialized")
        print(f"[TEST] Will publish video from: {self.video_path}")
        print(f"[TEST] Sensor publishers created")
        print(f"[TEST] Waiting for aiming node to start...")
        
    def load_video(self):
        """加载视频文件"""
        if not os.path.exists(self.video_path):
            print(f"[TEST ERROR] Video file not found: {self.video_path}")
            print(f"[TEST] Creating synthetic test image instead")
            return False
        
        try:
            self.video_cap = cv2.VideoCapture(self.video_path)
            if not self.video_cap.isOpened():
                print(f"[TEST ERROR] Failed to open video: {self.video_path}")
                return False
            
            # 获取视频信息
            fps = self.video_cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(self.video_cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(self.video_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.video_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            print(f"[TEST] Video loaded successfully:")
            print(f"[TEST]   Path: {self.video_path}")
            print(f"[TEST]   FPS: {fps}")
            print(f"[TEST]   Frame count: {frame_count}")
            print(f"[TEST]   Resolution: {width}x{height}")
            
            return True
            
        except Exception as e:
            print(f"[TEST ERROR] Failed to load video: {e}")
            return False
    
    def create_synthetic_frame(self):
        """创建合成测试图像（包含绿色目标）"""
        # 创建一个480x640的黑色背景
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # 添加一些绿色目标
        # 1. 中心绿色矩形（模拟装甲板）
        center_x, center_y = 320, 240
        cv2.rectangle(frame, 
                     (center_x - 50, center_y - 30),
                     (center_x + 50, center_y + 30),
                     (0, 255, 0), -1)
        
        # 2. 随机绿色点（模拟噪声）
        for _ in range(10):
            x = np.random.randint(50, 590)
            y = np.random.randint(50, 430)
            cv2.circle(frame, (x, y), 5, (0, 200, 0), -1)
        
        # 3. 添加一些红色干扰（模拟非目标）
        for _ in range(5):
            x = np.random.randint(50, 590)
            y = np.random.randint(50, 430)
            cv2.circle(frame, (x, y), 8, (0, 0, 255), -1)
        
        return frame
    
    def sensor_publisher(self):
        """发布传感器数据"""
        print(f"[TEST] Sensor publisher thread started")
        
        publish_count = 0
        while self.running and rclpy.ok():
            try:
                # 模拟云台运动（缓慢变化）
                self.current_yaw += np.random.uniform(-0.01, 0.01)
                self.current_yaw = max(min(self.current_yaw, 1.0), -1.0)  # 限制在[-1, 1]
                
                self.current_pitch += np.random.uniform(-0.005, 0.005)
                self.current_pitch = max(min(self.current_pitch, 0.5), -0.5)  # 限制在[-0.5, 0.5]
                
                # 弹丸速度随机变化
                self.ammo_velocity = 16.0 
                
                # 冷却状态逐渐恢复
                if self.cooling_status < 100.0:
                    self.cooling_status += 0.1
                
                # 发布数据
                yaw_msg = Float32()
                yaw_msg.data = float(self.current_yaw)
                self.yaw_pub.publish(yaw_msg)
                
                pitch_msg = Float32()
                pitch_msg.data = float(self.current_pitch)
                self.pitch_pub.publish(pitch_msg)
                
                velocity_msg = Float32()
                velocity_msg.data = float(self.ammo_velocity)
                self.velocity_pub.publish(velocity_msg)
                
                cooling_msg = Float32()
                cooling_msg.data = float(self.cooling_status)
                self.cooling_pub.publish(cooling_msg)
                
                publish_count += 1
                if publish_count % 100 == 0:
                    print(f"[TEST] Published {publish_count} sensor messages")
                    print(f"[TEST]   Current yaw: {self.current_yaw:.3f}")
                    print(f"[TEST]   Current pitch: {self.current_pitch:.3f}")
                    print(f"[TEST]   Ammo velocity: {self.ammo_velocity:.1f} m/s")
                    print(f"[TEST]   Cooling status: {self.cooling_status:.1f}%")
                
                time.sleep(0.033)  # 约30Hz
                
            except Exception as e:
                print(f"[TEST ERROR] Sensor publisher error: {e}")
                time.sleep(0.1)
        
        print(f"[TEST] Sensor publisher thread stopped")
    
    def video_publisher(self):
        """发布视频帧"""
        print(f"[TEST] Video publisher thread started")
        
        frame_count = 0
        use_video = self.video_cap is not None
        
        if not use_video:
            print(f"[TEST] Using synthetic frames (no video available)")
        
        while self.running and rclpy.ok():
            try:
                # 获取帧
                if use_video:
                    ret, frame = self.video_cap.read()
                    if not ret:
                        # 视频结束，重置到开头
                        print(f"[TEST] Video ended, resetting to start")
                        self.video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ret, frame = self.video_cap.read()
                        if not ret:
                            print(f"[TEST ERROR] Failed to reset video, using synthetic frames")
                            use_video = False
                            frame = self.create_synthetic_frame()
                else:
                    frame = self.create_synthetic_frame()
                
                # 添加时间戳和帧计数到图像（便于调试）
                cv2.putText(frame, f"Test Frame: {frame_count}", (10, 30),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame, f"Time: {time.time():.2f}", (10, 60),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # 转换为ROS消息并发布
                try:
                    image_msg = self.bridge.cv2_to_imgmsg(frame, "bgr8")
                    image_msg.header.stamp = self.get_clock().now().to_msg()
                    image_msg.header.frame_id = "camera_frame"
                    self.image_pub.publish(image_msg)
                    
                    frame_count += 1
                    if frame_count % 100 == 0:
                        print(f"[TEST] Published {frame_count} video frames")
                        
                except Exception as e:
                    print(f"[TEST ERROR] Failed to convert/publish image: {e}")
                
                time.sleep(self.frame_interval)
                
            except Exception as e:
                print(f"[TEST ERROR] Video publisher error: {e}")
                time.sleep(0.1)
        
        print(f"[TEST] Video publisher thread stopped")
    
    def monitor_status(self):
        """监控状态和发布测试信息"""
        print(f"[TEST] Monitor thread started")
        
        monitor_count = 0
        while self.running and rclpy.ok():
            try:
                monitor_count += 1
                
                # 每30秒发布一次距离信息（模拟距离变化）
                if monitor_count % 900 == 0:  # 30秒 @ 30Hz
                    # 随机变化距离
                    self.distance = 10.0 + np.random.uniform(0, 30)
                    print(f"[TEST] Changed target distance to: {self.distance:.1f}m")
                
                # 每10秒打印一次系统状态
                if monitor_count % 300 == 0:  # 10秒 @ 30Hz
                    print(f"\n[TEST] === System Status ===")
                    print(f"[TEST] Yaw: {self.current_yaw:.3f} rad")
                    print(f"[TEST] Pitch: {self.current_pitch:.3f} rad")
                    print(f"[TEST] Ammo Velocity: {self.ammo_velocity:.1f} m/s")
                    print(f"[TEST] Cooling: {self.cooling_status:.1f}%")
                    print(f"[TEST] Target Distance: {self.distance:.1f} m")
                    
                    if self.last_control:
                        print(f"[TEST] Last Control Command:")
                        print(f"[TEST]   Yaw: {self.last_control['yaw']:.3f} rad")
                        print(f"[TEST]   Pitch: {self.last_control['pitch']:.3f} rad")
                        print(f"[TEST]   Fire: {self.last_control['fire']}")
                    
                    if self.last_fire:
                        print(f"[TEST] Last Fire Command: {self.last_fire}")
                    
                    print(f"[TEST] ======================\n")
                
                time.sleep(0.033)  # 30Hz
                
            except Exception as e:
                print(f"[TEST ERROR] Monitor thread error: {e}")
                time.sleep(0.1)
        
        print(f"[TEST] Monitor thread stopped")
    
    def gimbal_control_callback(self, msg):
        """处理云台控制命令"""
        try:
            self.last_control = {
                'yaw': msg.yaw,
                'pitch': msg.pitch,
                'fire': msg.fire,
                'timestamp': time.time()
            }
            
            print(f"[TEST] Received Gimbal Control:")
            print(f"[TEST]   Target Yaw: {msg.yaw:.3f} rad")
            print(f"[TEST]   Target Pitch: {msg.pitch:.3f} rad")
            print(f"[TEST]   Fire Command: {msg.fire}")
            
            # 模拟云台响应（可选）
            # 在实际测试中，你可以这里更新current_yaw和current_pitch来模拟云台移动
            
        except Exception as e:
            print(f"[TEST ERROR] Failed to process gimbal control: {e}")
    
    def fire_callback(self, msg):
        """处理开火命令"""
        try:
            self.last_fire = {
                'fire': msg.data,
                'timestamp': time.time()
            }
            
            print(f"[TEST] Received Fire Command: {msg.data}")
            
            # 模拟开火后的冷却效果
            if msg.data:
                self.cooling_status = max(0.0, self.cooling_status - 20.0)
                print(f"[TEST] Cooling status decreased to: {self.cooling_status:.1f}%")
                
        except Exception as e:
            print(f"[TEST ERROR] Failed to process fire command: {e}")
    
    def start_test(self):
        """启动测试"""
        print(f"[TEST] Starting test...")
        
        # 启动所有线程
        self.sensor_thread.start()
        self.video_thread.start()
        self.monitor_thread.start()
        
        print(f"[TEST] All threads started")
        print(f"[TEST] Test is running...")
        print(f"[TEST] Press Ctrl+C to stop")
    
    def stop_test(self):
        """停止测试"""
        print(f"[TEST] Stopping test...")
        self.running = False
        
        if self.video_cap:
            self.video_cap.release()
        
        # 等待线程结束
        time.sleep(1.0)
        
        print(f"[TEST] Test stopped")

def test_ballistic_table():
    """测试射表功能"""
    print(f"\n[TEST] === Testing Ballistic Table ===")
    
    # 创建简单的射表测试
    test_cases = [
        (10.0, 15.0),  # 10米, 15m/s
        (20.0, 15.0),  # 20米, 15m/s
        (30.0, 15.0),  # 30米, 15m/s
        (20.0, 20.0),  # 20米, 20m/s
        (20.0, 10.0),  # 20米, 10m/s
    ]
    
    for distance, velocity in test_cases:
        # 简化弹道计算
        g = 9.81
        if distance > 0.1:
            sin_theta = min(1.0, max(0.0, g * distance / (velocity ** 2)))
            pitch = 0.5 * np.arcsin(sin_theta)
            pitch = max(pitch, 0.1)
        else:
            pitch = 0.0
            
        print(f"[TEST] Distance: {distance:.1f}m, Velocity: {velocity:.1f}m/s -> Pitch: {pitch:.3f}rad ({np.rad2deg(pitch):.1f}°)")
    
    print(f"[TEST] ===============================\n")

def main(args=None):
    """主函数"""
    print(f"[TEST] =================================")
    print(f"[TEST] Hero Aiming Node Test Script")
    print(f"[TEST] =================================")
    
    # 测试射表功能
    
    # 初始化ROS2
    rclpy.init(args=args)
    
    # 创建测试节点
    test_node = TestAimingNode()
    
    try:
        # 启动测试
        test_node.start_test()
        
        # 保持节点运行
        rclpy.spin(test_node)
        
    except KeyboardInterrupt:
        print(f"\n[TEST] Keyboard interrupt received")
    except Exception as e:
        print(f"[TEST ERROR] Exception: {e}")
    finally:
        # 清理
        test_node.stop_test()
        test_node.destroy_node()
        rclpy.shutdown()
        print(f"[TEST] Test completed")

if __name__ == '__main__':
    main()