import os
import subprocess
import sys
import platform

print("==================================================")
print("🚀 Vision-Assisted Grasping System - 一键环境安装向导")
print("==================================================")

def run_cmd(command, description):
    print(f"\n⏳ 正在执行: {description}...")
    try:
        # 使用 check_call 运行终端命令
        subprocess.check_call(command, shell=True, stdout=sys.stdout, stderr=sys.stderr)
        print(f"✅ {description} -> 安装成功！")
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} -> 安装失败，错误码: {e.returncode}")
        print("请检查网络连接或终端权限。")
        sys.exit(1)

# 1. 检查操作系统并安装 Mac 特殊底层依赖 (针对麦克风)
if platform.system() == "Darwin":  # Darwin 就是 macOS 的底层代号
    print("\n🍎 检测到 macOS 系统，准备配置底层音频环境...")
    # 检查是否装了 brew
    try:
        subprocess.check_call("brew --version", shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        run_cmd("brew install portaudio", "Homebrew 安装底层音频库 (portaudio)")
    except subprocess.CalledProcessError:
        print("❌ 警告: 你的 Mac 没有安装 Homebrew，请先访问 https://brew.sh 安装 brew！")
        sys.exit(1)
else:
    print("\n🪟 检测到非 macOS 系统，跳过 brew 配置。")

# 2. 安装常规的 Python 基础库
packages = [
    "opencv-python",
    "mediapipe",
    "ultralytics",
    "SpeechRecognition"
]

print("\n📦 开始安装 Python 依赖包...")
for pkg in packages:
    # sys.executable 确保安装到当前正在使用的 Python 虚拟环境中
    run_cmd(f"{sys.executable} -m pip install {pkg}", f"安装 {pkg}")

# 3. 针对性安装最容易报错的 PyAudio
print("\n🎤 准备安装麦克风音频库 (PyAudio)...")
if platform.system() == "Darwin":
    # Mac 专属的强力编译安装命令
    mac_pyaudio_cmd = 'LDFLAGS="-L$(brew --prefix portaudio)/lib" CFLAGS="-I$(brew --prefix portaudio)/include" ' + f'{sys.executable} -m pip install pyaudio'
    run_cmd(mac_pyaudio_cmd, "Mac 专属编译安装 pyaudio")
else:
    # Windows/Linux 常规安装
    run_cmd(f"{sys.executable} -m pip install pyaudio", "安装 pyaudio")

print("\n==================================================")
print("🎉 恭喜！所有环境和依赖库已经自动安装完毕！")
print("👉 现在你可以直接运行主程序了: python main_app.py (或你的主程序文件名)")
print("==================================================")