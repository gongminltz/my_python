import pyttsx3

# 使用pyttsx3进行文字转语音
# 初始化
engine = pyttsx3.init()

# 获取语音属性
voices = engine.getProperty('voices')
for voice in voices:
    print(f"语音: {voice.name}")

# 设置语音属性
engine.setProperty('rate', 150)    # 语速
engine.setProperty('volume', 0.9)  # 音量

# 选择中文语音（如果有的话）
for voice in voices:
    if 'Chinese' in voice.name or '中文' in voice.name:
        engine.setProperty('voice', voice.id)
        break

# 文字转语音
text = """使用pyttsx3进行文字转语音"""
engine.say(text)

# 保存到文件
engine.save_to_file(text, 'output.mp3')

# 运行并等待完成
engine.runAndWait()