from gtts import gTTS
import os

# 文字转语音，使用google的gTTS
text = """文字转语音测试"""

language = 'zh-cn'  # 中文

# 创建gTTS对象
tts = gTTS(text=text, lang=language, slow=False)

# 保存为音频文件
tts.save("output.mp3")

# 播放音频（Windows）
os.system("start output.mp3")  # Windows
# os.system("afplay output.mp3")  # Mac
# os.system("mpg321 output.mp3")  # Linux