import os
import json

# --- 配置路径 ---
# 获取当前脚本所在的目录
base_dir = os.path.dirname(os.path.abspath(__file__))
input_dir = os.path.join(base_dir, 'data')
output_dir = os.path.join(base_dir, 'txt_output')

print(f"🔍 正在读取: {input_dir}")
print(f"📂 准备输出到: {output_dir}")

# 创建输出文件夹
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# --- 开始转换 ---
count = 0
for filename in os.listdir(input_dir):
    if filename.endswith('.json'):
        file_path = os.path.join(input_dir, filename)

        try:
            # 1. 读取 JSON
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # 2. 提取内容 (这里假设 JSON 里有一个 'content' 字段，如果没有请告诉我)
            # 如果你的 JSON 结构不一样，比如是列表，需要调整这里
            content = data.get('content', '')
            title = data.get('title', filename.replace('.json', ''))

            if not content:
                # 如果没有 content 字段，就把整个 JSON 转成字符串存起来，防止数据丢失
                content = json.dumps(data, ensure_ascii=False, indent=4)

            # 3. 保存为 TXT (UTF-8 编码，AI 最容易识别)
            txt_filename = f"{title}.txt"
            txt_path = os.path.join(output_dir, txt_filename)

            with open(txt_path, 'w', encoding='utf-8') as f:
                f.write(content)

            print(f"✅ 转换成功: {txt_filename}")
            count += 1

        except Exception as e:
            print(f"❌ 处理 {filename} 失败: {e}")

print("-" * 30)
print(f"🎉 全部搞定！共转换了 {count} 个文件。")
print(f"👉 结果在: {output_dir}")