def convert_to_utf8(file_path, original_encoding=None):
    """
    将指定文件转换为 UTF-8 编码
    :param file_path: 文件路径
    :param original_encoding: 原始编码（如 'gbk', 'latin1', 'cp1252' 等）
    """
    # 尝试自动检测原始编码（可选）
    if original_encoding is None:
        import chardet

        with open(file_path, 'rb') as f:
            raw_data = f.read()
            result = chardet.detect(raw_data)
            original_encoding = result['encoding']
            confidence = result['confidence']
            print(f"检测到编码: {original_encoding} (置信度: {confidence:.2f})")

    try:
        # 读取原文件内容（使用原始编码）
        with open(file_path, 'r', encoding=original_encoding, errors='replace') as f:
            content = f.read()

        # 写入 UTF-8 编码的新文件（覆盖原文件或另存）
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)

        print(f"✅ 文件 '{file_path}' 已成功转换为 UTF-8 编码")

    except Exception as e:
        print(f"❌ 转换失败: {e}")


# === 使用示例 ===
if __name__ == "__main__":
    # 替换为你的文件路径
    file_path = r"D:\credit-risk\data\raw\Give Me Some Credit\0828\GMSC_random1_soft23_mild_part1.csvgit remote add origin"

    # 或者让程序自动检测编码
    convert_to_utf8(file_path, original_encoding=None)