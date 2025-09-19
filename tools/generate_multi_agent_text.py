import os
import sys
import time
import json
import pandas as pd
import requests
from tqdm import tqdm
import random

# ========== 配置 ==========

# CSV文件路径
input_path = r"D:\credit-risk\credit-risk\data\raw\dataset3\Give Me Some Credit.csv"
# 结果保存路径
save_path = r"D:\credit-risk\credit-risk\data\raw\dataset3\Give_Me_Some_Credit_with_human_summary.csv"
# 缓存文件路径
cache_path = save_path.replace(".csv", "_cache.json")

# 批处理大小，每处理20条就保存一次缓存
batch_size = 20
# 文本长度提示（仅在prompt中提示模型，不再强制检查）
min_chars = 150
max_chars = 340

# ========== API Key 配置 ==========
# 已将 API Key 直接写入此处
# 警告：请勿将含有真实 Key 的代码文件公开分享
api_key = "13ed2cefab564926a5e3d3d2c48da4d100ebc1af84f84e8bb5686aa5b666ccf3"

# ========== GPT API 配置 ==========
url = "https://gpt-api.hkust-gz.edu.cn/v1/chat/completions"
headers = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {api_key}"
}


# ========== 构造仿人工审批摘要的 prompt ==========
# 使用你提供的、经过验证的正确列名
def generate_credit_info_prompt(row):
    # 处理可能的空值，使其在prompt中更自然
    monthly_income = f"{int(row['MonthlyIncome'])}元" if pd.notna(row['MonthlyIncome']) else '未提供'
    num_dependents = f"{int(row['NumberOfDependents'])}人" if pd.notna(row['NumberOfDependents']) else '未提供'

    return (
        "你是一名资深的银行信贷审批员。请根据以下申请人的量化数据，撰写一段专业、流畅、仿照人类审批员口吻的信贷审批摘要。"
        "摘要应综合评估申请人的还款能力、信用历史和潜在风险，并形成一个整体印象。语言风格要自然，避免生硬地罗列数据。\n\n"
        "申请人信息摘要：\n"
        f"- 年龄：{row['age']}岁\n"
        f"- 月收入：{monthly_income}\n"
        f"- 债务收入比：{row['DebtRatio']:.2%}\n"
        f"- 循环额度使用率（如信用卡）：{row['RevolvingUtilizationOfUnsecuredLines']:.2%}\n"
        f"- 未结清信贷/贷款数量：{int(row['NumberOfOpenCreditLinesAndLoans'])}项\n"
        f"- 房地产贷款数量：{int(row['NumberRealEstateLoansOrLines'])}项\n"
        f"- 家庭受抚养人数：{num_dependents}\n"
        f"- 历史逾期情况：\n"
        f"  - 30-59天逾期次数：{int(row['NumberOfTime30-59DaysPastDueNotWorse'])}\n"
        f"  - 60-89天逾期次数：{int(row['NumberOfTime60-89DaysPastDueNotWorse'])}\n"
        f"  - 90天及以上逾期次数：{int(row['NumberOfTimes90DaysLate'])}\n"
    )


# API调用失败时的备用摘要生成函数
def generate_fallback_summary(row_data: pd.Series) -> str:
    """当API调用失败时，生成一个基于模板的确定性摘要。"""
    income_str = f"月收入为{int(row_data['MonthlyIncome'])}元" if pd.notna(row_data['MonthlyIncome']) else "月收入未提供"
    debt_ratio_str = f"债务收入比为{row_data['DebtRatio']:.2%}"
    late_count_90 = int(row_data['NumberOfTimes90DaysLate'])
    late_str = f"有{late_count_90}次90天以上的严重逾期记录" if late_count_90 > 0 else "无严重逾期记录"

    summary = (
        f"【系统备用摘要】申请人年龄{row_data['age']}岁，{income_str}，{debt_ratio_str}。"
        f"名下有{int(row_data['NumberOfOpenCreditLinesAndLoans'])}项未结清贷款/信贷。"
        f"信用历史上，{late_str}。"
        f"该客户的信贷风险需结合其具体情况进一步评估。"
    )
    return summary


# API接口调用函数，集成备用方案，确保永不返回失败
def call_gpt_strict_len(prompt: str, row_data: pd.Series, max_retries: int = 3) -> str:
    temperature = round(random.uniform(0.7, 0.9), 2)
    system_msg = (
        "你是一名资深的银行信贷审批员，擅长将结构化数据转化为自然、专业的书面摘要。"
        "你的任务是撰写一段流畅、连贯的审批意见。"
        f"请严格控制最终输出的总字数在 {min_chars} 到 {max_chars} 个字符之间，确保内容完整且符合长度要求。"
    )
    user_msg = prompt + f"\n\n请开始撰写审批摘要，确保总字数在{min_chars}到{max_chars}字符之间。"

    data = {
        "model": "gpt-4o-2024-08-06",
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg}
        ],
        "temperature": temperature,
        "max_tokens": 500
    }

    for attempt in range(max_retries):
        try:
            response = requests.post(url, headers=headers, data=json.dumps(data), timeout=20)
            response.raise_for_status()
            result = response.json()
            if "choices" in result and result["choices"] and result["choices"][0]["message"]["content"]:
                return result["choices"][0]["message"]["content"].strip()
            else:
                print(f"[Warning attempt {attempt + 1}] API返回内容为空或格式不正确，行号: {row_data.name}")
        except requests.exceptions.RequestException as e:
            print(f"[Error attempt {attempt + 1}] 请求失败，行号: {row_data.name}, 错误: {e}")
        except Exception as e:
            print(f"[Error attempt {attempt + 1}] 发生未知错误，行号: {row_data.name}, 错误: {e}")

        if attempt < max_retries - 1:
            time.sleep(5)  # 在重试前等待

    # 如果所有重试都失败了，则调用备用方案
    print(f"[Info] API多次尝试失败，正在为行号 {row_data.name} 生成备用摘要。")
    return generate_fallback_summary(row_data)


# ========== 读取数据 ==========
try:
    # Give Me Some Credit.csv文件的第一列是匿名的行号，可以作为索引
    df = pd.read_csv(input_path)
    # 如果第一列确实是索引但没有名字，可以这样设置
    if 'Unnamed: 0' in df.columns:
        df = df.set_index('Unnamed: 0')

except FileNotFoundError:
    print(f"错误：找不到输入文件 {input_path}")
    sys.exit(1)

# ========== 新增：列名检查机制 ==========
# 定义代码需要的所有列名
required_columns = [
    'RevolvingUtilizationOfUnsecuredLines', 'age',
    'NumberOfTime30-59DaysPastDueNotWorse', 'DebtRatio', 'MonthlyIncome',
    'NumberOfOpenCreditLinesAndLoans', 'NumberOfTimes90DaysLate',
    'NumberRealEstateLoansOrLines', 'NumberOfTime60-89DaysPastDueNotWorse',
    'NumberOfDependents'
]

# 检查DataFrame中是否包含所有必需的列
missing_cols = [col for col in required_columns if col not in df.columns]
if missing_cols:
    print(f"错误：输入文件 {input_path} 中缺少以下必需的列：")
    for col in missing_cols:
        print(f"- {col}")
    print("\n请检查文件内容或文件路径是否正确。")
    sys.exit(1)
else:
    print("✅ 列名检查通过，所有必需的列都已找到。")

# ========== 加载缓存 ==========
if os.path.exists(cache_path):
    with open(cache_path, "r", encoding="utf-8") as f:
        cache = json.load(f)
else:
    cache = {}

# ========== 主流程 ==========
print("⏳ 正在生成仿人工审批摘要...")
for idx, row in tqdm(df.iterrows(), total=len(df)):
    row_id = str(idx)

    # 只要缓存中有内容，就跳过
    if row_id in cache and cache[row_id]:
        continue

    # 填充缺失值，这里使用0作为简单策略
    row_filled = row.fillna(0)
    prompt = generate_credit_info_prompt(row_filled)
    # 将行数据传入API调用函数，以备生成后备摘要
    response = call_gpt_strict_len(prompt, row_filled)
    cache[row_id] = response

    # 每处理完一个batch，就保存一次缓存
    if (idx + 1) % batch_size == 0:
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False, indent=2)

# ========== 写入最终结果 ==========
# 循环结束后，再完整保存一次
with open(cache_path, "w", encoding="utf-8") as f:
    json.dump(cache, f, ensure_ascii=False, indent=2)

# 从缓存中获取数据填充到DataFrame的新列
df['human_written_summary'] = df.index.map(lambda i: cache.get(str(i), ""))

df.to_csv(save_path, index=True, encoding="utf-8-sig")
print(f"✅ 所有摘要已生成完毕，已保存至：{save_path}")