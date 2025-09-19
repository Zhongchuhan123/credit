import os
import sys

# 当前脚本路径：/home/zhongchuhan/credit_risk/moe/train.py
# 项目根目录是credit_risk/，需要从当前脚本路径向上跳1级（跳出moe/）
current_script_path = os.path.abspath(__file__)
# 向上跳1级得到credit_risk目录（项目根目录）
project_root = os.path.dirname(current_script_path)  # 得到moe/的路径
project_root = os.path.dirname(project_root)        # 再向上跳1级，得到credit_risk/

# 将项目根目录添加到Python路径
if project_root not in sys.path:
    sys.path.insert(0, project_root)  # 插入到最前面，优先搜索
    print(f"已添加项目根目录: {project_root}")

# 调试：打印当前Python路径和目录结构，确认是否正确
print("Python搜索路径:", sys.path)
print("utils文件夹是否存在:", os.path.exists(os.path.join(project_root, "utils")))
print("data_loader.py是否存在:", os.path.exists(os.path.join(project_root, "utils", "data_loader.py")))

# 尝试导入
try:
    from utils.data_loader import prepare_dataloaders
    from models.fusion_model import CreditRiskPredictor
    print("模块导入成功！")
except ImportError as e:
    print(f"导入失败: {e}")
