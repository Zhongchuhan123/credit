import os
from pathlib import Path

def download_qwen_to(model_id: str,
                     target_dir: str,
                     revision: str = "master") -> str:
    from modelscope import snapshot_download

    target_dir = str(Path(target_dir).expanduser().resolve())
    os.makedirs(target_dir, exist_ok=True)

    # 下载所需文件（包含 tokenizer、权重、配置等）
    allow = [
        "config.json",
        "tokenizer_config.json",
        "tokenizer.model",
        "special_tokens_map.json",
        "generation_config.json",
        "model.safetensors.index.json",
        "model-*.safetensors" ,
    ]

    print(f"🔄 正在从 ModelScope 下载 {model_id} 到: {target_dir}")
    model_dir = snapshot_download(
        model_id,
        revision=revision,
        local_dir=target_dir,
        allow_file_pattern=allow,
    )
    print(f"✅ 下载完成，模型保存于: {model_dir}")
    return model_dir


if __name__ == "__main__":
    # ✅ 修改为你本地想保存的位置
    model_id = "qwen/Qwen2.5-3B"
    target_path = "../models/Qwen2.5-3B"

    download_qwen_to(
        model_id=model_id,
        target_dir=target_path,
        revision="master"
    )
