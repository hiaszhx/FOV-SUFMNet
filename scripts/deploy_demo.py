"""FOV-SUFMNet 单样本部署演示。

运行示例（在部署包根目录执行）：
    python examples/demo.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 备注：demo 位于 examples/，先把部署包根目录加入模块搜索路径，
# 随后即可导入 runtime/ 中的正式推理接口。
BUNDLE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUNDLE_ROOT))
# 备注：演示运行时不生成 __pycache__，保持部署目录整洁。
sys.dont_write_bytecode = True

from runtime.inference import FOVSUFMNetONNXPredictor  # noqa: E402

# 备注：不传参数时直接使用部署包自带的第 1 组样本，便于开箱验收。
DEFAULT_IMAGE = BUNDLE_ROOT / "samples" / "sample_01" / "image.png"
DEFAULT_SPECTRUM = BUNDLE_ROOT / "samples" / "sample_01" / "spectrum.csv"


def run_demo(image_path: str | Path, spectrum_path: str | Path) -> dict:
    """加载模型并预测一组原始红外图像与光谱 CSV。"""

    # 备注：Predictor 初始化时只启用 CPUExecutionProvider，部署端不需要 GPU。
    predictor = FOVSUFMNetONNXPredictor(BUNDLE_ROOT)

    # 备注：这里传入原始文件。中心 ROI、光谱对齐、660 波段选择、
    # NMF 丰度和 ExtraTrees 光谱先验均由推理程序自动完成。
    return predictor.predict(image_path, spectrum_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="FOV-SUFMNet ONNX CPU 演示")
    parser.add_argument(
        "--image",
        default=DEFAULT_IMAGE,
        help="原始红外图像路径；默认使用 samples/sample_01/image.png",
    )
    parser.add_argument(
        "--spectrum",
        default=DEFAULT_SPECTRUM,
        help="配对光谱 CSV 路径；默认使用 samples/sample_01/spectrum.csv",
    )
    args = parser.parse_args()

    result = run_demo(args.image, args.spectrum)

    # 备注：predicted_index 与类别顺序对应：0=dove，1=uav。
    # probabilities 给出各类别的最终融合概率。
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
