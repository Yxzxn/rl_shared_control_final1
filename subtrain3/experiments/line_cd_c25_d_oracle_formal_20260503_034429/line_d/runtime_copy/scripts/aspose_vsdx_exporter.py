"""
Aspose VSDX Exporter (Standalone)
---------------------------------
可直接 import 使用的 VSDX 导出模块，基于 JPype + Aspose.Diagram Java API
"""

import jpype
from pathlib import Path

# ===== 路径配置（根据你的环境）=====
ASPOSE_JAR = (
    Path.home()
    / "miniconda3/envs/rl_shared/lib/python3.10/site-packages/"
    "asposediagram/lib/aspose-diagram-26.4.jar"
)

CRACKER_DIR = Path.home()  # AsposeCracker.class 所在目录


def _start_jvm_if_needed():
    """启动 JVM（只启动一次）"""
    if not jpype.isJVMStarted():
        jpype.startJVM(
            "-Djava.class.path=" +
            f"{ASPOSE_JAR}:{CRACKER_DIR}",
            convertStrings=False
        )
        # 反射破解 Aspose 授权
        jpype.JClass("AsposeCracker").crack()


def export_svg_to_vsdx(svg_path: Path, out_vsdx: Path) -> bool:
    """
    将 SVG 转换为 VSDX（Aspose.Diagram）

    参数
    ----
    svg_path : Path
        输入 SVG 文件路径
    out_vsdx : Path
        输出 VSDX 文件路径

    返回
    ----
    bool
        True 表示成功，False 表示失败
    """
    try:
        _start_jvm_if_needed()

        Diagram = jpype.JClass("com.aspose.diagram.Diagram")
        LoadOptions = jpype.JClass("com.aspose.diagram.LoadOptions")
        LoadFileFormat = jpype.JClass("com.aspose.diagram.LoadFileFormat")
        SaveFileFormat = jpype.JClass("com.aspose.diagram.SaveFileFormat")

        lo = LoadOptions()
        lo.setLoadFormat(LoadFileFormat.SVG)

        diagram = Diagram(str(svg_path), lo)
        diagram.save(str(out_vsdx), SaveFileFormat.VSDX)

        print(f"[VSDX] ✅ 成功生成: {out_vsdx}")
        return True

    except Exception as e:
        print(f"[VSDX] ❌ 导出失败: {e}")
        return False
