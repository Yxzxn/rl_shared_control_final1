#!/usr/bin/env python3
"""测试VSDX导出功能"""

from pathlib import Path
import tempfile
import sys

# 添加当前目录到Python路径
sys.path.insert(0, str(Path.cwd()))

# 创建一个简单的SVG测试文件
svg_content = '''<?xml version="1.0" encoding="UTF-8"?>
<svg width="100" height="100" xmlns="http://www.w3.org/2000/svg">
  <rect width="100" height="100" fill="lightblue"/>
  <circle cx="50" cy="50" r="40" fill="yellow"/>
  <text x="50" y="55" text-anchor="middle" font-family="Arial" font-size="12">Test</text>
</svg>'''

# 创建临时SVG文件
with tempfile.NamedTemporaryFile(mode='w', suffix='.svg', delete=False) as f:
    f.write(svg_content)
    svg_path = Path(f.name)

print(f"测试SVG文件: {svg_path}")

# 测试导出
try:
    from aspose_vsdx_exporter import export_svg_to_vsdx
    
    vsdx_path = svg_path.with_suffix('.vsdx')
    print(f"输出VSDX路径: {vsdx_path}")
    
    success = export_svg_to_vsdx(svg_path, vsdx_path)
    print(f"导出结果: {'成功' if success else '失败'}")
    
    if vsdx_path.exists():
        print(f"文件大小: {vsdx_path.stat().st_size} 字节")
        
except Exception as e:
    print(f"测试失败: {e}")
    import traceback
    traceback.print_exc()
finally:
    # 清理临时文件
    if 'svg_path' in locals() and svg_path.exists():
        svg_path.unlink()