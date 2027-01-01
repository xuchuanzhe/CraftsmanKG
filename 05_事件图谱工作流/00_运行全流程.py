"""仅离线运行，遇到缺失的判定或证据即停止。"""
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    steps = ["01_事件分类与关系抽取.py", "02_清洗与融合.py", "03_生成浏览页.py", "04_导出Neo4j.py", "05_验收.py"]
    for step in steps:
        print(step, flush=True)
        subprocess.run([sys.executable, "-X", "utf8", str(base / step)], check=True)
