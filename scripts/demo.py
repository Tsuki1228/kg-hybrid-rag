#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""一键演示 / 录屏启动器（仅用标准库）.

两种用法::

    python scripts/demo.py --play      # 一条命令跑完整个 1 分钟演示：
                                       #   [1/3] 命令行推理 → [2/3] 启动 Web 并自动打开浏览器 → 回车 → [3/3] 单元测试
    python scripts/demo.py             # 只启动 Web 演示服务并打开浏览器（终端里留一份操作提示）

说明：无论是否执行过 ``pip install -e .``，本脚本都会把 ``src/`` 加入 PYTHONPATH、
并显式传入 data / calibrator 的绝对路径，因此从任意目录执行都可以直接跑通。
"""
from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "MetaQA")
CALIB = os.path.join(ROOT, "results", "calibrator.json")

Q2 = "who directed the movies starred by [John Krasinski]"
Q3 = "the films that share actors with the film [Creepshow] were in which languages"
GITHUB = "https://github.com/Tsuki1228/kg-hybrid-rag"


def _env() -> dict:
    env = dict(os.environ)
    src = os.path.join(ROOT, "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _banner(title: str) -> None:
    print()
    print("=" * 62)
    print("  " + title)
    print("=" * 62, flush=True)


def _free_port(preferred: int) -> int:
    for port in [preferred] + list(range(preferred + 1, preferred + 8)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError("找不到可用端口，请用 --port 指定")


def _copy_clipboard(text: str) -> bool:
    """把文本放进剪贴板（Windows 用 clip；其他平台尝试 xclip/pbcopy，失败则忽略）."""
    try:
        if sys.platform == "win32":
            subprocess.run(["clip"], input=text.encode("utf-8"), check=True)
            return True
        for cmd in (["xclip", "-selection", "clipboard"], ["pbcopy"]):
            try:
                subprocess.run(cmd, input=text.encode("utf-8"), check=True)
                return True
            except Exception:
                continue
    except Exception:
        pass
    return False


def _start_server(port: int) -> subprocess.Popen:
    srv = subprocess.Popen([sys.executable, os.path.join(ROOT, "app", "server.py"), "--port", str(port)],
                           cwd=ROOT, env=_env())
    url = f"http://127.0.0.1:{port}/"
    deadline = time.time() + 90
    while time.time() < deadline:
        if srv.poll() is not None:
            raise RuntimeError("Web 服务启动失败（请检查 data/MetaQA 是否已下载）")
        try:
            with urllib.request.urlopen(url, timeout=1) as r:
                if r.status == 200:
                    return srv
        except Exception:
            time.sleep(0.3)
    srv.terminate()
    raise RuntimeError("等待 Web 服务就绪超时")


def _stop(srv: subprocess.Popen | None) -> None:
    if srv is None:
        return
    if srv.poll() is None:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except Exception:
            srv.kill()


def main() -> None:
    ap = argparse.ArgumentParser(description="HybridKGQA 一键演示 / 录屏启动器")
    ap.add_argument("--play", action="store_true", help="一条命令按顺序演示：CLI → Web → 单元测试")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    ap.add_argument("--wait", action="store_true", help="开始前先等待回车（方便先打开录屏）")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    port = _free_port(args.port)
    url = f"http://127.0.0.1:{port}/"
    srv = None
    try:
        if args.play:
            if args.wait:
                print()
                print("=" * 62)
                print("  HybridKGQA 录屏终端")
                print("=" * 62)
                print("  1) 先按 Win+Alt+R 开始录屏（再按一次停止）")
                print("  2) 准备好后，在本窗口按回车开始演示：")
                print("     命令行推理 → 自动打开浏览器做 Web 演示 → 单元测试")
                print()
                try:
                    input("按回车开始 …")
                except EOFError:
                    pass
            if sys.stdout.isatty():
                os.system("cls" if sys.platform == "win32" else "clear")

            # ---------------------------------------------------------- 1/3
            _banner("[1/3] 命令行推理：语义引导 + A*/MCTS/GA 混合搜索")
            print(f'$ python -m kgrag.cli --question "{Q2}" --hops 2')
            print("-" * 62, flush=True)
            subprocess.run([sys.executable, "-m", "kgrag.cli", "--question", Q2, "--hops", "2",
                            "--data", DATA, "--calibrator", CALIB], cwd=ROOT, env=_env())

            # ---------------------------------------------------------- 2/3
            _banner("[2/3] Web 演示：启动服务并打开浏览器")
            print(f"$ python app/server.py --port {port}", flush=True)
            srv = _start_server(port)
            if not args.no_browser:
                try:
                    webbrowser.open(url)
                except Exception:
                    pass
            copied = _copy_clipboard(Q3)
            print()
            print(f"浏览器已打开：{url}")
            print("请在浏览器里依次操作：")
            print("  1) “跳数”下拉框选择  3-hop")
            print("  2) 点一下问题输入框，Ctrl+A 全选，再 Ctrl+V 粘贴")
            if copied:
                print("     （3-hop 问题已复制到剪贴板：%s）" % Q3)
            else:
                print("     （3-hop 问题：%s）" % Q3)
            print("  3) 点“开始推理”，查看答案、置信度条与候选模式表")
            print()
            try:
                input("Web 演示完成后，回到本窗口按回车继续 [3/3 单元测试] …")
            except EOFError:
                pass

            # ---------------------------------------------------------- 3/3
            _banner("[3/3] 单元测试：KG 索引 / 引导器 / 流水线 / 校准与拒答")
            print("$ python -m unittest discover -s tests -v")
            print("-" * 62, flush=True)
            subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
                           cwd=ROOT, env=_env())

            _banner("演示完成")
            print(f"GitHub: {GITHUB}")
            try:
                input("按回车关闭 Web 服务并退出 …")
            except EOFError:
                pass
        else:
            print(f"启动 Web 演示服务：{url}")
            srv = _start_server(port)
            if not args.no_browser:
                try:
                    webbrowser.open(url)
                except Exception:
                    pass
            print()
            print("=" * 62)
            print("  录制脚本（约 1 分钟）")
            print("=" * 62)
            print("  终端里依次执行（可直接复制）：")
            print(f'    python -m kgrag.cli --question "{Q2}" --hops 2')
            print(f"    python -m unittest discover -s tests -v")
            print("  浏览器里：")
            print(f"    跳数选 3-hop；问题粘贴：{Q3}")
            print("    点“开始推理”，展示答案、置信度条与候选模式表")
            print()
            print("  （更省事：Ctrl+C 退出本脚本后，运行  python scripts/demo.py --play  一条命令全自动串完）")
            print()
            print("服务运行中，按 Ctrl+C 结束。", flush=True)
            while True:
                time.sleep(3600)
    except KeyboardInterrupt:
        print("\n已停止。")
    finally:
        _stop(srv)


if __name__ == "__main__":
    main()
