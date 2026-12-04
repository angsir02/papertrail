# -*- coding: utf-8 -*-
"""启动 PaperTrail：python run.py  ->  http://127.0.0.1:8010

如果端口上已经有实例（比如上次没关），不再启动第二个，直接把浏览器打开。
"""
import socket
import threading
import webbrowser

import uvicorn

HOST, PORT = "127.0.0.1", 8010
URL = f"http://{HOST}:{PORT}"


def _listening():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((HOST, PORT)) == 0


def main():
    if _listening():
        print(f"检测到 {URL} 已经在运行，直接打开页面。")
        webbrowser.open(URL)
        return
    print("PaperTrail 启动中…… 首次提问前需要加载 bge-m3（约 15~20 秒）")
    print(f"  地址：{URL}")
    print("  关闭本窗口即停止服务")
    threading.Timer(2.0, lambda: webbrowser.open(URL)).start()
    uvicorn.run("api.app:app", host=HOST, port=PORT, reload=False, log_level="info")


if __name__ == "__main__":
    main()
